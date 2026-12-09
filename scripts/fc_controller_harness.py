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
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fc_civ_investigator import run_investigation as run_civ_investigator
from fc_lab_coord import (
    format_taste_memory_brief,
    get_overdue_p0_actions,
    list_active_claims,
    list_redteam_actions,
    open_redteam_action,
    summarize_candidate_queue,
)
from fc_lab_ledger import write_dashboard_atomic
from fc_referee_audit import run_referee_audit
from fc_taste import (
    compute_taste_stats,
    format_taste_digest,
    infer_paradigm_family,
    normalize_paradigm_family,
    write_taste_scorecard_md,
)

EXPLICIT_GATE_TYPES = {"virgin_gate", "replication_gate"}
NON_GATE_TYPES = {"fast_screen", "screen", "gpu_triage", "diagnostic", "harvest", "ablation", "causal_cf"}
STRUCTURAL_PIVOT_TRIGGER_KINDS = {
    "CHAINED_ANCHOR_STALL",
    "MICRO_STEP_DEADLOCK",
    "EVAL_OVERHEAD_HIGH",
    "SCREEN_OVERFIT_ALARM",
    "VALUE_CALIBRATION_DRIFT",
    "LEARNING_VELOCITY_STALL",
}
COUNCIL_TRIGGER_KINDS = {
    "COUNCIL_ON_GATE_FAIL",
    "COUNCIL_BACKSTOP",
    "PLATEAU_BREAKER",
    "CHAINED_ANCHOR_STALL",
    "MICRO_STEP_DEADLOCK",
    "EVAL_OVERHEAD_HIGH",
    "SCREEN_OVERFIT_ALARM",
    "VALUE_CALIBRATION_DRIFT",
    "LEARNING_VELOCITY_STALL",
}
MANAGED_WORKER_PREFIX = "civ5-rl-"
MANAGED_WORKER_PREFIXES = ("civ5-rl-", "fc-rl-spot-")
CONTROLLER_VM_NAME = "civ5-controller"
BUDGET_PACING_THRESHOLDS_USD = (50.0, 30.0)
TELEMETRY_RING_WINDOW_SEC = 24 * 3600.0


@dataclasses.dataclass
class HarnessConfig:
    repo_dir: Path = Path("/home/guido/civ")
    ledger_path: Path = Path("/home/guido/civ/runs/lab_velocity_ledger.jsonl")
    claims_dir: Path = Path("/home/guido/civ/runs/claims")
    queue_path: Path = Path("/home/guido/civ/runs/candidates.jsonl")
    outcomes_path: Optional[Path] = None
    scorecard_md_path: Optional[Path] = None
    actions_path: Optional[Path] = None
    budget_state_path: Optional[Path] = None
    budget_halt_lock_path: Optional[Path] = None
    self_profile_path: Optional[Path] = None
    dashboard_md_path: Optional[Path] = None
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
    total_budget_usd: float = 750.0
    cpu_vm_hourly_usd: float = 0.52
    gpu_vm_hourly_usd: float = 0.85
    controller_and_disks_hourly_usd: float = 0.29
    frozen_pane_min: float = 30.0
    frozen_pane_with_gate_min: float = 60.0
    orphan_vm_min_polls: int = 2
    orphan_vm_grace_min: float = 9.0
    council_attempt_cooldown_min: float = 45.0
    structural_pivot_cooldown_min: float = 90.0
    gate_defer_max_min: float = 45.0
    auto_revive_cooldown_min: float = 15.0
    auto_revive_startup_grace_sec: float = 300.0
    daemon_started_ts: Optional[float] = None
    self_profile_interval_sec: float = 6 * 3600.0
    civ_investigator_interval_min: float = 90.0
    referee_audit_interval_min: float = 60.0
    screen_overfit_gap_pp: float = -8.0
    min_val_ev: float = 0.15
    min_cap_risk_auroc: float = 0.75
    velocity_stall_spend_usd: float = 5.0

    def __post_init__(self) -> None:
        if self.outcomes_path is None:
            self.outcomes_path = self.queue_path.parent / "taste_outcomes.jsonl"
        if self.scorecard_md_path is None:
            self.scorecard_md_path = self.queue_path.parent / "taste_scorecard.md"
        if self.actions_path is None:
            self.actions_path = self.queue_path.parent / "redteam_actions.jsonl"
        if self.budget_state_path is None:
            self.budget_state_path = self.state_path.parent / "budget_state.json"
        if self.budget_halt_lock_path is None:
            self.budget_halt_lock_path = self.claims_dir.parent / "BUDGET_HALT.lock"
        if self.self_profile_path is None:
            self.self_profile_path = self.state_path.parent / "self_profile_latest.md"
        if self.dashboard_md_path is None:
            self.dashboard_md_path = self.ledger_path.parent / "lab_velocity_dashboard.md"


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
    terminated_gpu_vms: List[str] = dataclasses.field(default_factory=list)
    unclaimed_idle_gpu_vms: List[str] = dataclasses.field(default_factory=list)
    cpu_duty_pct: Optional[float] = None
    gpu_duty_pct: Optional[float] = None
    l4_duty_pct: Optional[float] = None
    active_compute_sec_since_promo: float = 0.0
    chained_anchor_advances_24h: int = 0
    median_val_kl: Optional[float] = None
    mean_eval_waste_frac: Optional[float] = None
    open_overdue_p0_actions: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    git_behind_count: int = 0
    consecutive_frozen_ref_fails: int = 0
    consecutive_micro_step_fails: int = 0
    active_duty_polls: int = 0
    recent_eval_waste_samples: int = 0
    vm_machine_types: Dict[str, str] = dataclasses.field(default_factory=dict)
    # Point-8 Learning-Velocity & Standing Role fields
    screen_virgin_gap_pp: Optional[float] = None
    screen_virgin_gap_samples: int = 0
    heldout_val_ev: Optional[float] = None
    heldout_cap_risk_auroc: Optional[float] = None
    confirmed_improvements: int = 0
    spend_since_last_confirmed_usd: float = 0.0
    causal_cf_count: int = 0
    cpp_policy_diff_hash: str = ""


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


def _extract_ledger_cost_usd(rec: Dict[str, Any]) -> float:
    for key in ("compute_usd", "actual_usd", "cost_usd", "est_usd"):
        val = rec.get(key)
        if val is not None:
            try:
                f = max(0.0, float(val))
                if f > 0.0:
                    return f
            except (TypeError, ValueError):
                continue
    return 0.0


def _extract_ledger_wall_minutes(rec: Dict[str, Any]) -> float:
    if rec.get("wall_minutes") is not None:
        try:
            f = max(0.0, float(rec["wall_minutes"]))
            if f > 0.0:
                return f
        except (TypeError, ValueError):
            pass
    if rec.get("wall_s") is not None:
        try:
            f = max(0.0, float(rec["wall_s"]) / 60.0)
            if f > 0.0:
                return f
        except (TypeError, ValueError):
            pass
    return 0.0


def _extract_optional_float(rec: Dict[str, Any], *keys: str) -> Optional[float]:
    for k in keys:
        val = rec.get(k)
        if val is not None:
            try:
                return float(val)
            except (TypeError, ValueError):
                continue
    return None


def _is_frozen_ref_record(rec: Dict[str, Any]) -> bool:
    anchor = str(rec.get("anchor_mode", "") or "").strip().lower()
    pfam = str(rec.get("paradigm_family", "") or "").strip().lower()
    if "frozen_ref" in anchor or pfam == "offline_1step_frozen_ref" or "frozen_ref" in pfam:
        return True
    if pfam == "offline_smdp_vgs" and "moving" not in anchor and "online" not in anchor and "dual" not in anchor:
        cand = str(rec.get("candidate", "") or "").lower()
        if "movprev" not in cand and "moving" not in cand:
            return True
    return False


def _normalize_seed_panel_key(raw: Any) -> str:
    """Extract canonical `START_END` seed panel signature (e.g. `912201_912236`) from panel/wave strings."""
    s = str(raw or "").strip()
    if not s:
        return ""
    m = re.search(r"(\d{6})(?:\.\.|[_-])(\d{6})", s)
    if m:
        return f"{m.group(1)}_{m.group(2)}"
    m1 = re.search(r"(\d{6})", s)
    return m1.group(1) if m1 else ""


def _normalize_candidate_stem(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    for suf in ("_exact_v25_virgin", "_exact_v25", "_virgin", "_v25", "_v24", "_v23"):
        if s.endswith(suf):
            s = s[: -len(suf)]
    return s


def _load_candidate_queue_index(
    queue_path: Optional[Path] = None,
    outcomes_path: Optional[Path] = None,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Index candidate metadata (`paradigm_family`, `anchor_mode`, `val_mean_sub_kl`, `mechanism_tag`)
    from `runs/candidates.jsonl`, `runs/taste_outcomes.jsonl`, and `runs/online_rl/*/manifest.json`
    to backfill legacy ledger gate rows (eliminating `kl=None / family=''` blindness)."""
    idx: Dict[str, Dict[str, Dict[str, Any]]] = {
        "by_id": {},
        "by_stem": {},
        "by_ckpt": {},
        "by_sha": {},
        "by_panel": {},
    }

    def _merge(bucket: str, key: str, meta: Dict[str, Any]) -> None:
        if not key:
            return
        cur = dict(idx[bucket].get(key, {}))
        for fk, fv in meta.items():
            if fv not in ("", None):
                cur[fk] = fv
        idx[bucket][key] = cur

    sources: List[Path] = []
    if queue_path is not None and queue_path.exists():
        sources.append(queue_path)
    if outcomes_path is not None and outcomes_path.exists():
        sources.append(outcomes_path)
    for src_path in sources:
        for raw in src_path.read_text(encoding="utf-8", errors="replace").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            sm = rec.get("screen_metrics") if isinstance(rec.get("screen_metrics"), dict) else {}
            vkl = _extract_optional_float(rec, "val_mean_sub_kl", "mean_sub_kl")
            if vkl is None:
                vkl = _extract_optional_float(sm, "val_mean_sub_kl", "mean_sub_kl")
            meta = {
                "paradigm_family": str(rec.get("paradigm_family", "") or "").strip(),
                "anchor_mode": str(rec.get("anchor_mode", "") or sm.get("anchor_mode", "") or "").strip(),
                "val_mean_sub_kl": vkl,
                "mechanism_tag": str(rec.get("mechanism_tag", "") or "").strip(),
            }
            if not any(v not in ("", None) for v in meta.values()):
                continue

            cid = str(rec.get("candidate_id", "") or "").strip()
            _merge("by_id", cid, meta)
            _merge("by_stem", _normalize_candidate_stem(cid), meta)
            ckpt_p = str(rec.get("checkpoint_path", "") or "").strip()
            if ckpt_p:
                stem = Path(ckpt_p).stem
                _merge("by_ckpt", stem, meta)
                _merge("by_stem", _normalize_candidate_stem(stem), meta)
            sha = str(rec.get("checkpoint_sha256", "") or "").strip()
            if sha:
                _merge("by_sha", sha[:16], meta)
            sp = _normalize_seed_panel_key(rec.get("seed_panel", ""))
            _merge("by_panel", sp, meta)

    # Also index runs/online_rl/*/manifest.json (if present alongside queue_path/outcomes_path)
    runs_dir = (
        queue_path.parent
        if queue_path is not None
        else (outcomes_path.parent if outcomes_path is not None else None)
    )
    if runs_dir is not None and (runs_dir / "online_rl").is_dir():
        for mf in (runs_dir / "online_rl").glob("*/manifest.json"):
            try:
                mdata = json.loads(mf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(mdata, dict):
                continue
            lineage_id = str(mdata.get("lineage_id", mf.parent.name) or mf.parent.name).strip()
            anchor = str(mdata.get("anchor_mode", "") or "").strip()
            vkl = _extract_optional_float(mdata, "val_mean_sub_kl", "mean_sub_kl")
            iters = mdata.get("iterations") if isinstance(mdata.get("iterations"), list) else []
            if vkl is None and iters:
                for it in reversed(iters):
                    if isinstance(it, dict):
                        vkl = _extract_optional_float(it, "val_mean_sub_kl", "mean_sub_kl")
                        if vkl is not None:
                            break
            meta = {
                "paradigm_family": normalize_paradigm_family("", anchor_mode=anchor, candidate_id=lineage_id),
                "anchor_mode": anchor,
                "val_mean_sub_kl": vkl,
                "mechanism_tag": lineage_id,
            }
            _merge("by_id", lineage_id, meta)
            _merge("by_stem", _normalize_candidate_stem(lineage_id), meta)
    return idx


def _backfill_gate_record(
    rec: Dict[str, Any],
    cand_index: Optional[Dict[str, Dict[str, Dict[str, Any]]]],
) -> Dict[str, Any]:
    """Return a copy of a virgin/replication gate ledger row with missing telemetry backfilled
    and `paradigm_family` strictly normalized to the canonical <=8 coarse enum."""
    out = dict(rec)
    matched: Dict[str, Any] = {}
    if cand_index:
        cand_str = str(out.get("candidate", "") or "").strip()
        lookups = (
            ("by_id", cand_str),
            ("by_stem", _normalize_candidate_stem(cand_str)),
            ("by_ckpt", Path(str(out.get("checkpoint", "") or "")).stem if out.get("checkpoint") else ""),
            ("by_sha", str(out.get("checkpoint_sha256", "") or "").strip()[:16]),
            ("by_panel", _normalize_seed_panel_key(out.get("seed_panel") or out.get("panel_id") or out.get("wave_id"))),
        )
        for bucket, key in lookups:
            if not key:
                continue
            hit = cand_index.get(bucket, {}).get(key)
            if hit:
                for fk, fv in hit.items():
                    if fk not in matched and fv not in ("", None):
                        matched[fk] = fv
    for fk in ("paradigm_family", "anchor_mode", "mechanism_tag"):
        if not str(out.get(fk, "") or "").strip() and matched.get(fk):
            out[fk] = matched[fk]
    if _extract_optional_float(out, "val_mean_sub_kl", "mean_sub_kl") is None and matched.get("val_mean_sub_kl") is not None:
        out["val_mean_sub_kl"] = matched["val_mean_sub_kl"]

    # Always normalize paradigm_family into <=8 canonical coarse families (never free-text or empty!)
    norm_pfam = normalize_paradigm_family(
        str(out.get("paradigm_family", "") or ""),
        mechanism_tag=str(out.get("mechanism_tag", "") or ""),
        anchor_mode=str(out.get("anchor_mode", "") or ""),
        candidate_id=str(out.get("candidate", "") or out.get("wave_id", "") or ""),
    )
    if norm_pfam:
        out["paradigm_family"] = norm_pfam

    # Infer unambiguous anchor_mode when still blank
    if not str(out.get("anchor_mode", "") or "").strip():
        cand_lo = str(out.get("candidate", "") or "").lower()
        if "dual_anchor" in cand_lo or out.get("paradigm_family") == "online_dual_anchor":
            out["anchor_mode"] = "dual_anchor"
        elif "movprev" in cand_lo or "moving_prev" in cand_lo or out.get("paradigm_family") == "online_moving_prev":
            out["anchor_mode"] = "moving_prev"
        elif "armd" in cand_lo or "frozen_ref" in cand_lo or "sub12lock" in cand_lo or "tightkl" in cand_lo:
            out["anchor_mode"] = "frozen_ref"
    return out


def parse_ledger(
    ledger_path: Path,
    now_ts: Optional[float] = None,
    *,
    queue_path: Optional[Path] = None,
    outcomes_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Read runs/lab_velocity_ledger.jsonl with strict gate typing, est_usd/wall_s support,
    candidate/taste telemetry backfill, & deduplication."""
    now_ts = time.time() if now_ts is None else now_ts
    empty: Dict[str, Any] = {
        "total_virgin_gates": 0,
        "failed_virgin_gates": 0,
        "recent_zero_promo_streak": 0,
        "minutes_since_last_promotion": None,
        "screens_per_hr": 0.0,
        "virgin_evals_per_hr": 0.0,
        "total_spend_usd": 0.0,
        "total_wall_minutes": 0.0,
        "chained_anchor_advances_24h": 0,
        "consecutive_frozen_ref_fails": 0,
        "consecutive_micro_step_fails": 0,
        "median_val_kl": None,
        "mean_eval_waste_frac": None,
        "recent_eval_waste_samples": 0,
        "recent_virgin_gates": [],
        "confirmed_improvements": 0,
        "spend_since_last_confirmed_usd": 0.0,
        "causal_cf_count": 0,
        "screen_virgin_gap_pp": None,
        "screen_virgin_gap_samples": 0,
        "heldout_val_ev": None,
        "heldout_cap_risk_auroc": None,
    }
    if not ledger_path.exists():
        return empty

    cand_index = _load_candidate_queue_index(queue_path=queue_path, outcomes_path=outcomes_path) if (queue_path or outcomes_path) else None

    records: List[Dict[str, Any]] = []
    for raw in ledger_path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                records.append(obj)
        except json.JSONDecodeError:
            continue

    total_spend = 0.0
    total_wall_minutes = 0.0
    dedup_gates: Dict[Tuple[str, str], Dict[str, Any]] = {}
    gate_order: List[Tuple[str, str]] = []
    fast_screens: List[Dict[str, Any]] = []
    causal_cf_rows: List[Dict[str, Any]] = []
    val_kls: List[float] = []
    waste_fracs: List[float] = []
    chained_advances_24h = 0
    last_promo_ts: Optional[float] = None
    first_ts: Optional[float] = None
    spend_since_last_confirmed = 0.0
    screen_deltas_by_stem: Dict[str, float] = {}
    screen_virgin_gaps: List[float] = []
    latest_val_ev: Optional[float] = None
    latest_cap_auroc: Optional[float] = None

    for rec in records:
        cost = _extract_ledger_cost_usd(rec)
        total_spend += cost
        spend_since_last_confirmed += cost
        total_wall_minutes += _extract_ledger_wall_minutes(rec)
        ts = _extract_timestamp(rec)
        if ts is not None:
            first_ts = ts if first_ts is None else min(first_ts, ts)

        cls = _classify_ledger_row(rec)
        if cls in EXPLICIT_GATE_TYPES:
            rec = _backfill_gate_record(rec, cand_index)

        ev_v = _extract_optional_float(rec, "val_ev", "val_explained_variance", "heldout_val_ev")
        if ev_v is not None:
            latest_val_ev = ev_v
        auroc_v = _extract_optional_float(rec, "cap_risk_auroc", "heldout_cap_risk_auroc")
        if auroc_v is not None:
            latest_cap_auroc = auroc_v

        vkl = _extract_optional_float(rec, "val_mean_sub_kl", "mean_sub_kl")
        if vkl is not None:
            val_kls.append(vkl)

        wfrac = _extract_optional_float(rec, "eval_waste_frac", "overhead_frac")
        if wfrac is None:
            oh = _extract_optional_float(rec, "overhead_sec", "eval_overhead_sec")
            tot = _extract_optional_float(rec, "wall_s", "total_sec")
            if oh is not None and tot is not None and tot > 0:
                wfrac = max(0.0, min(1.0, oh / tot))
        if wfrac is not None:
            waste_fracs.append(wfrac)

        if cls == "causal_cf":
            causal_cf_rows.append(rec)
        elif cls == "fast_screen":
            fast_screens.append(rec)
            s_delta = _extract_optional_float(rec, "screen_delta_pp", "prince_delta_pp")
            if s_delta is None and isinstance(rec.get("counts"), dict):
                pnw = rec["counts"].get("prince_net_wins")
                p_n = ((rec.get("unassisted_official_wins") or {}).get("Prince") or {}).get("n_games", 18)
                if pnw is not None and p_n:
                    s_delta = 100.0 * float(pnw) / float(p_n)
            if s_delta is not None:
                stem = _normalize_candidate_stem(rec.get("candidate", ""))
                if stem:
                    screen_deltas_by_stem[stem] = float(s_delta)
        elif cls in EXPLICIT_GATE_TYPES:
            key = (str(rec.get("candidate", "")), str(rec.get("wave_id", "")))
            if key not in dedup_gates:
                gate_order.append(key)
            dedup_gates[key] = rec
            v_delta = _extract_optional_float(rec, "virgin_delta_pp")
            s_delta = _extract_optional_float(rec, "screen_delta_pp")
            if v_delta is not None and s_delta is not None:
                screen_virgin_gaps.append(float(v_delta) - float(s_delta))
            else:
                stem = _normalize_candidate_stem(rec.get("candidate", ""))
                if stem and stem in screen_deltas_by_stem:
                    p_cand = _extract_optional_float(rec, "prince_wins")
                    p_champ = _extract_optional_float(rec, "champion_prince_wins")
                    if p_cand is not None and p_champ is not None:
                        p_denom = _extract_optional_float(rec, "n_seeds")
                        if p_denom is None or p_denom <= 0:
                            uw = rec.get("unassisted_official_wins") if isinstance(rec.get("unassisted_official_wins"), dict) else {}
                            p_denom = _extract_optional_float(uw.get("Prince") or {}, "n_games")
                        p_denom = float(p_denom) if (p_denom is not None and p_denom > 0) else 36.0
                        est_v_delta = 100.0 * (float(p_cand) - float(p_champ)) / p_denom
                        screen_virgin_gaps.append(est_v_delta - screen_deltas_by_stem[stem])
                    else:
                        nw = _extract_optional_float(rec, "net_wins", "net_additional_wins")
                        if nw is not None:
                            n_games_tot = _extract_optional_float(rec, "n_games")
                            if n_games_tot is not None and n_games_tot > 0:
                                denom = max(1.0, float(n_games_tot) / 2.0)
                            else:
                                uw = rec.get("unassisted_official_wins") if isinstance(rec.get("unassisted_official_wins"), dict) else {}
                                uw_n = sum(
                                    float((v or {}).get("n_games", 0) or 0)
                                    for v in uw.values()
                                    if isinstance(v, dict)
                                )
                                denom = uw_n if uw_n > 0 else 36.0
                            est_v_delta = 100.0 * float(nw) / denom
                            screen_virgin_gaps.append(est_v_delta - screen_deltas_by_stem[stem])
            if bool(rec.get("confirmed_improvement")) or bool(rec.get("promoted")):
                spend_since_last_confirmed = 0.0
                if ts is not None:
                    last_promo_ts = ts if last_promo_ts is None else max(last_promo_ts, ts)
                    if ts >= now_ts - TELEMETRY_RING_WINDOW_SEC:
                        chained_advances_24h += 1
        elif bool(rec.get("anchor_advanced")) or bool(rec.get("chained_anchor_advance")):
            if ts is not None and ts >= now_ts - TELEMETRY_RING_WINDOW_SEC:
                chained_advances_24h += 1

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

    consecutive_frozen_ref_fails = 0
    for rec in reversed(virgin_gates):
        if bool(rec.get("confirmed_improvement")) or bool(rec.get("promoted")):
            break
        if _is_frozen_ref_record(rec):
            consecutive_frozen_ref_fails += 1
        else:
            break

    consecutive_micro_step_fails = 0
    for rec in reversed(virgin_gates):
        if bool(rec.get("confirmed_improvement")) or bool(rec.get("promoted")):
            break
        nw = _extract_optional_float(rec, "net_wins", "net_additional_wins")
        vkl = _extract_optional_float(rec, "val_mean_sub_kl", "mean_sub_kl")
        if nw is not None and abs(nw) <= 2.0 and vkl is not None and vkl < 0.03:
            consecutive_micro_step_fails += 1
        else:
            break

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

    recent_waste = waste_fracs[-6:]
    mean_waste = round(sum(recent_waste) / len(recent_waste), 4) if recent_waste else None
    median_kl = round(statistics.median(val_kls[-12:]), 5) if val_kls else None

    recent_gate_summaries = [
        {
            "wave_id": r.get("wave_id", ""),
            "candidate": r.get("candidate", ""),
            "promoted": bool(r.get("confirmed_improvement") or r.get("promoted")),
            "paradigm_family": r.get("paradigm_family", ""),
            "anchor_mode": r.get("anchor_mode", ""),
            "val_mean_sub_kl": _extract_optional_float(r, "val_mean_sub_kl", "mean_sub_kl"),
            "net_wins": _extract_optional_float(r, "net_wins", "net_additional_wins"),
            "cost_usd": round(_extract_ledger_cost_usd(r), 4),
            "wall_minutes": round(_extract_ledger_wall_minutes(r), 2),
        }
        for r in virgin_gates[-8:]
    ]

    confirmed_count = len(virgin_gates) - failed_gates
    recent_gaps = screen_virgin_gaps[-5:]
    mean_gap_pp = round(sum(recent_gaps) / len(recent_gaps), 2) if recent_gaps else None

    return {
        "total_virgin_gates": len(virgin_gates),
        "failed_virgin_gates": failed_gates,
        "confirmed_improvements": confirmed_count,
        "spend_since_last_confirmed_usd": round(spend_since_last_confirmed, 4),
        "causal_cf_count": len(causal_cf_rows),
        "screen_virgin_gap_pp": mean_gap_pp,
        "screen_virgin_gap_samples": len(recent_gaps),
        "heldout_val_ev": latest_val_ev,
        "heldout_cap_risk_auroc": latest_cap_auroc,
        "recent_zero_promo_streak": streak,
        "minutes_since_last_promotion": mins_since_promo,
        "screens_per_hr": round(screens_per_hr, 2),
        "virgin_evals_per_hr": round(virgin_evals_per_hr, 2),
        "total_spend_usd": round(total_spend, 4),
        "total_wall_minutes": round(total_wall_minutes, 2),
        "chained_anchor_advances_24h": chained_advances_24h,
        "consecutive_frozen_ref_fails": consecutive_frozen_ref_fails,
        "consecutive_micro_step_fails": consecutive_micro_step_fails,
        "median_val_kl": median_kl,
        "mean_eval_waste_frac": mean_waste,
        "recent_eval_waste_samples": len(recent_waste),
        "recent_virgin_gates": recent_gate_summaries,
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
    """Strictly restrict VM management to CivRL workers (`civ5-rl-*` and `fc-rl-spot-*`), never controller or non-civ VMs."""
    return bool(name) and name != CONTROLLER_VM_NAME and name.startswith(MANAGED_WORKER_PREFIXES)


def _is_disposable_burst_vm(name: str) -> bool:
    """Return True for ephemeral burst workers (`*-burst-*` or `fc-rl-spot-*`) that should be deleted rather than stopped."""
    if not _is_managed_worker_vm(name):
        return False
    low = name.lower()
    return ("-burst-" in low) or low.startswith("fc-rl-spot-")


def vm_hourly_rate_usd(
    name: str,
    machine_type: str = "",
    *,
    is_gpu: Optional[bool] = None,
    cpu_fallback_usd: float = 0.52,
    gpu_fallback_usd: float = 0.85,
) -> float:
    """Return Spot SKU hourly rate (USD/hr) for a managed worker VM from machine_type and/or name."""
    nm = str(name or "").strip().lower()
    mt = str(machine_type or "").strip().lower().rsplit("/", 1)[-1]

    if "a2-highgpu-1g" in mt or "a100" in mt or "a100" in nm:
        return 1.10
    if (
        mt in {"g2-standard-16", "g2-standard-12", "g2-standard-8"}
        or mt.startswith("g2-standard-")
        or "l4" in mt
        or "l4" in nm
        or "gpu-v2" in nm
    ):
        return 0.45
    if "n2d-highcpu-128" in mt or "n2-highcpu-128" in mt:
        return 0.58
    if "n2-highcpu-96" in mt or "n2d-highcpu-96" in mt:
        return 0.44

    inferred_gpu = is_gpu
    if inferred_gpu is None:
        inferred_gpu = mt.startswith(("a2-", "g2-")) or ("learner" in nm) or ("gpu" in nm)
    return float(gpu_fallback_usd) if inferred_gpu else float(cpu_fallback_usd)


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
    """Additive spend: ledger_spend + unlogged_burn_since_ledger_update (floored by legacy estimated_live_burn_usd)."""
    ledger_val = max(0.0, float(ledger_spend_usd or 0.0))
    unlogged = max(0.0, float(state.get("unlogged_burn_since_ledger_update", 0.0) or 0.0))
    est_burn = max(0.0, float(state.get("estimated_live_burn_usd", 0.0) or 0.0))
    return max(ledger_val + unlogged, est_burn)


def accumulate_live_burn(snap: LabSnapshot, state: Dict[str, Any], cfg: HarnessConfig) -> float:
    """Estimate incremental live SKU VM/GPU + fixed infra burn with monotonic ledger reconciliation."""
    prev_burn = max(0.0, float(state.get("estimated_live_burn_usd", 0.0) or 0.0))
    prev_ledger = state.get("last_ledger_spend_usd")
    curr_ledger = max(0.0, float(snap.total_spend_usd or 0.0))
    last_poll_ts = state.get("last_poll_ts")

    if last_poll_ts is not None:
        dt_sec = max(0.0, float(snap.now_ts) - float(last_poll_ts))
        dt_hr = dt_sec / 3600.0
        vm_mtypes = getattr(snap, "vm_machine_types", None) or {}
        hourly_rate = max(0.0, float(cfg.controller_and_disks_hourly_usd))
        for vm in snap.running_cpu_vms:
            if vm == CONTROLLER_VM_NAME:
                continue
            hourly_rate += vm_hourly_rate_usd(
                vm,
                vm_mtypes.get(vm, ""),
                is_gpu=False,
                cpu_fallback_usd=cfg.cpu_vm_hourly_usd,
                gpu_fallback_usd=cfg.gpu_vm_hourly_usd,
            )
        for vm in snap.running_gpu_vms:
            if vm == CONTROLLER_VM_NAME:
                continue
            hourly_rate += vm_hourly_rate_usd(
                vm,
                vm_mtypes.get(vm, ""),
                is_gpu=True,
                cpu_fallback_usd=cfg.cpu_vm_hourly_usd,
                gpu_fallback_usd=cfg.gpu_vm_hourly_usd,
            )
        delta_burn = hourly_rate * dt_hr
        new_burn = round(prev_burn + delta_burn, 6)
    else:
        delta_burn = 0.0
        new_burn = round(prev_burn, 6)

    prev_unlogged = max(0.0, float(state.get("unlogged_burn_since_ledger_update", 0.0) or 0.0))
    if prev_ledger is None:
        state["last_ledger_spend_usd"] = curr_ledger
        unlogged = prev_unlogged + delta_burn
    elif curr_ledger > float(prev_ledger) + 1e-9:
        # Offset only by the actual ledger delta so effective_spend_usd NEVER steps backwards
        delta_ledger = curr_ledger - float(prev_ledger)
        state["last_ledger_spend_usd"] = curr_ledger
        unlogged = max(0.0, prev_unlogged + delta_burn - delta_ledger)
    else:
        unlogged = prev_unlogged + delta_burn

    state["unlogged_burn_since_ledger_update"] = round(unlogged, 6)
    state["estimated_live_burn_usd"] = new_burn
    return new_burn


def _persist_budget_state(
    cfg: HarnessConfig,
    *,
    now_ts: float,
    ledger_spend_usd: float,
    state: Dict[str, Any],
    effective_spend_usd: float,
    remaining_budget_usd: float,
    budget_halted: bool,
) -> None:
    payload = {
        "ts": now_ts,
        "total_budget_usd": cfg.total_budget_usd,
        "reserve_floor_usd": cfg.budget_reserve_usd,
        "ledger_spend_usd": round(max(0.0, float(ledger_spend_usd or 0.0)), 4),
        "unlogged_burn_since_ledger_update": round(
            max(0.0, float(state.get("unlogged_burn_since_ledger_update", 0.0) or 0.0)), 4
        ),
        "estimated_live_burn_usd": round(
            max(0.0, float(state.get("estimated_live_burn_usd", 0.0) or 0.0)), 4
        ),
        "effective_spend_usd": round(effective_spend_usd, 4),
        "remaining_budget_usd": round(remaining_budget_usd, 4),
        "budget_halted": bool(budget_halted),
    }
    _save_state_atomic(cfg.budget_state_path, payload)


def write_budget_halt_lock(
    lock_path: Path,
    *,
    now_ts: float,
    effective_spend_usd: float,
    remaining_budget_usd: float,
    reserve_floor_usd: float,
    force_stopped_vms: Sequence[str],
) -> Path:
    payload = {
        "ts": now_ts,
        "reason": "BUDGET_RESERVE_FLOOR_REACHED",
        "effective_spend_usd": round(effective_spend_usd, 4),
        "remaining_budget_usd": round(remaining_budget_usd, 4),
        "reserve_floor_usd": round(reserve_floor_usd, 4),
        "force_stopped_vms": list(force_stopped_vms),
    }
    _save_state_atomic(lock_path, payload)
    return lock_path


def force_stop_all_running_workers(
    snap: LabSnapshot,
    cfg: HarnessConfig,
    *,
    dry_run: bool = False,
    stop_vm_fn: Optional[Callable[[HarnessConfig, str], bool]] = None,
    delete_vm_fn: Optional[Callable[[HarnessConfig, str], bool]] = None,
) -> List[str]:
    """Force-stop persistent running workers and delete disposable burst VMs (running or unclaimed TERMINATED) at hard budget floor."""
    seen: set = set()
    targets: List[str] = []
    for name in list(snap.running_cpu_vms) + list(snap.running_gpu_vms):
        if _is_managed_worker_vm(name) and name not in seen:
            seen.add(name)
            targets.append(name)
    for name in list(snap.terminated_cpu_vms) + list(snap.terminated_gpu_vms):
        if _is_disposable_burst_vm(name) and name not in snap.active_claims and name not in seen:
            seen.add(name)
            targets.append(name)
    if dry_run or not targets:
        return []
    stopper = stop_vm_fn or (lambda c, n: stop_gcp_worker_vm(c, n))
    deleter = delete_vm_fn or (lambda c, n: delete_gcp_worker_vm(c, n))
    stopped: List[str] = []
    for vm in targets:
        ok = deleter(cfg, vm) if _is_disposable_burst_vm(vm) else stopper(cfg, vm)
        if ok:
            stopped.append(vm)
    return stopped


def _emit_budget_pacing_warnings(
    now_ts: float,
    effective_spend: float,
    remaining_budget: float,
    state: Dict[str, Any],
    cfg: HarnessConfig,
    *,
    dry_run: bool = False,
) -> List[float]:
    emitted_now: List[float] = []
    if remaining_budget <= cfg.budget_reserve_usd:
        return emitted_now
    seen = set(float(x) for x in state.get("budget_warnings_emitted", []))
    for threshold in BUDGET_PACING_THRESHOLDS_USD:
        if remaining_budget <= threshold and threshold not in seen:
            seen.add(threshold)
            emitted_now.append(threshold)
            if not dry_run:
                _append_decision(cfg.decisions_path, {
                    "ts": now_ts,
                    "event": "BUDGET_PACING_WARN",
                    "threshold_remaining_usd": threshold,
                    "effective_spend_usd": round(effective_spend, 4),
                    "remaining_budget_usd": round(remaining_budget, 4),
                })
    state["budget_warnings_emitted"] = sorted(seen, reverse=True)
    return emitted_now


def _compute_duty_from_ring(ring: Sequence[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float], Optional[float], int]:
    active = [s for s in ring if s.get("active_poll")]
    n = len(active)
    if n == 0:
        return (None, None, None, 0)
    cpu_duty = sum(1 for s in active if int(s.get("running_cpu", 0) or 0) > 0) / n
    gpu_duty = sum(1 for s in active if int(s.get("running_gpu", 0) or 0) > 0) / n
    l4_duty = sum(1 for s in active if int(s.get("running_l4", 0) or 0) > 0) / n
    return (round(cpu_duty, 4), round(gpu_duty, 4), round(l4_duty, 4), n)


def update_telemetry_ring(snap: LabSnapshot, state: Dict[str, Any], cfg: HarnessConfig) -> Dict[str, Any]:
    """Maintain rolling 24h telemetry ring in state['telemetry_ring'] and active compute time since promo."""
    ring: List[Dict[str, Any]] = list(state.get("telemetry_ring", []))
    last_poll_ts = state.get("last_poll_ts")
    dt_sec = max(0.0, float(snap.now_ts) - float(last_poll_ts)) if last_poll_ts is not None else 0.0
    dt_sec = min(dt_sec, 3600.0)  # Cap single-poll gap to avoid clock-jump spikes

    promo_count = max(0, int(snap.total_virgin_gates) - int(snap.failed_virgin_gates))
    prev_promo_count = state.get("last_promo_count")
    if prev_promo_count is not None and promo_count > int(prev_promo_count):
        state["active_compute_sec_since_promo"] = 0.0
    state["last_promo_count"] = promo_count

    if len(snap.running_cpu_vms) > 0 or len(snap.running_gpu_vms) > 0:
        prev_active = float(state.get("active_compute_sec_since_promo", 0.0) or 0.0)
        state["active_compute_sec_since_promo"] = round(prev_active + dt_sec, 2)

    running_l4 = sum(1 for v in snap.running_gpu_vms if "gpu-v2" in v.lower() or "l4" in v.lower())
    active_poll = (
        len(snap.running_cpu_vms) > 0
        or len(snap.running_gpu_vms) > 0
        or snap.active_subagents > 0
        or len(snap.running_gates) > 0
    )
    ring.append({
        "ts": float(snap.now_ts),
        "running_cpu": len(snap.running_cpu_vms),
        "running_gpu": len(snap.running_gpu_vms),
        "running_l4": running_l4,
        "active_subagents": int(snap.active_subagents),
        "running_gates": len(snap.running_gates),
        "active_poll": bool(active_poll),
        "dt_sec": round(dt_sec, 2),
    })
    cutoff = float(snap.now_ts) - TELEMETRY_RING_WINDOW_SEC
    ring = [s for s in ring if float(s.get("ts", 0.0) or 0.0) >= cutoff][-500:]
    state["telemetry_ring"] = ring

    cpu_d, gpu_d, l4_d, active_polls = _compute_duty_from_ring(ring)
    return {
        "cpu_duty_pct": cpu_d,
        "gpu_duty_pct": gpu_d,
        "l4_duty_pct": l4_d,
        "active_duty_polls": active_polls,
        "active_compute_sec_since_promo": float(state.get("active_compute_sec_since_promo", 0.0) or 0.0),
    }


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


def _gate_blocking_seconds(snap: LabSnapshot, state: Dict[str, Any]) -> float:
    if not snap.running_gates:
        return 0.0
    starts: List[float] = []
    defer_ts = state.get("gate_defer_since_ts")
    if defer_ts is not None:
        try:
            starts.append(float(defer_ts))
        except (TypeError, ValueError):
            pass
    for g in snap.running_gates:
        uts = g.get("updated_ts")
        if uts is not None:
            try:
                starts.append(float(uts))
            except (TypeError, ValueError):
                pass
    if not starts:
        return 0.0
    return max(0.0, float(snap.now_ts) - min(starts))


def evaluate_triggers(
    snap: LabSnapshot,
    state: Dict[str, Any],
    cfg: HarnessConfig,
) -> List[Dict[str, Any]]:
    """Pure decision engine implementing queue-first dispatch, structural-pivot triggers, and 3-lens council."""
    triggers: List[Dict[str, Any]] = []
    effective_spend = compute_effective_spend(snap.total_spend_usd, state)
    remaining_budget = cfg.total_budget_usd - effective_spend
    if remaining_budget <= cfg.budget_reserve_usd:
        return []  # Respect hard budget floor — never push new compute spend

    last_fired: Dict[str, float] = state.get("last_fired", {})
    cooldown_sec = cfg.alarm_cooldown_min * 60.0
    gate_running = len(snap.running_gates) > 0
    gate_blocking_sec = _gate_blocking_seconds(snap, state)
    gate_defer_expired = gate_running and (gate_blocking_sec >= cfg.gate_defer_max_min * 60.0)
    defer_tmux_for_gate = gate_running and (not gate_defer_expired)

    def can_fire(name: str, custom_cooldown_sec: Optional[float] = None) -> bool:
        cd = cooldown_sec if custom_cooldown_sec is None else custom_cooldown_sec
        return (snap.now_ts - float(last_fired.get(name, 0.0))) >= cd

    has_overdue_p0 = len(snap.open_overdue_p0_actions) > 0

    # 1a. Overdue P0 Red-Team Action (priority 1; suppresses UNDERUTILIZATION while overdue P0 exists)
    if has_overdue_p0 and can_fire("REDTEAM_ACTION_OVERDUE", custom_cooldown_sec=30 * 60.0):
        ids = [str(a.get("action_id", "?")) for a in snap.open_overdue_p0_actions[:3]]
        triggers.append({
            "kind": "REDTEAM_ACTION_OVERDUE",
            "priority": 1,
            "reason": (
                f"{len(snap.open_overdue_p0_actions)} P0 red-team action(s) overdue in runs/redteam_actions.jsonl "
                f"({ids}). Claim and verify/falsify before launching more frozen-ref waves!"
            ),
        })

    # 1b. Idle prompt guard (controller stopped completely)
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

    # 2b. Structural-Pivot Triggers (shared 90m STRUCTURAL_PIVOT_ATTEMPT meta-cooldown;
    #     NEVER permanently silenced by running_gates > 0 — opens action immediately and defers tmux until clear or >45m!)
    pivot_ready = can_fire(
        "STRUCTURAL_PIVOT_ATTEMPT",
        custom_cooldown_sec=cfg.structural_pivot_cooldown_min * 60.0,
    )
    if pivot_ready:
        active_compute_sec = max(
            float(snap.active_compute_sec_since_promo or 0.0),
            float(state.get("active_compute_sec_since_promo", 0.0) or 0.0),
        )
        gates_since_promo = int(snap.recent_zero_promo_streak)

        # CHAINED_ANCHOR_STALL (priority 2)
        if (active_compute_sec >= 6 * 3600.0 and gates_since_promo >= 6) or (snap.consecutive_frozen_ref_fails >= 3):
            triggers.append({
                "kind": "CHAINED_ANCHOR_STALL",
                "priority": 2,
                "defer_tmux": defer_tmux_for_gate,
                "action_priority": "P0",
                "action_category": "PARADIGM",
                "reason": (
                    f"Chained anchor stall: active_compute_since_promo={active_compute_sec/3600.0:.1f}h, "
                    f"gates_since_promo={gates_since_promo}, consecutive_frozen_ref_fails={snap.consecutive_frozen_ref_fails}. "
                    "Break out of offline_1step_frozen_ref basin immediately!"
                ),
            })

        # MICRO_STEP_DEADLOCK (priority 2)
        if snap.consecutive_micro_step_fails >= 4:
            triggers.append({
                "kind": "MICRO_STEP_DEADLOCK",
                "priority": 2,
                "defer_tmux": defer_tmux_for_gate,
                "action_priority": "P0",
                "action_category": "PARADIGM",
                "reason": (
                    f"Micro-step deadlock: {snap.consecutive_micro_step_fails} consecutive failed virgin gates "
                    f"with |net_wins|<=2 and val_mean_sub_kl<0.03 (median_val_kl={snap.median_val_kl}). "
                    "Trust-region KL is too tight to move policy off the baseline!"
                ),
            })

        # EVAL_OVERHEAD_HIGH (priority 3)
        if (
            snap.mean_eval_waste_frac is not None
            and snap.mean_eval_waste_frac > 0.30
            and snap.recent_eval_waste_samples >= 3
        ):
            triggers.append({
                "kind": "EVAL_OVERHEAD_HIGH",
                "priority": 3,
                "defer_tmux": defer_tmux_for_gate,
                "action_priority": "P1",
                "action_category": "SYSTEMS",
                "reason": (
                    f"Eval overhead high: mean_eval_waste_frac={snap.mean_eval_waste_frac*100:.1f}% "
                    f"(>30%) across last {snap.recent_eval_waste_samples} fleet runs. Optimize warm-pool / sync overhead."
                ),
            })

        # SCREEN_OVERFIT_ALARM (priority 2 — replaces blind utilization busywork)
        if (
            snap.screen_virgin_gap_pp is not None
            and snap.screen_virgin_gap_pp < cfg.screen_overfit_gap_pp
        ):
            triggers.append({
                "kind": "SCREEN_OVERFIT_ALARM",
                "priority": 2,
                "defer_tmux": defer_tmux_for_gate,
                "action_priority": "P0",
                "action_category": "PARADIGM",
                "reason": (
                    f"Screen-vs-virgin overfit alarm: rolling (virgin - screen) gap = {snap.screen_virgin_gap_pp:+.2f}pp "
                    f"(< {cfg.screen_overfit_gap_pp:+.1f}pp across {snap.screen_virgin_gap_samples} paired gates). "
                    "Audit screen-cache baseline bias and refresh screening seeds before more GPU spend!"
                ),
            })

        # VALUE_CALIBRATION_DRIFT (priority 2)
        val_ev_bad = snap.heldout_val_ev is not None and snap.heldout_val_ev < cfg.min_val_ev
        auroc_bad = snap.heldout_cap_risk_auroc is not None and snap.heldout_cap_risk_auroc < cfg.min_cap_risk_auroc
        if val_ev_bad or auroc_bad:
            triggers.append({
                "kind": "VALUE_CALIBRATION_DRIFT",
                "priority": 2,
                "defer_tmux": defer_tmux_for_gate,
                "action_priority": "P0",
                "action_category": "PARADIGM",
                "reason": (
                    f"Held-out value calibration drift: val_EV={snap.heldout_val_ev} (min {cfg.min_val_ev}), "
                    f"cap_risk_auroc={snap.heldout_cap_risk_auroc} (min {cfg.min_cap_risk_auroc}). "
                    "Fix value target support / held-out critic calibration before next RL iteration!"
                ),
            })

        # LEARNING_VELOCITY_STALL (inside shared STRUCTURAL_PIVOT_ATTEMPT cooldown — prevents hourly council spam!)
        zero_imp_per_5usd = (
            snap.spend_since_last_confirmed_usd >= cfg.velocity_stall_spend_usd
            and snap.confirmed_improvements == 0
        )
        missing_causal_backing = (
            snap.total_virgin_gates >= 3
            and snap.causal_cf_count == 0
            and snap.spend_since_last_confirmed_usd >= cfg.velocity_stall_spend_usd
        )
        stall_cd_sec = max(cfg.structural_pivot_cooldown_min, cfg.council_backstop_min) * 60.0
        if (
            (not has_overdue_p0)
            and (zero_imp_per_5usd or missing_causal_backing)
            and can_fire("LEARNING_VELOCITY_STALL", custom_cooldown_sec=stall_cd_sec)
        ):
            triggers.append({
                "kind": "LEARNING_VELOCITY_STALL",
                "priority": 3,
                "defer_tmux": defer_tmux_for_gate,
                "action_priority": "P1",
                "action_category": "PARADIGM",
                "reason": (
                    f"Learning-velocity stall: ${snap.spend_since_last_confirmed_usd:.2f} spent with "
                    f"{snap.confirmed_improvements} confirmed improvements and {snap.causal_cf_count} causal_cf studies "
                    f"(threshold: ${cfg.velocity_stall_spend_usd:.0f}/improvement). Run causal counterfactual diagnosis before further GPU spend!"
                ),
            })

    # 3. Diagnostic-Only Council & Plateau-Breaker
    #    PLATEAU_BREAKER is NO LONGER permanently blacked out by running_gates > 0 — after 45m gate defer it breaks through!
    council_attempt_ready = can_fire(
        "COUNCIL_ATTEMPT",
        custom_cooldown_sec=cfg.council_attempt_cooldown_min * 60.0,
    )
    if council_attempt_ready:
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
        allow_plateau = (not gate_running) or gate_defer_expired
        if allow_plateau and screen_disconnect and plateau_hit and can_fire("PLATEAU_BREAKER", custom_cooldown_sec=60 * 60.0):
            triggers.append({
                "kind": "PLATEAU_BREAKER",
                "priority": 3,
                "reason": (
                    f"{new_failed_gates} consecutive screen winners failed virgin gates since last audit "
                    f"(streak={snap.recent_zero_promo_streak}, {snap.minutes_since_last_promotion or 0.0:.0f} min without promotion). "
                    "Diagnose screen->virgin disconnect & recurring gameplay failure."
                ),
            })
        elif (not gate_running) and screen_disconnect and can_fire("COUNCIL_ON_GATE_FAIL", custom_cooldown_sec=45 * 60.0):
            triggers.append({
                "kind": "COUNCIL_ON_GATE_FAIL",
                "priority": 3,
                "reason": (
                    f"{new_failed_gates} virgin gates failed since last audit ({last_audited_failed}->{snap.failed_virgin_gates}). "
                    "Triggering diagnostic 3-model council."
                ),
            })
        elif (not gate_running) and can_fire("COUNCIL_BACKSTOP", custom_cooldown_sec=cfg.council_backstop_min * 60.0):
            triggers.append({
                "kind": "COUNCIL_BACKSTOP",
                "priority": 4,
                "reason": f"{cfg.council_backstop_min:.0f}-minute diagnostic council backstop.",
            })

    # 5. Standing Role Periodic Triggers: CIV_INVESTIGATOR_DUE & REFEREE_AUDIT_DUE
    last_inv_ts = state.get("last_investigator_ts")
    last_inv_failed = state.get("last_investigator_failed_gates")
    inv_time_due = (
        last_inv_ts is not None
        and (snap.now_ts - float(last_inv_ts)) >= cfg.civ_investigator_interval_min * 60.0
    )
    inv_gate_fail_due = (
        last_inv_failed is not None
        and snap.failed_virgin_gates > int(last_inv_failed)
    )
    if (not gate_running) and (inv_time_due or inv_gate_fail_due) and can_fire("CIV_INVESTIGATOR_DUE", custom_cooldown_sec=45 * 60.0):
        triggers.append({
            "kind": "CIV_INVESTIGATOR_DUE",
            "priority": 3,
            "reason": (
                f"Standing Civ V Gameplay Investigator due "
                f"(periodic={inv_time_due}, new_failed_gate={inv_gate_fail_due}; zero-GPU 3-model loss forensics)."
            ),
        })

    last_ref_ts = state.get("last_referee_ts")
    last_ref_gates = state.get("last_referee_virgin_gates")
    last_ref_cpp = str(state.get("last_referee_cpp_hash", "") or "")
    audited_running = set(str(x) for x in state.get("referee_audited_running_gates", []))
    ref_cpp_changed = bool(snap.cpp_policy_diff_hash) and (snap.cpp_policy_diff_hash != last_ref_cpp)
    ref_post_gate = last_ref_gates is not None and snap.total_virgin_gates > int(last_ref_gates)
    ref_pre_gate = last_ref_gates is not None and any(
        str(g.get("candidate_id", "")) not in audited_running
        for g in snap.running_gates
        if g.get("candidate_id")
    )
    ref_time_due = (
        last_ref_ts is not None
        and (snap.now_ts - float(last_ref_ts)) >= cfg.referee_audit_interval_min * 60.0
    )
    if (ref_cpp_changed or ref_post_gate or ref_pre_gate or ref_time_due) and can_fire("REFEREE_AUDIT_DUE", custom_cooldown_sec=15 * 60.0):
        triggers.append({
            "kind": "REFEREE_AUDIT_DUE",
            "priority": 2,
            "reason": (
                f"Independent Referee audit due (cpp_diff={ref_cpp_changed}, pre_gate={ref_pre_gate}, "
                f"post_gate={ref_post_gate}, periodic={ref_time_due})."
            ),
        })

    triggers.sort(key=lambda x: x["priority"])
    return triggers


def build_council_evidence_bundle(
    snap: LabSnapshot,
    triggers: Sequence[Dict[str, Any]],
    cfg: HarnessConfig,
    taste_stats: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, str]:
    """Build deterministic inline runs/council_context/<ts>_bundle.md for 3-lens Red-Team Council."""
    ctx_dir = cfg.repo_dir / "runs" / "council_context"
    ctx_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = time.strftime("%Y%m%d_%H%M%S", time.gmtime(snap.now_ts))
    bundle_path = ctx_dir / f"{ts_tag}_bundle.md"

    taste_digest = format_taste_digest(cfg.outcomes_path, cfg.hypotheses_path, stats=taste_stats)
    taste_brief = format_taste_memory_brief(cfg.hypotheses_path)
    ledger_info = parse_ledger(cfg.ledger_path, now_ts=snap.now_ts, queue_path=cfg.queue_path, outcomes_path=cfg.outcomes_path)
    open_actions = list_redteam_actions(cfg.actions_path, states=("OPEN", "IN_PROGRESS"))

    lines = [
        f"# 3-Lens Red-Team Council Evidence Bundle ({ts_tag} UTC)",
        "",
        "## Active Triggers",
    ]
    for t in triggers:
        lines.append(f"- `{t.get('kind')}` (P{t.get('priority')}): {t.get('reason')}")

    lines.extend([
        "",
        "## Live Lab Metrics",
        f"- Virgin gates: `{snap.total_virgin_gates}` total / `{snap.failed_virgin_gates}` failed / streak=`{snap.recent_zero_promo_streak}` / mins_since_promo=`{snap.minutes_since_last_promotion}`",
        f"- Velocity: screens/hr=`{snap.screens_per_hr:.2f}`, virgin_evals/hr=`{snap.virgin_evals_per_hr:.2f}`, active_compute_since_promo=`{snap.active_compute_sec_since_promo/3600.0:.2f}h`, chained_anchor_advances_24h=`{snap.chained_anchor_advances_24h}`",
        f"- Spend: ledger_usd=`${snap.total_spend_usd:.2f}` / budget=`${cfg.total_budget_usd:.2f}` (reserve `${cfg.budget_reserve_usd:.2f}`)",
        f"- Fleet: CPU=`{len(snap.running_cpu_vms)}run/{len(snap.unclaimed_idle_vms)}unclaimed_idle`, GPU=`{len(snap.running_gpu_vms)}run/{len(snap.unclaimed_idle_gpu_vms)}unclaimed_idle`, duty(cpu/gpu/l4)=`{snap.cpu_duty_pct}/{snap.gpu_duty_pct}/{snap.l4_duty_pct}`",
        f"- Queue & Agents: queued=`{len(snap.queued_candidates)}`, running_gates=`{len(snap.running_gates)}`, active=`{snap.active_subagents}sub/{snap.active_tasks}task`, git_behind=`{snap.git_behind_count}`",
        "",
        "## Train KL / Anchor / Overhead Digest",
        f"- `median_val_kl`: `{snap.median_val_kl}` | `consecutive_frozen_ref_fails`: `{snap.consecutive_frozen_ref_fails}` | `consecutive_micro_step_fails`: `{snap.consecutive_micro_step_fails}`",
        f"- `mean_eval_waste_frac`: `{snap.mean_eval_waste_frac}` (samples=`{snap.recent_eval_waste_samples}`)",
    ])
    for g in ledger_info.get("recent_virgin_gates", [])[-6:]:
        lines.append(
            f"  - gate `{g['wave_id']}` cand=`{g['candidate']}` promo=`{g['promoted']}` "
            f"family=`{g['paradigm_family']}` anchor=`{g['anchor_mode']}` kl=`{g['val_mean_sub_kl']}` "
            f"net_wins=`{g['net_wins']}` cost=`${g['cost_usd']}` wall=`{g['wall_minutes']}m`"
        )

    lines.extend([
        "",
        "## Empirical Taste Scorecard & Priors/Dead-Ends",
        f"- Scorecard: {taste_digest or 'none'}",
        f"- Priors/Dead-Ends: {taste_brief or 'none'}",
        "",
        f"## Open Red-Team Actions ({len(open_actions)})",
    ])
    if open_actions:
        for a in open_actions[-10:]:
            overdue = float(a.get("due_ts", float("inf"))) <= snap.now_ts
            lines.append(
                f"- `{a.get('action_id')}` [{a.get('priority')}/{a.get('category')}/{a.get('state')}{'/OVERDUE' if overdue else ''}]: {a.get('finding')}"
            )
    else:
        lines.append("- None")

    bundle_text = "\n".join(lines) + "\n"
    bundle_path.write_text(bundle_text, encoding="utf-8")
    return bundle_path, bundle_text


def parse_three_lens_findings(critique_text: str) -> List[Dict[str, str]]:
    """Extract [SYSTEMS], [PARADIGM], [GAMEPLAY] findings from peer critique text."""
    findings: List[Dict[str, str]] = []
    if not critique_text:
        return findings
    pat = re.compile(
        r"^\s*(?:[-*•]+|\d+[.)])?\s*\*?\*?\[(SYSTEMS|PARADIGM|GAMEPLAY)\]\*?\*?\s*(?:\((P[012])\))?\s*[:\-–]?\s*(.+)$",
        re.IGNORECASE,
    )
    for raw in critique_text.splitlines():
        m = pat.match(raw.strip())
        if not m:
            continue
        cat = m.group(1).upper()
        explicit_prio = m.group(2).upper() if m.group(2) else ""
        body = m.group(3).strip()
        if not body:
            continue
        if explicit_prio:
            prio = explicit_prio
        elif "P0" in body.upper() or cat == "PARADIGM":
            prio = "P0"
        else:
            prio = "P1"
        findings.append({"category": cat, "priority": prio, "finding": body[:500]})
    return findings


def run_external_peer_critique(
    snap: LabSnapshot,
    triggers: Sequence[Dict[str, Any]],
    cfg: HarnessConfig,
    timeout_sec: int = 180,
    taste_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Invoke cross-model CLI peers (codex via stdin bundle, claude --print) with 3-lens evidence packet."""
    critique_dir = cfg.repo_dir / "runs" / "council_critiques"
    critique_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = time.strftime("%Y%m%d_%H%M%S", time.gmtime(snap.now_ts))
    bundle_path, bundle_text = build_council_evidence_bundle(snap, triggers, cfg, taste_stats=taste_stats)

    prompt = (
        "You are an independent adversarial Red-Team Reviewer auditing the Civ5 RL lab.\n"
        "Use the inline Evidence Bundle below (and read-only repo inspection if needed).\n"
        "Respond with EXACTLY 3 concrete, evidence-cited findings — one per mandatory lens:\n"
        "- [SYSTEMS] (P0 or P1): Cite exact file:line or metric + concrete diff/command to fix the #1 systems/GPU/eval-overhead bottleneck.\n"
        "- [PARADIGM] (P0 or P1): Cite exact file:line or KL/anchor metric + concrete structural RL/training pivot to break the plateau.\n"
        "- [GAMEPLAY] (P0 or P1): Cite exact file:line or loss metric + concrete gameplay/curriculum/search fix.\n"
        "Every line MUST start with `[SYSTEMS]`, `[PARADIGM]`, or `[GAMEPLAY]`, cite `file:line` or a metric from the bundle, "
        "and end with a concrete diff or command."
    )
    codex_stdin = f"{prompt}\n\nEvidence bundle path: {bundle_path}\n\n---\n\n{bundle_text}"
    claude_prompt = f"{prompt}\n\nEvidence bundle path: {bundle_path}\n\n---\n\n{bundle_text}"

    outputs: Dict[str, str] = {}

    if shutil.which("codex"):
        try:
            res = subprocess.run(
                ["codex", "exec", "--skip-git-repo-check", "--ephemeral", "-s", "read-only", "-"],
                input=codex_stdin,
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
                for item in parse_three_lens_findings(txt):
                    open_redteam_action(
                        cfg.actions_path,
                        source="codex",
                        priority=item["priority"],
                        category=item["category"],
                        finding=item["finding"],
                        source_ref=str(out_file),
                        waves_at_open=snap.total_virgin_gates,
                        now_ts=snap.now_ts,
                    )
        except Exception:
            pass

    if shutil.which("claude"):
        try:
            res = subprocess.run(
                ["claude", "--print", "--allowedTools", "Read,Glob,Grep", "--", claude_prompt],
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
                for item in parse_three_lens_findings(txt):
                    open_redteam_action(
                        cfg.actions_path,
                        source="claude",
                        priority=item["priority"],
                        category=item["category"],
                        finding=item["finding"],
                        source_ref=str(out_file),
                        waves_at_open=snap.total_virgin_gates,
                        now_ts=snap.now_ts,
                    )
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
    has_overdue_p0 = any(t["kind"] == "REDTEAM_ACTION_OVERDUE" for t in triggers)
    peer_note = ""
    if peer_files:
        peer_list = ", ".join(f"{k}={v}" for k, v in sorted(peer_files.items()))
        peer_note = f" READ 3-LENS PEER CRITIQUE(S) FIRST: {peer_list} — claim/verify or falsify each action in runs/redteam_actions.jsonl. "

    if any(t["kind"] == "REFEREE_P0_BLOCKER" for t in triggers):
        action_tail = (
            "STOP — REFEREE P0 BLOCKER DETECTED! Read runs/referee_audit_latest.md and claim/fix every P0 action "
            "in runs/redteam_actions.jsonl BEFORE launching the next GPU wave!"
        )
    elif has_overdue_p0 and not needs_council:
        action_tail = (
            "Claim overdue P0 actions in runs/redteam_actions.jsonl (scripts/fc_lab_coord.py action-claim -> action-verify|action-falsify) "
            "before launching further frozen-ref waves!"
        )
    elif needs_council:
        action_tail = (
            f"{peer_note}Run focused 3-Lens Event-Driven Audit (all Model='inherit' -> Gemini 4 Neon high): "
            "spawn 2 lean read-only subagents — (1) Bug/Signal & Per-Loss Forensics Analyst on the latest failed gate, "
            "(2) SOTA/Velocity Scout — plus execute/verify opened actions in runs/redteam_actions.jsonl. "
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


def _collect_cpp_policy_diff_hash(repo_dir: Path) -> str:
    if not (repo_dir / ".git").exists():
        return ""
    diff = _run_cmd(["git", "-C", str(repo_dir), "diff", "HEAD", "--", "cpp/policy/"], timeout=10)
    if not diff.strip():
        return ""
    return hashlib.sha256(diff.encode("utf-8", errors="replace")).hexdigest()[:16]


def _collect_latest_heldout_calibration(repo_dir: Path) -> Tuple[Optional[float], Optional[float]]:
    online_dir = repo_dir / "runs" / "online_rl"
    if not online_dir.is_dir():
        return (None, None)
    m_files = sorted(
        [p for p in online_dir.glob("*/iter_*/metrics.json") if p.is_file()],
        key=lambda p: _safe_mtime(p),
        reverse=True,
    )
    for mp in m_files[:3]:
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        ov = data.get("offline_val") if isinstance(data.get("offline_val"), dict) else {}
        le = data.get("last_epoch") if isinstance(data.get("last_epoch"), dict) else {}
        val_ev = None
        for src in (ov, data, le):
            val_ev = _extract_optional_float(src, "val_explained_variance", "val_ev", "heldout_val_ev")
            if val_ev is not None:
                break
        auroc = None
        for src in (ov, data, le):
            auroc = _extract_optional_float(
                src,
                "val_cap_risk_auroc",
                "val_cap_risk_20t_auroc",
                "cap_risk_auroc",
                "heldout_cap_risk_auroc",
            )
            if auroc is not None:
                break
        if val_ev is not None or auroc is not None:
            return (val_ev, auroc)
    return (None, None)


def _collect_git_behind_count(repo_dir: Path) -> int:
    if not (repo_dir / ".git").exists():
        return 0
    for revspec in ("HEAD..origin/main", "HEAD..@{u}"):
        out = _run_cmd(["git", "-C", str(repo_dir), "rev-list", "--count", revspec], timeout=10).strip()
        if out.isdigit():
            return int(out)
    return 0


def _collect_eval_waste_metrics(repo_dir: Path, ledger: Dict[str, Any]) -> Tuple[Optional[float], int]:
    samples: List[float] = []
    if ledger.get("mean_eval_waste_frac") is not None and int(ledger.get("recent_eval_waste_samples", 0) or 0) > 0:
        # Ledger already aggregated recent waste fractions
        return (float(ledger["mean_eval_waste_frac"]), int(ledger["recent_eval_waste_samples"]))
    runs_dir = repo_dir / "runs"
    if runs_dir.exists():
        fleet_files = sorted(
            [p for p in runs_dir.glob("*fleet*.json") if p.is_file()],
            key=lambda p: _safe_mtime(p),
        )[-6:]
        for fp in fleet_files:
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            wf = _extract_optional_float(data, "eval_waste_frac", "overhead_frac")
            if wf is None:
                oh = _extract_optional_float(data, "overhead_sec", "eval_overhead_sec")
                tot = _extract_optional_float(data, "wall_s", "total_sec", "elapsed_sec")
                if oh is not None and tot is not None and tot > 0:
                    wf = max(0.0, min(1.0, oh / tot))
            if wf is not None:
                samples.append(wf)
    if not samples:
        return (None, 0)
    return (round(sum(samples) / len(samples), 4), len(samples))


def collect_live_snapshot(cfg: HarnessConfig) -> LabSnapshot:
    now_ts = time.time()
    ledger = parse_ledger(cfg.ledger_path, now_ts=now_ts, queue_path=cfg.queue_path, outcomes_path=cfg.outcomes_path)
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
    terminated_gpu: List[str] = []
    vm_machine_types: Dict[str, str] = {}
    try:
        vms = json.loads(vm_json_raw) if vm_json_raw.strip() else []
    except json.JSONDecodeError:
        vms = []
    for vm in vms:
        name = str(vm.get("name", ""))
        if not _is_managed_worker_vm(name):
            continue
        mtype = str(vm.get("machineType", "")).rsplit("/", 1)[-1]
        vm_machine_types[name] = mtype
        status = str(vm.get("status", ""))
        low_name = name.lower()
        is_gpu = (
            mtype.startswith(("a2-", "g2-"))
            or "learner" in low_name
            or "gpu" in low_name
            or "a100" in low_name
            or "l4" in low_name
        )
        if is_gpu:
            if status == "RUNNING":
                running_gpu.append(name)
            elif status == "TERMINATED":
                terminated_gpu.append(name)
        else:
            if status == "RUNNING":
                running_cpu.append(name)
            elif status == "TERMINATED":
                terminated_cpu.append(name)

    unclaimed_idle = [v for v in terminated_cpu if v not in claims]
    unclaimed_idle_gpu = [v for v in terminated_gpu if v not in claims]
    prev_state = _load_state(cfg.state_path)
    cpu_d, gpu_d, l4_d, active_polls = _compute_duty_from_ring(prev_state.get("telemetry_ring", []))
    mean_waste, waste_samples = _collect_eval_waste_metrics(cfg.repo_dir, ledger)
    overdue_p0 = get_overdue_p0_actions(cfg.actions_path, now_ts=now_ts)
    git_behind = _collect_git_behind_count(cfg.repo_dir)
    cpp_diff_hash = _collect_cpp_policy_diff_hash(cfg.repo_dir)
    cal_val_ev, cal_auroc = _collect_latest_heldout_calibration(cfg.repo_dir)
    eff_val_ev = ledger["heldout_val_ev"] if ledger["heldout_val_ev"] is not None else cal_val_ev
    eff_auroc = ledger["heldout_cap_risk_auroc"] if ledger["heldout_cap_risk_auroc"] is not None else cal_auroc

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
        terminated_gpu_vms=terminated_gpu,
        unclaimed_idle_gpu_vms=unclaimed_idle_gpu,
        cpu_duty_pct=cpu_d,
        gpu_duty_pct=gpu_d,
        l4_duty_pct=l4_d,
        active_compute_sec_since_promo=float(prev_state.get("active_compute_sec_since_promo", 0.0) or 0.0),
        chained_anchor_advances_24h=int(ledger["chained_anchor_advances_24h"]),
        median_val_kl=ledger["median_val_kl"],
        mean_eval_waste_frac=mean_waste,
        open_overdue_p0_actions=overdue_p0,
        git_behind_count=git_behind,
        consecutive_frozen_ref_fails=int(ledger["consecutive_frozen_ref_fails"]),
        consecutive_micro_step_fails=int(ledger["consecutive_micro_step_fails"]),
        active_duty_polls=active_polls,
        recent_eval_waste_samples=waste_samples,
        vm_machine_types=vm_machine_types,
        screen_virgin_gap_pp=ledger["screen_virgin_gap_pp"],
        screen_virgin_gap_samples=int(ledger["screen_virgin_gap_samples"]),
        heldout_val_ev=eff_val_ev,
        heldout_cap_risk_auroc=eff_auroc,
        confirmed_improvements=int(ledger["confirmed_improvements"]),
        spend_since_last_confirmed_usd=float(ledger["spend_since_last_confirmed_usd"]),
        causal_cf_count=int(ledger["causal_cf_count"]),
        cpp_policy_diff_hash=cpp_diff_hash,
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


def _tmux_pane_recently_active(tmux_session: str, now_ts: float, grace_sec: float = 300.0) -> bool:
    """Return True if tmux reports window_activity within the last `grace_sec` seconds."""
    raw = _run_cmd(
        ["tmux", "display-message", "-p", "-t", tmux_session, "#{window_activity}"],
        timeout=5,
    ).strip()
    if raw.isdigit():
        try:
            act_ts = float(int(raw))
            return (now_ts - act_ts) < float(grace_sec)
        except ValueError:
            return False
    return False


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


def delete_gcp_worker_vm(cfg: HarnessConfig, name: str, zone: Optional[str] = None) -> bool:
    """Delete a single managed disposable burst VM via `gcloud compute instances delete --quiet`."""
    if not _is_disposable_burst_vm(name):
        return False
    resolved_zone = zone or _lookup_vm_zone(cfg, name)
    if not resolved_zone:
        print(f"[harness-watchdog] WARN: could not resolve zone for VM {name}", file=sys.stderr, flush=True)
        return False
    del_cmd = [
        "gcloud", "compute", "instances", "delete", name,
        f"--zone={resolved_zone}",
        f"--project={cfg.gcp_project}",
        "--quiet",
    ]
    if cfg.gcp_account:
        del_cmd.insert(5, f"--account={cfg.gcp_account}")
    try:
        res = subprocess.run(del_cmd, capture_output=True, text=True, timeout=180, check=False)
    except (subprocess.TimeoutExpired, OSError) as exc:
        print(f"[harness-watchdog] WARN: failed deleting {name}: {exc}", file=sys.stderr, flush=True)
        return False
    if res.returncode != 0:
        err = (res.stderr or "").strip()
        if "was not found" in err.lower() or "not found" in err.lower():
            return True
        print(
            f"[harness-watchdog] WARN: gcloud delete {name} failed (rc={res.returncode}): {err}",
            file=sys.stderr,
            flush=True,
        )
        return False
    return True


def stop_unclaimed_running_workers(
    cfg: HarnessConfig,
    stop_vm_fn: Optional[Callable[[HarnessConfig, str, Optional[str]], bool]] = None,
    delete_vm_fn: Optional[Callable[[HarnessConfig, str, Optional[str]], bool]] = None,
) -> List[str]:
    """Stop unclaimed running persistent workers and delete unclaimed disposable burst VMs (RUNNING or TERMINATED)."""
    claims = list_active_claims(cfg.claims_dir, purge_expired=True)
    gcloud_cmd = [
        "gcloud", "compute", "instances", "list",
        f"--project={cfg.gcp_project}",
        "--filter=status=(RUNNING,TERMINATED)",
        "--format=json(name,zone,status)",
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
    deleter = delete_vm_fn or delete_gcp_worker_vm
    for vm in vms:
        name = str(vm.get("name", ""))
        zone = str(vm.get("zone", "")).rsplit("/", 1)[-1]
        status = str(vm.get("status", "RUNNING")).upper()
        if not _is_managed_worker_vm(name) or name in claims:
            continue
        if _is_disposable_burst_vm(name):
            if status in {"RUNNING", "TERMINATED"} and deleter(cfg, name, zone or None):
                stopped.append(name)
        elif status == "RUNNING":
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
    delete_vm_fn: Optional[Callable[[HarnessConfig, str], bool]] = None,
) -> List[str]:
    """Reap unclaimed running workers (>=2 polls & >=9 min) and sweep unclaimed TERMINATED disposable burst VMs."""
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
    deleter = delete_vm_fn or (lambda c, n: delete_gcp_worker_vm(c, n))

    for vm in unclaimed_running:
        if vm not in since_map:
            since_map[vm] = float(snap.now_ts)
            polls_map[vm] = 1
        else:
            polls_map[vm] = int(polls_map.get(vm, 1)) + 1

        elapsed_sec = float(snap.now_ts) - float(since_map[vm])
        if polls_map[vm] >= cfg.orphan_vm_min_polls and elapsed_sec >= grace_sec:
            if not dry_run:
                is_burst = _is_disposable_burst_vm(vm)
                ok = deleter(cfg, vm) if is_burst else stopper(cfg, vm)
                if ok:
                    stopped.append(vm)
                    since_map.pop(vm, None)
                    polls_map.pop(vm, None)
                    _append_decision(cfg.decisions_path, {
                        "ts": snap.now_ts,
                        "event": "WATCHDOG_REAP_LIVE_ORPHAN",
                        "vm": vm,
                        "action": "delete" if is_burst else "stop",
                        "unclaimed_sec": round(elapsed_sec, 1),
                    })

    # Sweep unclaimed TERMINATED disposable burst VMs immediately so terminated burst VMs never leak disks
    terminated_seen: set = set()
    for vm in list(snap.terminated_cpu_vms) + list(snap.terminated_gpu_vms):
        if (
            not _is_disposable_burst_vm(vm)
            or vm in snap.active_claims
            or vm in terminated_seen
            or vm in stopped
        ):
            continue
        terminated_seen.add(vm)
        if not dry_run:
            if deleter(cfg, vm):
                stopped.append(vm)
                _append_decision(cfg.decisions_path, {
                    "ts": snap.now_ts,
                    "event": "WATCHDOG_DELETE_TERMINATED_BURST",
                    "vm": vm,
                    "action": "delete",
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
        "Read UPGRADE_RESUME_BRIEF_20261209.md, ~/REMOTE_HANDOFF.md, docs/controller_harness.md, "
        "runs/taste_scorecard.md, runs/candidates.jsonl, and experiments/hypotheses.jsonl immediately. "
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


def run_6h_self_profile(
    snap: LabSnapshot,
    state: Dict[str, Any],
    cfg: HarnessConfig,
    *,
    taste_stats: Optional[Dict[str, Any]] = None,
    force: bool = False,
) -> Optional[Path]:
    """Zero-LLM 6-hour lab self-profile writing runs/self_profile_latest.md."""
    last_ts = float(state.get("last_self_profile_ts", 0.0) or 0.0)
    if (not force) and (snap.now_ts - last_ts) < cfg.self_profile_interval_sec:
        return None

    stats = compute_taste_stats(cfg.outcomes_path) if taste_stats is None else taste_stats
    ring_cpu, ring_gpu, ring_l4, ring_polls = _compute_duty_from_ring(state.get("telemetry_ring", []))
    cpu_d = snap.cpu_duty_pct if snap.cpu_duty_pct is not None else ring_cpu
    gpu_d = snap.gpu_duty_pct if snap.gpu_duty_pct is not None else ring_gpu
    l4_d = snap.l4_duty_pct if snap.l4_duty_pct is not None else ring_l4
    active_polls = snap.active_duty_polls if snap.active_duty_polls > 0 else ring_polls
    active_compute_hr = max(
        float(snap.active_compute_sec_since_promo or 0.0),
        float(state.get("active_compute_sec_since_promo", 0.0) or 0.0),
    ) / 3600.0
    effective_spend = compute_effective_spend(snap.total_spend_usd, state)
    remaining_budget = cfg.total_budget_usd - effective_spend

    taste_n = int(stats.get("n_outcomes", 0) or 0)
    reconciliation_gap = int(snap.total_virgin_gates) - taste_n
    open_actions = list_redteam_actions(cfg.actions_path, states=("OPEN", "IN_PROGRESS"))
    overdue_actions = [
        a for a in open_actions if float(a.get("due_ts", float("inf"))) <= snap.now_ts
    ]
    overdue_p0 = [a for a in overdue_actions if str(a.get("priority", "")).upper() == "P0"]

    def _fmt_pct(val: Optional[float]) -> str:
        return f"{val * 100.0:.1f}%" if val is not None else "n/a"

    ts_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(snap.now_ts))
    lines = [
        f"# Lab 6-Hour Self-Profile ({ts_utc})",
        "",
        "## Velocity & Budget",
        f"- Screens/hr: `{snap.screens_per_hr:.2f}` | Virgin evals/hr: `{snap.virgin_evals_per_hr:.2f}`",
        f"- Virgin gates: `{snap.total_virgin_gates}` total / `{snap.failed_virgin_gates}` failed | Zero-promo streak: `{snap.recent_zero_promo_streak}`",
        f"- Active compute since promo: `{active_compute_hr:.2f}h` | Chained anchor advances (24h): `{snap.chained_anchor_advances_24h}`",
        f"- Median val KL: `{snap.median_val_kl}` | Mean eval waste: `{_fmt_pct(snap.mean_eval_waste_frac)}`",
        f"- Spend: `${effective_spend:.2f}` / `${cfg.total_budget_usd:.2f}` (remaining `${remaining_budget:.2f}`, reserve `${cfg.budget_reserve_usd:.2f}`)",
        "",
        "## Fleet & GPU/CPU Duty (Rolling 24h)",
        f"- CPU duty: `{_fmt_pct(cpu_d)}` | GPU duty: `{_fmt_pct(gpu_d)}` | L4 duty: `{_fmt_pct(l4_d)}` (active polls=`{active_polls}`)",
        f"- Running: CPU=`{len(snap.running_cpu_vms)}`, GPU=`{len(snap.running_gpu_vms)}` | Unclaimed idle: CPU=`{len(snap.unclaimed_idle_vms)}`, GPU=`{len(snap.unclaimed_idle_gpu_vms)}`",
        "",
        "## Git Sync & Taste Reconciliation",
        f"- Git behind count (`HEAD..origin/main`): `{snap.git_behind_count}`",
        f"- Taste outcomes logged: `{taste_n}` vs ledger virgin gates: `{snap.total_virgin_gates}` | **Reconciliation gap: `{reconciliation_gap:+d}`**",
        f"- Taste Brier Skill Score: `{stats.get('brier_skill_score')}` | Paradigm families tracked: `{len(stats.get('paradigm_families', {}))}`",
        "",
        f"## Overdue Red-Team Actions ({len(overdue_actions)} overdue / {len(open_actions)} open; P0 overdue={len(overdue_p0)})",
    ]
    if overdue_actions:
        for a in overdue_actions[:10]:
            lines.append(
                f"- `{a.get('action_id')}` [{a.get('priority')}/{a.get('category')}/{a.get('state')}]: {a.get('finding')}"
            )
    else:
        lines.append("- None")

    out_path = cfg.self_profile_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(out_path.parent),
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_name = fh.name
            fh.write("\n".join(lines) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, str(out_path))
    except Exception:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise

    state["last_self_profile_ts"] = snap.now_ts
    return out_path


def _build_snapshot_summary(
    snap: LabSnapshot,
    taste_stats: Dict[str, Any],
    state: Dict[str, Any],
    effective_spend: float,
    stopped_orphans: Sequence[str],
) -> Dict[str, Any]:
    ring_cpu, ring_gpu, ring_l4, ring_polls = _compute_duty_from_ring(state.get("telemetry_ring", []))
    return {
        "screens_per_hr": snap.screens_per_hr,
        "virgin_evals_per_hr": snap.virgin_evals_per_hr,
        "total_virgin_gates": snap.total_virgin_gates,
        "failed_virgin_gates": snap.failed_virgin_gates,
        "zero_promo_streak": snap.recent_zero_promo_streak,
        "taste_outcomes": taste_stats["n_outcomes"],
        "taste_brier_skill": taste_stats["brier_skill_score"],
        "estimated_live_burn_usd": round(float(state.get("estimated_live_burn_usd", 0.0) or 0.0), 4),
        "unlogged_burn_usd": round(float(state.get("unlogged_burn_since_ledger_update", 0.0) or 0.0), 4),
        "effective_spend_usd": round(effective_spend, 4),
        "running_cpu_vms": len(snap.running_cpu_vms),
        "unclaimed_idle_vms": len(snap.unclaimed_idle_vms),
        "active_claims": len(snap.active_claims),
        "running_gpu_vms": len(snap.running_gpu_vms),
        "terminated_gpu_vms": len(snap.terminated_gpu_vms),
        "unclaimed_idle_gpu_vms": len(snap.unclaimed_idle_gpu_vms),
        "cpu_duty_pct": snap.cpu_duty_pct if snap.cpu_duty_pct is not None else ring_cpu,
        "gpu_duty_pct": snap.gpu_duty_pct if snap.gpu_duty_pct is not None else ring_gpu,
        "l4_duty_pct": snap.l4_duty_pct if snap.l4_duty_pct is not None else ring_l4,
        "active_duty_polls": snap.active_duty_polls if snap.active_duty_polls > 0 else ring_polls,
        "active_compute_sec_since_promo": round(
            max(
                float(snap.active_compute_sec_since_promo or 0.0),
                float(state.get("active_compute_sec_since_promo", 0.0) or 0.0),
            ),
            1,
        ),
        "chained_anchor_advances_24h": snap.chained_anchor_advances_24h,
        "median_val_kl": snap.median_val_kl,
        "mean_eval_waste_frac": snap.mean_eval_waste_frac,
        "open_overdue_p0_actions": len(snap.open_overdue_p0_actions),
        "git_behind_count": snap.git_behind_count,
        "queued_candidates": len(snap.queued_candidates),
        "running_gates": len(snap.running_gates),
        "active_subagents": snap.active_subagents,
        "active_tasks": snap.active_tasks,
        "idle_at_prompt": snap.controller_idle_at_prompt,
        "stopped_orphans": list(stopped_orphans),
    }


def prune_stale_online_rl_shards(
    runs_dir: Path,
    *,
    min_free_gb: float = 60.0,
    max_age_sec: float = 900.0,
    fast_screens_max_age_sec: float = 172800.0,
    now_ts: Optional[float] = None,
    free_gb_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Auto-prune stale raw shards if disk free < min_free_gb:
    - .fct1/.fct1.zst/.npz older than max_age_sec (default 15m) under runs/online_rl/
    - .npz older than fast_screens_max_age_sec (default 48h) under runs/fast_screens/

    Never deletes .cvfc checkpoints, manifest.json, *.json, *.md, or files newer than their cutoff.
    """
    now = time.time() if now_ts is None else float(now_ts)
    try:
        free_gb = (
            float(free_gb_override)
            if free_gb_override is not None
            else shutil.disk_usage(str(runs_dir if runs_dir.exists() else runs_dir.parent)).free / (1024.0 ** 3)
        )
    except OSError:
        return {"free_gb": None, "pruned_files": 0, "freed_mb": 0.0}

    if free_gb >= float(min_free_gb):
        return {"free_gb": round(free_gb, 2), "pruned_files": 0, "freed_mb": 0.0}

    pruned = 0
    freed_bytes = 0
    candidates: List[Tuple[float, Path]] = []

    online_dir = runs_dir / "online_rl"
    if online_dir.is_dir():
        cutoff = now - max(60.0, float(max_age_sec))
        for p in online_dir.rglob("*"):
            if not p.is_file():
                continue
            name = p.name.lower()
            if not (name.endswith(".fct1") or name.endswith(".fct1.zst") or name.endswith(".npz")):
                continue
            try:
                st = p.stat()
                if st.st_mtime <= cutoff:
                    candidates.append((st.st_mtime, p))
            except OSError:
                continue

    fast_screens_dir = runs_dir / "fast_screens"
    if fast_screens_dir.is_dir():
        fast_cutoff = now - max(60.0, float(fast_screens_max_age_sec))
        for p in fast_screens_dir.rglob("*"):
            if not p.is_file():
                continue
            name = p.name.lower()
            if not name.endswith(".npz"):
                continue
            try:
                st = p.stat()
                if st.st_mtime <= fast_cutoff:
                    candidates.append((st.st_mtime, p))
            except OSError:
                continue

    candidates.sort(key=lambda item: item[0])
    for _, fp in candidates:
        try:
            sz = fp.stat().st_size
            fp.unlink()
            pruned += 1
            freed_bytes += sz
        except OSError:
            continue

    return {
        "free_gb": round(free_gb, 2),
        "pruned_files": pruned,
        "freed_mb": round(freed_bytes / (1024.0 ** 2), 2),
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
    delete_vm_fn: Optional[Callable[[HarnessConfig, str], bool]] = None,
    send_esc_fn: Optional[Callable[[str], bool]] = None,
    kill_session_fn: Optional[Callable[[str], bool]] = None,
    investigator_fn: Optional[Callable[[HarnessConfig, LabSnapshot], Dict[str, Any]]] = None,
    referee_fn: Optional[Callable[[HarnessConfig, LabSnapshot], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    if not dry_run and snapshot_fn is None:
        alive = (session_alive_fn or tmux_session_alive)(cfg.tmux_session)
        if not alive:
            # Never spam Claude/Codex on a dead session; ALWAYS clean orphan VMs even at budget floor,
            # accrue live/fixed burn before early return so spend during dead polls is never invisible,
            # and auto-revive only if budget > reserve floor and outside 15-min cooldown.
            now_ts = time.time()
            st = _load_state(cfg.state_path)
            last_revive = float(st.get("last_fired", {}).get("AUTO_REVIVE", 0.0) or 0.0)
            stopped_orphans = (cleanup_orphans_fn or stop_unclaimed_running_workers)(cfg)
            ledger_now = parse_ledger(cfg.ledger_path, now_ts=now_ts, queue_path=cfg.queue_path, outcomes_path=cfg.outcomes_path)
            dead_running_gpu = [
                v for v in stopped_orphans
                if any(tok in v.lower() for tok in ("learner", "gpu", "a100", "l4"))
            ]
            dead_running_cpu = [v for v in stopped_orphans if v not in dead_running_gpu]
            dead_snap = LabSnapshot(
                now_ts=now_ts,
                total_virgin_gates=ledger_now["total_virgin_gates"],
                failed_virgin_gates=ledger_now["failed_virgin_gates"],
                recent_zero_promo_streak=ledger_now["recent_zero_promo_streak"],
                minutes_since_last_promotion=ledger_now["minutes_since_last_promotion"],
                screens_per_hr=ledger_now["screens_per_hr"],
                virgin_evals_per_hr=ledger_now["virgin_evals_per_hr"],
                total_spend_usd=ledger_now["total_spend_usd"],
                running_cpu_vms=dead_running_cpu,
                terminated_cpu_vms=[],
                unclaimed_idle_vms=[],
                active_claims={},
                running_gpu_vms=dead_running_gpu,
                queued_candidates=[],
                running_gates=[],
                active_subagents=0,
                active_tasks=0,
                controller_idle_at_prompt=False,
                has_queued_messages=False,
            )
            accumulate_live_burn(dead_snap, st, cfg)
            st["last_poll_ts"] = now_ts
            effective_spend = compute_effective_spend(ledger_now["total_spend_usd"], st)
            remaining_budget = cfg.total_budget_usd - effective_spend
            budget_blocked = remaining_budget <= cfg.budget_reserve_usd
            _persist_budget_state(
                cfg,
                now_ts=now_ts,
                ledger_spend_usd=ledger_now["total_spend_usd"],
                state=st,
                effective_spend_usd=effective_spend,
                remaining_budget_usd=remaining_budget,
                budget_halted=budget_blocked,
            )
            revived = False
            started_ts = (
                cfg.daemon_started_ts
                if cfg.daemon_started_ts is not None
                else st.get("watchdog_started_ts")
            )
            in_startup_grace = (
                started_ts is not None
                and (now_ts - float(started_ts)) < float(cfg.auto_revive_startup_grace_sec)
            )
            if in_startup_grace:
                _append_decision(cfg.decisions_path, {
                    "ts": now_ts,
                    "event": "WATCHDOG_AUTO_REVIVE_SUPPRESSED_STARTUP_GRACE",
                    "stopped_orphans": stopped_orphans,
                    "elapsed_since_startup_sec": round(now_ts - float(started_ts), 1),
                    "grace_sec": float(cfg.auto_revive_startup_grace_sec),
                })
            elif (not budget_blocked) and (now_ts - last_revive) >= cfg.auto_revive_cooldown_min * 60.0:
                revived = (revive_fn or revive_tmux_civ_session)(cfg)
                if revived:
                    st.setdefault("last_fired", {})["AUTO_REVIVE"] = now_ts
                    st["frozen_esc_sent"] = False
                    st["last_progress_ts"] = now_ts
                    st.pop("last_progress_sig", None)
                    st.pop("idle_since_ts", None)
                    _append_decision(cfg.decisions_path, {
                        "ts": now_ts,
                        "event": "WATCHDOG_AUTO_REVIVE",
                        "stopped_orphans": stopped_orphans,
                        "revived": revived,
                        "effective_spend_usd": round(effective_spend, 4),
                    })
            elif budget_blocked:
                write_budget_halt_lock(
                    cfg.budget_halt_lock_path,
                    now_ts=now_ts,
                    effective_spend_usd=effective_spend,
                    remaining_budget_usd=remaining_budget,
                    reserve_floor_usd=cfg.budget_reserve_usd,
                    force_stopped_vms=stopped_orphans,
                )
                _append_decision(cfg.decisions_path, {
                    "ts": now_ts,
                    "event": "WATCHDOG_AUTO_REVIVE_BLOCKED_BUDGET",
                    "stopped_orphans": stopped_orphans,
                    "effective_spend_usd": round(effective_spend, 4),
                    "remaining_budget_usd": round(remaining_budget, 4),
                })
            _save_state_atomic(cfg.state_path, st)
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
    update_telemetry_ring(snap, state, cfg)
    effective_spend = compute_effective_spend(snap.total_spend_usd, state)
    remaining_budget = cfg.total_budget_usd - effective_spend
    budget_blocked = remaining_budget <= cfg.budget_reserve_usd

    if not dry_run:
        _persist_budget_state(
            cfg,
            now_ts=snap.now_ts,
            ledger_spend_usd=snap.total_spend_usd,
            state=state,
            effective_spend_usd=effective_spend,
            remaining_budget_usd=remaining_budget,
            budget_halted=budget_blocked,
        )
        disk_prune = prune_stale_online_rl_shards(cfg.repo_dir / "runs", now_ts=snap.now_ts)
        if disk_prune.get("pruned_files", 0) > 0:
            _append_decision(cfg.decisions_path, {
                "ts": snap.now_ts,
                "event": "WATCHDOG_DISK_PRUNE",
                **disk_prune,
            })

    budget_warnings = _emit_budget_pacing_warnings(
        snap.now_ts,
        effective_spend,
        remaining_budget,
        state,
        cfg,
        dry_run=dry_run,
    )
    wrote_decision = bool(budget_warnings)

    # Track gate defer timer so running_gates > 0 never permanently silences structural pivots or PLATEAU_BREAKER
    if snap.running_gates:
        state.setdefault("gate_defer_since_ts", snap.now_ts)
    else:
        state.pop("gate_defer_since_ts", None)

    # Hard $20 reserve floor: force-stop ALL running civ5-rl-* VMs (INCLUDING claimed!) and write BUDGET_HALT.lock
    force_stopped_vms: List[str] = []
    if budget_blocked:
        force_stopped_vms = force_stop_all_running_workers(
            snap, cfg, dry_run=dry_run, stop_vm_fn=stop_vm_fn, delete_vm_fn=delete_vm_fn
        )
        if not dry_run:
            write_budget_halt_lock(
                cfg.budget_halt_lock_path,
                now_ts=snap.now_ts,
                effective_spend_usd=effective_spend,
                remaining_budget_usd=remaining_budget,
                reserve_floor_usd=cfg.budget_reserve_usd,
                force_stopped_vms=force_stopped_vms,
            )
            _append_decision(cfg.decisions_path, {
                "ts": snap.now_ts,
                "event": "WATCHDOG_BUDGET_HALT",
                "effective_spend_usd": round(effective_spend, 4),
                "remaining_budget_usd": round(remaining_budget, 4),
                "force_stopped_vms": force_stopped_vms,
            })
            wrote_decision = True
        stopped_orphans = list(force_stopped_vms)
    else:
        # Always reap unclaimed running orphan VMs and terminated disposable burst VMs while civ is alive
        stopped_orphans = reap_live_orphan_vms(
            snap, state, cfg, dry_run=dry_run, stop_vm_fn=stop_vm_fn, delete_vm_fn=delete_vm_fn
        )
        if stopped_orphans:
            wrote_decision = True

    # Compute empirical taste stats ONCE per heartbeat and reuse cleanly across digest/scorecard/snapshot/profile
    taste_stats = compute_taste_stats(cfg.outcomes_path)

    # Alive-but-frozen civ session detector (30 min default, 60 min while running_gates > 0)
    # Suppress AUTO_REVIVE / frozen-kill within startup grace (5 min) or when tmux pane is actively working!
    pane_is_active = bool(parse_tmux_status(snap.pane_tail).get("is_working", False))
    if (not pane_is_active) and (not dry_run) and (snapshot_fn is None):
        pane_is_active = _tmux_pane_recently_active(cfg.tmux_session, snap.now_ts, grace_sec=300.0)
    started_ts_live = (
        cfg.daemon_started_ts
        if cfg.daemon_started_ts is not None
        else state.get("watchdog_started_ts")
    )
    in_startup_grace_live = (
        started_ts_live is not None
        and (snap.now_ts - float(started_ts_live)) < float(cfg.auto_revive_startup_grace_sec)
    )
    if pane_is_active or "last_progress_sig" not in state or state.get("last_progress_sig") != progress_sig:
        state["last_progress_sig"] = progress_sig
        state["last_progress_ts"] = snap.now_ts
        state["frozen_esc_sent"] = False
    elif not in_startup_grace_live:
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
                    "force_stopped_vms": force_stopped_vms,
                    "budget_blocked": budget_blocked,
                    "budget_warnings": budget_warnings,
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
                "force_stopped_vms": force_stopped_vms,
                "budget_blocked": budget_blocked,
                "budget_warnings": budget_warnings,
                "message": "",
                "snapshot": state["last_snapshot"],
            }

    if snap.controller_idle_at_prompt:
        state.setdefault("idle_since_ts", snap.now_ts)
    else:
        state.pop("idle_since_ts", None)

    triggers = evaluate_triggers(snap, state, cfg)
    opened_actions: List[Dict[str, Any]] = []
    investigator_result: Optional[Dict[str, Any]] = None
    referee_result: Optional[Dict[str, Any]] = None

    # Execute standing Civ V Investigator & Independent Referee when triggered
    if not dry_run:
        if any(t["kind"] == "CIV_INVESTIGATOR_DUE" for t in triggers):
            try:
                if investigator_fn is not None:
                    investigator_result = investigator_fn(cfg, snap)
                else:
                    investigator_result = run_civ_investigator(cfg.repo_dir, now_ts=snap.now_ts)
                state["last_investigator_ts"] = snap.now_ts
                state["last_investigator_failed_gates"] = snap.failed_virgin_gates
                state.setdefault("last_fired", {})["CIV_INVESTIGATOR_DUE"] = snap.now_ts
                # Cleanly completed standing Investigator audit needs NO "Replenish..." tmux spam!
                if investigator_result is not None:
                    for t in triggers:
                        if t["kind"] == "CIV_INVESTIGATOR_DUE":
                            t["handled_silently"] = True
            except Exception as exc:
                print(f"[harness-watchdog] WARN: civ_investigator failed: {exc}", file=sys.stderr, flush=True)

        if any(t["kind"] == "REFEREE_AUDIT_DUE" for t in triggers):
            try:
                if referee_fn is not None:
                    referee_result = referee_fn(cfg, snap)
                else:
                    referee_result = run_referee_audit(
                        cfg.repo_dir,
                        ledger_path=cfg.ledger_path,
                        outcomes_path=cfg.outcomes_path,
                        actions_path=cfg.actions_path,
                        open_p0_actions=True,
                        now_ts=snap.now_ts,
                    )
                state["last_referee_ts"] = snap.now_ts
                state["last_referee_virgin_gates"] = snap.total_virgin_gates
                state["last_referee_cpp_hash"] = snap.cpp_policy_diff_hash
                state.setdefault("last_fired", {})["REFEREE_AUDIT_DUE"] = snap.now_ts
                state["referee_audited_running_gates"] = [
                    str(g.get("candidate_id", "")) for g in snap.running_gates if g.get("candidate_id")
                ]
            except Exception as exc:
                print(f"[harness-watchdog] WARN: referee_audit failed: {exc}", file=sys.stderr, flush=True)

        # If Referee detected ANY P0 violation (training/tensor/tactical invariant or Category-C parity),
        # ensure P0 actions are appended to runs/redteam_actions.jsonl AND inject REFEREE_P0_BLOCKER immediately!
        # If Referee passed with 0 P0 findings, mark REFEREE_AUDIT_DUE handled_silently (NO "Replenish..." spam!).
        if isinstance(referee_result, dict):
            ref_p0 = list(referee_result.get("p0_findings") or referee_result.get("hard_violations") or [])
            for t in triggers:
                if t["kind"] == "REFEREE_AUDIT_DUE":
                    t["handled_silently"] = True
            if ref_p0:
                ref_already_opened = list(referee_result.get("opened_actions") or [])
                if ref_already_opened:
                    opened_actions.extend(ref_already_opened)
                else:
                    for f in ref_p0:
                        cat = str(f.get("category", "SYSTEMS"))
                        if cat not in ("SYSTEMS", "PARADIGM", "GAMEPLAY"):
                            cat = "SYSTEMS"
                        act = open_redteam_action(
                            cfg.actions_path,
                            source="referee_audit",
                            priority="P0",
                            category=cat,
                            finding=f"[{f.get('code', 'REFEREE_P0')}] {f.get('message', '')}",
                            source_ref=str(referee_result.get("report_md", "runs/referee_audit_latest.md")),
                            waves_at_open=snap.total_virgin_gates,
                            now_ts=snap.now_ts,
                        )
                        opened_actions.append(act)
                codes = [str(f.get("code", "P0")) for f in ref_p0]
                triggers.insert(0, {
                    "kind": "REFEREE_P0_BLOCKER",
                    "priority": 1,
                    "defer_tmux": False,
                    "action_priority": "P0",
                    "action_category": "SYSTEMS",
                    "reason": (
                        f"Referee detected {len(ref_p0)} P0 violation(s) {codes}: "
                        f"{ref_p0[0].get('message', '')} — fix BEFORE launching next GPU wave!"
                    ),
                })

    # Structural-pivot triggers ALWAYS write an OPEN action immediately, even when tmux inject is deferred by running_gates > 0
    if not dry_run:
        any_pivot_opened = False
        for t in triggers:
            if t["kind"] in STRUCTURAL_PIVOT_TRIGGER_KINDS:
                act = open_redteam_action(
                    cfg.actions_path,
                    source="harness_trigger",
                    priority=str(t.get("action_priority", "P1")),
                    category=str(t.get("action_category", "SYSTEMS")),
                    finding=f"[{t['kind']}] {t['reason']}",
                    source_ref=t["kind"],
                    waves_at_open=snap.total_virgin_gates,
                    now_ts=snap.now_ts,
                )
                opened_actions.append(act)
                any_pivot_opened = True
        if any_pivot_opened:
            state.setdefault("last_fired", {})["STRUCTURAL_PIVOT_ATTEMPT"] = snap.now_ts

    injectable_triggers = [
        t for t in triggers
        if not bool(t.get("defer_tmux", False)) and not bool(t.get("handled_silently", False))
    ]
    deferred_tmux = bool([t for t in triggers if bool(t.get("defer_tmux", False))]) and not bool(injectable_triggers)

    injected = False
    inject_error: Optional[str] = None
    msg = ""
    peer_files: Dict[str, str] = {}

    if injectable_triggers and not snap.has_queued_messages:
        needs_council = any(t["kind"] in COUNCIL_TRIGGER_KINDS for t in injectable_triggers)
        has_structural_pivot = any(t["kind"] in STRUCTURAL_PIVOT_TRIGGER_KINDS for t in injectable_triggers)
        if needs_council and not dry_run:
            # Persist COUNCIL_ATTEMPT (and STRUCTURAL_PIVOT_ATTEMPT) BEFORE calling peers so failures never spam!
            state.setdefault("last_fired", {})["COUNCIL_ATTEMPT"] = snap.now_ts
            if has_structural_pivot:
                state["last_fired"]["STRUCTURAL_PIVOT_ATTEMPT"] = snap.now_ts
            _save_state_atomic(cfg.state_path, state)
            try:
                if peer_critique_fn is None:
                    peer_files = run_external_peer_critique(snap, injectable_triggers, cfg, taste_stats=taste_stats)
                else:
                    peer_files = peer_critique_fn(snap, injectable_triggers, cfg)
            except Exception as exc:
                print(f"[harness-watchdog] WARN: peer critique failed: {exc}", file=sys.stderr, flush=True)
                peer_files = {}
        msg = format_intervention_message(injectable_triggers, snap, cfg, peer_files=peer_files, taste_stats=taste_stats)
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
                    "triggers": [t["kind"] for t in injectable_triggers],
                    "peer_critiques": peer_files,
                    "error": inject_error,
                })
                wrote_decision = True
            if injected:
                last_fired = state.setdefault("last_fired", {})
                for t in injectable_triggers:
                    last_fired[t["kind"]] = snap.now_ts
                if has_structural_pivot:
                    last_fired["STRUCTURAL_PIVOT_ATTEMPT"] = snap.now_ts
                if needs_council:
                    state["last_audited_failed_gates"] = snap.failed_virgin_gates
                    last_fired["COUNCIL_BACKSTOP"] = snap.now_ts
                _append_decision(cfg.decisions_path, {
                    "ts": snap.now_ts,
                    "event": "WATCHDOG_TRIGGER",
                    "triggers": [t["kind"] for t in injectable_triggers],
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

    self_profile_written: Optional[str] = None
    dashboard_written: Optional[str] = None
    if not dry_run:
        write_taste_scorecard_md(cfg.outcomes_path, cfg.hypotheses_path, cfg.scorecard_md_path, stats=taste_stats)
        # Auto-render runs/lab_velocity_dashboard.md whenever lab_velocity_ledger.jsonl changes
        ledger_mtime = _safe_mtime(cfg.ledger_path)
        prev_dash_mtime = float(state.get("last_dashboard_ledger_mtime", -1.0) or -1.0)
        if cfg.ledger_path.exists() and (
            ledger_mtime != prev_dash_mtime
            or (cfg.dashboard_md_path is not None and not cfg.dashboard_md_path.exists())
        ):
            try:
                ring_cpu, ring_gpu, ring_l4, _ = _compute_duty_from_ring(state.get("telemetry_ring", []))
                dash_out = write_dashboard_atomic(
                    cfg.ledger_path,
                    cfg.dashboard_md_path,
                    extra_metrics={
                        "val_ev": snap.heldout_val_ev,
                        "cap_risk_auroc": snap.heldout_cap_risk_auroc,
                        "screen_virgin_gap_pp": snap.screen_virgin_gap_pp,
                        "cpu_duty_pct": snap.cpu_duty_pct if snap.cpu_duty_pct is not None else ring_cpu,
                        "gpu_duty_pct": snap.gpu_duty_pct if snap.gpu_duty_pct is not None else ring_gpu,
                        "l4_duty_pct": snap.l4_duty_pct if snap.l4_duty_pct is not None else ring_l4,
                        "mean_eval_waste_frac": snap.mean_eval_waste_frac,
                    },
                )
                dashboard_written = str(dash_out)
                state["last_dashboard_ledger_mtime"] = ledger_mtime
            except Exception as exc:
                print(f"[harness-watchdog] WARN: dashboard render failed: {exc}", file=sys.stderr, flush=True)
        # Seed standing-role cursors on live heartbeats (or when a real ledger exists) so periodic schedules arm cleanly
        if snapshot_fn is None or cfg.ledger_path.exists():
            state.setdefault("last_investigator_ts", snap.now_ts)
            state.setdefault("last_investigator_failed_gates", snap.failed_virgin_gates)
            state.setdefault("last_referee_ts", snap.now_ts)
            state.setdefault("last_referee_virgin_gates", snap.total_virgin_gates)
        sp_path = run_6h_self_profile(snap, state, cfg, taste_stats=taste_stats, force=False)
        if sp_path is not None:
            self_profile_written = str(sp_path)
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
        "deferred_tmux": deferred_tmux,
        "opened_actions": opened_actions,
        "investigator_result": investigator_result,
        "referee_result": referee_result,
        "dashboard_path": dashboard_written,
        "skipped_queued": bool(injectable_triggers and snap.has_queued_messages),
        "stopped_orphans": stopped_orphans,
        "force_stopped_vms": force_stopped_vms,
        "budget_blocked": budget_blocked,
        "budget_warnings": budget_warnings,
        "self_profile_path": self_profile_written,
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
        daemon_started_ts=(None if args.once else time.time()),
    )

    if args.seed_backstop_now and not args.dry_run:
        st = _load_state(cfg.state_path)
        ledger_now = parse_ledger(cfg.ledger_path, queue_path=cfg.queue_path, outcomes_path=cfg.outcomes_path)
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
