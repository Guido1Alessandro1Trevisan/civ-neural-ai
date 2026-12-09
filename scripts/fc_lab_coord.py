#!/usr/bin/env python3
"""Minimal, atomic file-based coordination for Civ5-Controller multi-agent tracks.

Implements the two unanimous Claude+Codex coordination upgrades:
  1. Atomic VM/GPU lease files (`runs/claims/<resource>.json` serialized via
     `fcntl.flock` on `claims/.claims.lock` + atomic `temp + os.replace`, with
     expiry, lease renewal, and dead-PID auto-reclaim) so disjoint VM/GPU
     ownership is enforced in code instead of LLM memory.
  2. Durable Candidate Promotion Queue (`runs/candidates.jsonl`) with explicit
     state transitions (`queued_virgin -> running_virgin -> queued_rep2 ->
     running_rep2 -> promoted | rejected`), checkpoint/engine SHA256 pinning, and
     compaction-proof handoff between fast screens and Track 6 Virgin Gates.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Union

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fc_taste import (
    DEFAULT_HYPOTHESES_PATH,
    default_pred_p_pass_prior,
    infer_paradigm_family,
    normalize_paradigm_family,
    rank_queued_candidates,
    record_outcome,
)

RUNS_DIR = Path("/home/guido/civ/runs")
DEFAULT_ACTIONS_PATH = RUNS_DIR / "redteam_actions.jsonl"
BUDGET_HALT_LOCK_PATH = RUNS_DIR / "BUDGET_HALT.lock"

VALID_ACTION_STATES = {"OPEN", "IN_PROGRESS", "VERIFIED", "FALSIFIED"}
ACTION_DEDUPE_STATES = {"OPEN", "IN_PROGRESS", "VERIFIED"}
ACTION_DEDUPE_WINDOW_SEC = 6 * 3600.0
DEFAULT_ACTION_TTL_BY_PRIORITY = {
    "P0": 5400.0,
    "P1": 10800.0,
    "P2": 21600.0,
}

VALID_STATES = {
    "screened_pass",
    "queued_virgin",
    "running_virgin",
    "queued_rep2",
    "running_rep2",
    "promoted",
    "rejected",
}

ACTIVE_GATE_STATES = {"running_virgin", "running_rep2"}
QUEUED_GATE_STATES = {"screened_pass", "queued_virgin", "queued_rep2"}
DEFAULT_GATE_TTL_SEC = 3600.0
STALE_REQUEUE_STATE = {
    "running_virgin": "queued_virgin",
    "running_rep2": "queued_rep2",
}


def _unlink_quiet(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def _pid_alive(pid: Optional[int]) -> bool:
    if pid is None or pid <= 0:
        return True  # No PID supplied -> rely strictly on TTL expiry
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _safe_resource_name(resource: str) -> str:
    clean = "".join(ch for ch in resource if ch.isalnum() or ch in ("-", "_", "."))
    if not clean or clean in (".", ".."):
        raise ValueError(f"Invalid resource name: {resource!r}")
    return clean


@contextmanager
def _claims_lock(claims_dir: Path) -> Iterator[None]:
    """Serialize all claim directory reads/writes under an exclusive flock."""
    claims_dir.mkdir(parents=True, exist_ok=True)
    lock_path = claims_dir / ".claims.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    """Atomically write a JSON file in the same directory using temp file + os.replace."""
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
            json.dump(payload, fh, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, str(path))
    except Exception:
        if tmp_name:
            _unlink_quiet(Path(tmp_name))
        raise


def list_active_claims(claims_dir: Path, now_ts: Optional[float] = None, purge_expired: bool = True) -> Dict[str, Dict[str, Any]]:
    """Return all currently live resource leases, optionally purging expired or dead-PID leases."""
    now_ts = time.time() if now_ts is None else now_ts
    active: Dict[str, Dict[str, Any]] = {}
    if not claims_dir.exists():
        return active
    with _claims_lock(claims_dir):
        for path in sorted(claims_dir.glob("*.json")):
            if path.name.startswith("."):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                if purge_expired:
                    _unlink_quiet(path)
                continue
            expires_ts = float(data.get("expires_ts", 0.0) or 0.0)
            pid = data.get("pid")
            expired = expires_ts <= now_ts or not _pid_alive(pid if isinstance(pid, int) else None)
            if expired:
                if purge_expired:
                    _unlink_quiet(path)
                continue
            active[str(data.get("resource", path.stem))] = data
    return active


def claim_resource(
    claims_dir: Path,
    resource: str,
    owner: str,
    ttl_sec: float = 1800.0,
    pid: Optional[int] = None,
    note: str = "",
    now_ts: Optional[float] = None,
    ignore_budget_halt: bool = False,
    budget_halt_path: Optional[Path] = None,
) -> Optional[bool]:
    """Atomically claim a VM or GPU under flock + temp/os.replace.

    Returns None immediately (refusing claim) when `BUDGET_HALT.lock` exists
    unless `ignore_budget_halt=True`. Otherwise returns True if acquired, False if contended.
    """
    if not ignore_budget_halt:
        if budget_halt_path is not None:
            if budget_halt_path.exists():
                return None
        else:
            if BUDGET_HALT_LOCK_PATH.exists() or (claims_dir.parent / "BUDGET_HALT.lock").exists():
                return None

    now_ts = time.time() if now_ts is None else now_ts
    safe = _safe_resource_name(resource)
    claim_path = claims_dir / f"{safe}.json"
    payload = {
        "resource": safe,
        "owner": owner,
        "pid": pid,
        "note": note,
        "claimed_ts": now_ts,
        "expires_ts": now_ts + max(60.0, float(ttl_sec)),
    }

    with _claims_lock(claims_dir):
        if claim_path.exists():
            try:
                existing = json.loads(claim_path.read_text(encoding="utf-8"))
                exp = float(existing.get("expires_ts", 0.0) or 0.0)
                ep = existing.get("pid")
                if exp > now_ts and _pid_alive(ep if isinstance(ep, int) else None):
                    return False
            except Exception:
                pass
        _write_json_atomic(claim_path, payload)
        return True


def renew_claim(
    claims_dir: Path,
    resource: str,
    owner: str,
    ttl_sec: float = 1800.0,
    now_ts: Optional[float] = None,
) -> bool:
    """Extend TTL on an active lease owned by `owner`. Returns True if renewed."""
    now_ts = time.time() if now_ts is None else float(now_ts)
    if not claims_dir.exists():
        return False
    safe = _safe_resource_name(resource)
    claim_path = claims_dir / f"{safe}.json"
    with _claims_lock(claims_dir):
        if not claim_path.exists():
            return False
        try:
            data = json.loads(claim_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        if data.get("owner") != owner:
            return False
        exp = float(data.get("expires_ts", 0.0) or 0.0)
        ep = data.get("pid")
        if exp <= now_ts or not _pid_alive(ep if isinstance(ep, int) else None):
            return False
        data["expires_ts"] = now_ts + max(60.0, float(ttl_sec))
        data["renewed_ts"] = now_ts
        _write_json_atomic(claim_path, data)
        return True


def release_claim(claims_dir: Path, resource: str, owner: Optional[str] = None) -> bool:
    """Release a claim (if owner is given, only release if owner matches)."""
    if not claims_dir.exists():
        return False
    safe = _safe_resource_name(resource)
    claim_path = claims_dir / f"{safe}.json"
    with _claims_lock(claims_dir):
        if not claim_path.exists():
            return False
        if owner is not None:
            try:
                data = json.loads(claim_path.read_text(encoding="utf-8"))
                if data.get("owner") != owner:
                    return False
            except Exception:
                pass
        _unlink_quiet(claim_path)
        return True


def _sha256_file_short(path_str: str) -> str:
    p = Path(path_str)
    if not path_str or not p.is_file():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def load_hypotheses(hypotheses_path: Path) -> List[Dict[str, Any]]:
    """Load append-only experiments/hypotheses.jsonl (taste priors + dead ends)."""
    if not hypotheses_path.exists():
        return []
    out: List[Dict[str, Any]] = []
    for raw in hypotheses_path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            out.append(json.loads(raw))
        except json.JSONDecodeError:
            continue
    return out


def format_taste_memory_brief(hypotheses_path: Path, max_rows: int = 12) -> str:
    """Compact summary of core taste priors + recent lessons + dead ends for council injection.

    Always preserves core ``prior_*`` TASTE_PRIOR items alongside the most recent
    non-core ``TASTE_PRIOR`` lessons (e.g. ``lesson_*``) and ``DEAD_END`` items.
    """
    rows = load_hypotheses(hypotheses_path)
    if not rows:
        return ""
    core_priors = [
        r for r in rows
        if r.get("kind") == "TASTE_PRIOR" and str(r.get("id", "")).startswith("prior_")
    ]
    lessons = [
        r for r in rows
        if r.get("kind") == "TASTE_PRIOR" and not str(r.get("id", "")).startswith("prior_")
    ]
    dead = [r for r in rows if r.get("verdict") == "DEAD_END"]

    rem = max(0, int(max_rows) - len(core_priors))
    if rem > 0:
        dead_quota = min(len(dead), rem - min(len(lessons), rem // 2))
        lesson_quota = min(len(lessons), rem - dead_quota)
    else:
        dead_quota = 0
        lesson_quota = 0

    picked_lessons = lessons[-lesson_quota:] if lesson_quota > 0 else []
    picked_dead = dead[-dead_quota:] if dead_quota > 0 else []
    picked = core_priors + picked_lessons + picked_dead
    parts = [f"[{r.get('id')}:{r.get('mechanism_tag')}] {str(r.get('summary',''))[:110]}" for r in picked]
    return " | ".join(parts)


@contextmanager
def _actions_lock(actions_path: Path) -> Iterator[None]:
    """Serialize all redteam_actions.jsonl reads/writes under an exclusive flock."""
    actions_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = actions_path.parent / f".{actions_path.name}.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def _normalize_finding_hash(finding: str) -> str:
    norm = " ".join(str(finding or "").lower().split())
    return hashlib.sha256(norm.encode("utf-8", errors="replace")).hexdigest()[:16]


def _read_actions_collapsed_unlocked(actions_path: Path) -> Dict[str, Dict[str, Any]]:
    latest: Dict[str, Dict[str, Any]] = {}
    if not actions_path.exists():
        return latest
    for raw in actions_path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, dict):
            continue
        aid = str(rec.get("action_id", "")).strip()
        if aid:
            latest[aid] = rec
    return latest


def _append_jsonl_unlocked(path: Path, rec: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
        fh.flush()


def open_redteam_action(
    actions_path: Path,
    *,
    source: str,
    priority: str,
    category: str,
    finding: str,
    source_ref: str = "",
    waves_at_open: int = 0,
    ttl_sec: Optional[float] = None,
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    """Flock-safe open of a red-team action with 6h normalized-finding deduplication."""
    now_ts = time.time() if now_ts is None else float(now_ts)
    prio = str(priority or "P1").strip().upper()
    cat = str(category or "SYSTEMS").strip().upper()
    finding_clean = str(finding or "").strip()
    if not finding_clean:
        raise ValueError("finding must be non-empty")
    fhash = _normalize_finding_hash(finding_clean)
    eff_ttl = (
        float(ttl_sec)
        if ttl_sec is not None
        else DEFAULT_ACTION_TTL_BY_PRIORITY.get(prio, 10800.0)
    )

    with _actions_lock(actions_path):
        latest = _read_actions_collapsed_unlocked(actions_path)
        for existing in latest.values():
            st = str(existing.get("state", "")).upper()
            if st not in ACTION_DEDUPE_STATES:
                continue
            existing_hash = str(existing.get("finding_hash") or _normalize_finding_hash(str(existing.get("finding", ""))))
            if existing_hash != fhash:
                continue
            ref_ts = float(existing.get("opened_ts", existing.get("updated_ts", 0.0)) or 0.0)
            if (now_ts - ref_ts) <= ACTION_DEDUPE_WINDOW_SEC:
                return existing

        base_id = f"rt_{int(now_ts)}_{fhash[:8]}"
        action_id = base_id
        suffix = 1
        while action_id in latest:
            action_id = f"{base_id}_{suffix}"
            suffix += 1

        rec: Dict[str, Any] = {
            "action_id": action_id,
            "state": "OPEN",
            "source": str(source),
            "priority": prio,
            "category": cat,
            "finding": finding_clean,
            "finding_hash": fhash,
            "source_ref": str(source_ref),
            "waves_at_open": int(waves_at_open),
            "opened_ts": now_ts,
            "updated_ts": now_ts,
            "due_ts": now_ts + max(0.0, eff_ttl),
            "owner": "",
            "plan": "",
            "note": "",
        }
        _append_jsonl_unlocked(actions_path, rec)
        return rec


def list_redteam_actions(
    actions_path: Path,
    *,
    states: Optional[Union[str, Iterable[str]]] = None,
) -> List[Dict[str, Any]]:
    """Collapse latest row per action_id, optionally filtering by state(s)."""
    if not actions_path.exists():
        return []
    state_filter: Optional[set[str]] = None
    if states is not None:
        if isinstance(states, str):
            state_filter = {s.strip().upper() for s in states.split(",") if s.strip()}
        else:
            state_filter = {str(s).strip().upper() for s in states if str(s).strip()}
    with _actions_lock(actions_path):
        latest = _read_actions_collapsed_unlocked(actions_path)
    out = list(latest.values())
    if state_filter is not None:
        out = [r for r in out if str(r.get("state", "")).upper() in state_filter]
    return out


def get_overdue_p0_actions(actions_path: Path, now_ts: Optional[float] = None) -> List[Dict[str, Any]]:
    """Return all OPEN or IN_PROGRESS P0 actions whose due_ts <= now_ts."""
    now_ts = time.time() if now_ts is None else float(now_ts)
    if not actions_path.exists():
        return []
    active = list_redteam_actions(actions_path, states=("OPEN", "IN_PROGRESS"))
    return [
        a for a in active
        if str(a.get("priority", "")).upper() == "P0"
        and float(a.get("due_ts", float("inf"))) <= now_ts
    ]


def claim_redteam_action(
    actions_path: Path,
    action_id: str,
    owner: str,
    plan: str = "",
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    """Transition an action to IN_PROGRESS under flock."""
    now_ts = time.time() if now_ts is None else float(now_ts)
    with _actions_lock(actions_path):
        latest = _read_actions_collapsed_unlocked(actions_path)
        prev = latest.get(action_id)
        if prev is None:
            raise KeyError(f"Red-team action {action_id!r} not found in {actions_path}")
        rec = dict(prev)
        rec["state"] = "IN_PROGRESS"
        rec["owner"] = str(owner)
        rec["plan"] = str(plan)
        rec["claimed_ts"] = now_ts
        rec["updated_ts"] = now_ts
        _append_jsonl_unlocked(actions_path, rec)
        return rec


def _verify_git_commit(commit: str, repo_dir: Optional[Path] = None) -> bool:
    c = str(commit or "").strip()
    if not c:
        return False
    candidates: List[Optional[str]] = []
    if repo_dir is not None:
        candidates.append(str(repo_dir))
    candidates.append(str(Path(__file__).resolve().parents[1]))
    candidates.append(None)
    seen: set = set()
    for cwd in candidates:
        if cwd in seen:
            continue
        seen.add(cwd)
        try:
            res = subprocess.run(
                ["git", "cat-file", "-e", c],
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if res.returncode == 0:
                return True
        except (subprocess.TimeoutExpired, OSError):
            continue
    return False


def _verify_artifact_nonempty(artifact: str, repo_dir: Optional[Path] = None) -> bool:
    a = str(artifact or "").strip()
    if not a:
        return False
    p = Path(a)
    if not p.is_absolute() and repo_dir is not None:
        cand = repo_dir / p
        if cand.exists():
            p = cand
    try:
        return p.is_file() and p.stat().st_size > 0
    except OSError:
        return False


def _verify_ledger_wave(ledger_wave: str, ledger_path: Path) -> bool:
    lw = str(ledger_wave or "").strip()
    if not lw or not ledger_path.exists():
        return False
    for raw in ledger_path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and str(obj.get("wave_id", "")).strip() == lw:
            return True
    return False


def verify_redteam_action(
    actions_path: Path,
    action_id: str,
    *,
    commit: str = "",
    artifact: str = "",
    ledger_wave: str = "",
    ledger_path: Optional[Path] = None,
    delta: Any = None,
    note: str = "",
    repo_dir: Optional[Path] = None,
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    """Verify action via real git commit, non-empty artifact file, or existing ledger_wave."""
    now_ts = time.time() if now_ts is None else float(now_ts)
    eff_ledger = ledger_path if ledger_path is not None else (actions_path.parent / "lab_velocity_ledger.jsonl")
    eff_repo = repo_dir if repo_dir is not None else actions_path.parent

    verified_via: List[str] = []
    if commit and _verify_git_commit(commit, repo_dir=eff_repo):
        verified_via.append(f"commit:{commit}")
    if artifact and _verify_artifact_nonempty(artifact, repo_dir=eff_repo):
        verified_via.append(f"artifact:{artifact}")
    if ledger_wave and _verify_ledger_wave(ledger_wave, eff_ledger):
        verified_via.append(f"ledger_wave:{ledger_wave}")

    if not verified_via:
        raise ValueError(
            f"Cannot verify action {action_id!r}: provide a valid git commit (`git cat-file -e`), "
            "an existing non-empty artifact file, or an existing ledger_wave in the ledger."
        )

    with _actions_lock(actions_path):
        latest = _read_actions_collapsed_unlocked(actions_path)
        prev = latest.get(action_id)
        if prev is None:
            raise KeyError(f"Red-team action {action_id!r} not found in {actions_path}")
        rec = dict(prev)
        rec["state"] = "VERIFIED"
        rec["commit"] = str(commit)
        rec["artifact"] = str(artifact)
        rec["ledger_wave"] = str(ledger_wave)
        rec["verified_via"] = verified_via
        rec["delta"] = delta
        rec["note"] = str(note)
        rec["verified_ts"] = now_ts
        rec["updated_ts"] = now_ts
        _append_jsonl_unlocked(actions_path, rec)
        return rec


def falsify_redteam_action(
    actions_path: Path,
    action_id: str,
    *,
    mechanism_tag: str,
    summary: str,
    evidence: str,
    retry_requires: str = "New evidence",
    hypotheses_path: Optional[Path] = None,
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    """Append FALSIFIED row to experiments/hypotheses.jsonl and mark action FALSIFIED."""
    now_ts = time.time() if now_ts is None else float(now_ts)
    eff_hyp = hypotheses_path if hypotheses_path is not None else DEFAULT_HYPOTHESES_PATH

    with _actions_lock(actions_path):
        latest = _read_actions_collapsed_unlocked(actions_path)
        prev = latest.get(action_id)
        if prev is None:
            raise KeyError(f"Red-team action {action_id!r} not found in {actions_path}")

        hyp_row: Dict[str, Any] = {
            "id": f"falsified_{action_id}_{int(now_ts)}",
            "kind": "FALSIFIED",
            "mechanism_tag": str(mechanism_tag),
            "verdict": "FALSIFIED",
            "action_id": action_id,
            "summary": str(summary),
            "evidence": str(evidence),
            "retry_requires": str(retry_requires),
            "ts": now_ts,
        }
        _append_jsonl_unlocked(eff_hyp, hyp_row)

        rec = dict(prev)
        rec["state"] = "FALSIFIED"
        rec["mechanism_tag"] = str(mechanism_tag)
        rec["summary"] = str(summary)
        rec["evidence"] = str(evidence)
        rec["retry_requires"] = str(retry_requires)
        rec["falsified_ts"] = now_ts
        rec["updated_ts"] = now_ts
        _append_jsonl_unlocked(actions_path, rec)
        return rec


def enqueue_candidate(
    queue_path: Path,
    *,
    candidate_id: str,
    checkpoint_path: str,
    engine_sha256: str,
    baseline_id: str,
    seed_panel: str = "",
    state: str = "queued_virgin",
    owner: str = "",
    screen_metrics: Optional[Dict[str, Any]] = None,
    checkpoint_sha256: str = "",
    hypothesis_id: str = "",
    mechanism_tag: str = "",
    paradigm_family: str = "",
    val_mean_sub_kl: Optional[float] = None,
    anchor_mode: str = "",
    actions_path: Optional[Path] = None,
    override_reason: str = "",
    pred_p_pass: Optional[float] = None,
    pred_delta_elo: Optional[float] = None,
    predicted_effect: str = "",
    hypotheses_path: Optional[Path] = None,
    note: str = "",
    pid: Optional[int] = None,
    ttl_sec: float = DEFAULT_GATE_TTL_SEC,
    expires_ts: Optional[float] = None,
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    """Append a durable promotion-queue record (compaction-proof handoff).

    If `hypotheses_path` is provided and `mechanism_tag` or `paradigm_family` matches a recorded
    `DEAD_END`, `override_reason` is required (prevents silently repeating falsified ideas).
    If `paradigm_family == "offline_1step_frozen_ref"` and `actions_path` has any overdue P0 action,
    raises `ValueError` unless `override_reason` is provided (recording a `BYPASS_ATTEMPT` note).
    """
    if state not in VALID_STATES:
        raise ValueError(f"Invalid candidate state {state!r}; expected one of {sorted(VALID_STATES)}")
    now_ts = time.time() if now_ts is None else float(now_ts)

    raw_paradigm_family = str(paradigm_family or "").strip()
    eff_paradigm_family = normalize_paradigm_family(
        raw_paradigm_family,
        mechanism_tag=mechanism_tag,
        anchor_mode=anchor_mode,
        candidate_id=candidate_id,
    )
    eff_pred_p_pass = (
        pred_p_pass
        if pred_p_pass is not None
        else default_pred_p_pass_prior(queue_path.parent / "taste_outcomes.jsonl")
    )

    eff_val_kl = val_mean_sub_kl
    if eff_val_kl is None and isinstance(screen_metrics, dict):
        raw_kl = screen_metrics.get("val_mean_sub_kl", screen_metrics.get("mean_sub_kl"))
        if raw_kl is not None:
            try:
                eff_val_kl = float(raw_kl)
            except (TypeError, ValueError):
                eff_val_kl = None

    if hypotheses_path is not None and (mechanism_tag or eff_paradigm_family):
        hyps = load_hypotheses(hypotheses_path)
        if mechanism_tag:
            dead_matches = [
                r for r in hyps
                if r.get("verdict") == "DEAD_END" and r.get("mechanism_tag") == mechanism_tag
            ]
            if dead_matches and not override_reason.strip():
                ids = [str(r.get("id")) for r in dead_matches]
                raise ValueError(
                    f"mechanism_tag={mechanism_tag!r} matches DEAD_END {ids} in {hypotheses_path}; "
                    "provide explicit --override-reason citing what structurally changed."
                )
        if eff_paradigm_family:
            dead_pfam = [
                r for r in hyps
                if r.get("verdict") == "DEAD_END"
                and str(r.get("paradigm_family", "")).strip()
                and normalize_paradigm_family(str(r.get("paradigm_family", "")).strip()) == eff_paradigm_family
            ]
            if dead_pfam and not override_reason.strip():
                ids = [str(r.get("id")) for r in dead_pfam]
                raise ValueError(
                    f"paradigm_family={eff_paradigm_family!r} matches DEAD_END {ids} in {hypotheses_path}; "
                    "provide explicit --override-reason citing what structurally changed."
                )

    eff_note = str(note or "")
    bypass_attempt = False
    anchor_lo = str(anchor_mode or "").strip().lower()
    is_frozen_ref_enqueue = (
        raw_paradigm_family.lower() == "offline_1step_frozen_ref"
        or "frozen_ref" in anchor_lo
        or (
            eff_paradigm_family == "offline_smdp_vgs"
            and "moving" not in anchor_lo
            and "online" not in anchor_lo
        )
    )
    if is_frozen_ref_enqueue and actions_path is not None:
        overdue_p0 = get_overdue_p0_actions(actions_path, now_ts=now_ts)
        if overdue_p0:
            ids = [str(a.get("action_id")) for a in overdue_p0]
            if not override_reason.strip():
                raise ValueError(
                    f"Blocked enqueue of frozen-ref paradigm_family={eff_paradigm_family!r}: overdue P0 redteam_actions {ids}. "
                    "Verify/falsify overdue P0 actions first or provide explicit --override-reason."
                )
            bypass_attempt = True
            bypass_tag = f"BYPASS_ATTEMPT overdue_p0={ids} reason={override_reason.strip()}"
            eff_note = f"{eff_note} | {bypass_tag}".strip(" |")

    rec: Dict[str, Any] = {
        "candidate_id": candidate_id,
        "checkpoint_path": checkpoint_path,
        "checkpoint_sha256": checkpoint_sha256 or _sha256_file_short(checkpoint_path),
        "engine_sha256": engine_sha256,
        "baseline_id": baseline_id,
        "seed_panel": seed_panel,
        "state": state,
        "owner": owner,
        "hypothesis_id": hypothesis_id,
        "mechanism_tag": mechanism_tag,
        "paradigm_family": eff_paradigm_family,
        "val_mean_sub_kl": eff_val_kl,
        "anchor_mode": anchor_mode,
        "override_reason": override_reason,
        "pred_p_pass": eff_pred_p_pass,
        "pred_delta_elo": pred_delta_elo,
        "predicted_effect": predicted_effect,
        "screen_metrics": screen_metrics or {},
        "note": eff_note,
        "updated_ts": now_ts,
    }
    if bypass_attempt:
        rec["bypass_attempt"] = True
    if state in ACTIVE_GATE_STATES:
        rec["pid"] = pid
        rec["expires_ts"] = (
            float(expires_ts)
            if expires_ts is not None
            else (now_ts + max(0.0, float(ttl_sec)))
        )
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    with queue_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec


def transition_candidate(
    queue_path: Path,
    candidate_id: str,
    new_state: str,
    *,
    owner: str = "",
    seed_panel: str = "",
    note: str = "",
    gate_metrics: Optional[Dict[str, Any]] = None,
    outcomes_path: Optional[Path] = None,
    hypotheses_path: Optional[Path] = None,
    pid: Optional[int] = None,
    ttl_sec: float = DEFAULT_GATE_TTL_SEC,
    expires_ts: Optional[float] = None,
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    """Transition an existing candidate to a new durable state, preserving pinned hashes & auto-logging taste outcomes."""
    if new_state not in VALID_STATES:
        raise ValueError(f"Invalid candidate state {new_state!r}")
    latest = get_latest_candidates(queue_path)
    prev = latest.get(candidate_id)
    if prev is None:
        raise KeyError(f"Candidate {candidate_id!r} not found in {queue_path}")
    prev_state = str(prev.get("state", ""))
    merged_metrics = dict(prev.get("screen_metrics", {}))
    if gate_metrics:
        merged_metrics.update(gate_metrics)
    gm = gate_metrics or {}
    eff_kl = prev.get("val_mean_sub_kl")
    if gm.get("val_mean_sub_kl") is not None:
        eff_kl = gm.get("val_mean_sub_kl")
    elif eff_kl is None and gm.get("mean_sub_kl") is not None:
        eff_kl = gm.get("mean_sub_kl")
    eff_anchor = str(gm.get("anchor_mode", "") or prev.get("anchor_mode", ""))
    eff_pfam = str(gm.get("paradigm_family", "") or prev.get("paradigm_family", ""))
    rec = enqueue_candidate(
        queue_path,
        candidate_id=candidate_id,
        checkpoint_path=str(prev.get("checkpoint_path", "")),
        checkpoint_sha256=str(prev.get("checkpoint_sha256", "")),
        engine_sha256=str(prev.get("engine_sha256", "")),
        baseline_id=str(prev.get("baseline_id", "")),
        seed_panel=seed_panel or str(prev.get("seed_panel", "")),
        state=new_state,
        owner=owner or str(prev.get("owner", "")),
        hypothesis_id=str(prev.get("hypothesis_id", "")),
        mechanism_tag=str(prev.get("mechanism_tag", "")),
        paradigm_family=eff_pfam,
        val_mean_sub_kl=eff_kl,
        anchor_mode=eff_anchor,
        override_reason=str(prev.get("override_reason", "")),
        pred_p_pass=prev.get("pred_p_pass"),
        pred_delta_elo=prev.get("pred_delta_elo"),
        predicted_effect=str(prev.get("predicted_effect", "")),
        screen_metrics=merged_metrics,
        note=note,
        pid=pid,
        ttl_sec=ttl_sec,
        expires_ts=expires_ts,
        now_ts=now_ts,
    )
    eff_outcomes = outcomes_path if outcomes_path is not None else (queue_path.parent / "taste_outcomes.jsonl")
    record_outcome(
        eff_outcomes,
        hypotheses_path,
        candidate_rec=rec,
        prev_state=prev_state,
        new_state=new_state,
        gate_metrics=gate_metrics,
        now_ts=now_ts,
    )
    return rec


def get_latest_candidates(queue_path: Path) -> Dict[str, Dict[str, Any]]:
    """Collapse append-only runs/candidates.jsonl into latest record per candidate_id."""
    latest: Dict[str, Dict[str, Any]] = {}
    if not queue_path.exists():
        return latest
    for raw in queue_path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError:
            continue
        cid = str(rec.get("candidate_id", "")).strip()
        if cid:
            latest[cid] = rec
    return latest


def summarize_candidate_queue(
    queue_path: Path,
    now_ts: Optional[float] = None,
    auto_requeue_stale: bool = True,
) -> Dict[str, Any]:
    """Summarize candidate queue, reaping expired or dead-PID running gates so crashes never deadlock."""
    now_ts = time.time() if now_ts is None else float(now_ts)
    latest = get_latest_candidates(queue_path)
    queued: List[Dict[str, Any]] = []
    running: List[Dict[str, Any]] = []
    promoted: List[str] = []
    rejected: List[str] = []
    requeued: List[str] = []
    for cid, rec in latest.items():
        st = rec.get("state", "")
        if st in QUEUED_GATE_STATES:
            queued.append(rec)
        elif st in ACTIVE_GATE_STATES:
            raw_exp = rec.get("expires_ts")
            if raw_exp is not None:
                exp = float(raw_exp)
            else:
                raw_upd = rec.get("updated_ts")
                exp = (float(raw_upd) + DEFAULT_GATE_TTL_SEC) if raw_upd is not None else 0.0
            expired = exp <= now_ts
            raw_pid = rec.get("pid")
            pid_val = raw_pid if (isinstance(raw_pid, int) and not isinstance(raw_pid, bool)) else None
            pid_dead = not _pid_alive(pid_val)
            if expired or pid_dead:
                target_state = STALE_REQUEUE_STATE[st]
                reasons: List[str] = []
                if expired:
                    reasons.append("ttl_expired")
                if pid_dead:
                    reasons.append(f"pid_dead({pid_val})")
                reason_str = "+".join(reasons)
                if auto_requeue_stale:
                    requeued_rec = transition_candidate(
                        queue_path,
                        cid,
                        target_state,
                        owner=str(rec.get("owner", "")),
                        seed_panel=str(rec.get("seed_panel", "")),
                        note=f"auto-requeued stale {st} ({reason_str})",
                        now_ts=now_ts,
                    )
                else:
                    requeued_rec = dict(rec)
                    requeued_rec["state"] = target_state
                    requeued_rec["stale_requeue_reason"] = reason_str
                queued.append(requeued_rec)
                requeued.append(cid)
            else:
                running.append(rec)
        elif st == "promoted":
            promoted.append(cid)
        elif st == "rejected":
            rejected.append(cid)
    queued = rank_queued_candidates(queued, queue_path.parent / "taste_outcomes.jsonl")
    return {
        "total": len(latest),
        "queued": queued,
        "running": running,
        "promoted": promoted,
        "rejected": rejected,
        "requeued": requeued,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Atomic VM/GPU claims, candidate promotion queue & red-team action log")
    ap.add_argument("--claims-dir", type=Path, default=RUNS_DIR / "claims")
    ap.add_argument("--queue-path", type=Path, default=RUNS_DIR / "candidates.jsonl")
    ap.add_argument("--actions-path", type=Path, default=DEFAULT_ACTIONS_PATH)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_c = sub.add_parser("claim", help="Atomically claim a VM or GPU")
    p_c.add_argument("resource")
    p_c.add_argument("--owner", required=True)
    p_c.add_argument("--ttl", type=float, default=1800.0)
    p_c.add_argument("--pid", type=int, default=None)
    p_c.add_argument("--note", default="")
    p_c.add_argument("--ignore-budget-halt", action="store_true")

    p_r = sub.add_parser("release", help="Release a VM or GPU claim")
    p_r.add_argument("resource")
    p_r.add_argument("--owner", default=None)

    p_rn = sub.add_parser("renew", help="Renew an active VM or GPU claim")
    p_rn.add_argument("resource")
    p_rn.add_argument("--owner", required=True)
    p_rn.add_argument("--ttl", type=float, default=1800.0)

    sub.add_parser("list", help="List active VM/GPU claims")

    p_e = sub.add_parser("enqueue", help="Enqueue a fast-screen winner for virgin gate")
    p_e.add_argument("--id", required=True)
    p_e.add_argument("--checkpoint", required=True)
    p_e.add_argument("--engine-sha", required=True)
    p_e.add_argument("--baseline", default="cf_trade_plus_sci_safe_c6")
    p_e.add_argument("--panel", default="")
    p_e.add_argument("--state", default="queued_virgin", choices=sorted(VALID_STATES))
    p_e.add_argument("--owner", default="orchestrator")
    p_e.add_argument("--hypothesis-id", default="")
    p_e.add_argument("--mechanism-tag", default="")
    p_e.add_argument("--paradigm-family", default="")
    p_e.add_argument("--val-mean-sub-kl", type=float, default=None)
    p_e.add_argument("--anchor-mode", default="")
    p_e.add_argument("--override-reason", default="")
    p_e.add_argument("--pred-p-pass", type=float, default=None)
    p_e.add_argument("--pred-delta-elo", type=float, default=None)
    p_e.add_argument("--predicted-effect", default="")
    p_e.add_argument("--hypotheses-path", type=Path, default=DEFAULT_HYPOTHESES_PATH)
    p_e.add_argument("--metrics-json", default="{}")
    p_e.add_argument("--note", default="")
    p_e.add_argument("--pid", type=int, default=None)
    p_e.add_argument("--ttl", type=float, default=DEFAULT_GATE_TTL_SEC)

    p_t = sub.add_parser("transition", help="Transition candidate state")
    p_t.add_argument("--id", required=True)
    p_t.add_argument("--state", required=True, choices=sorted(VALID_STATES))
    p_t.add_argument("--owner", default="")
    p_t.add_argument("--panel", default="")
    p_t.add_argument("--note", default="")
    p_t.add_argument("--gate-metrics-json", default="{}")
    p_t.add_argument("--outcomes-path", type=Path, default=None)
    p_t.add_argument("--hypotheses-path", type=Path, default=DEFAULT_HYPOTHESES_PATH)
    p_t.add_argument("--pid", type=int, default=None)
    p_t.add_argument("--ttl", type=float, default=DEFAULT_GATE_TTL_SEC)

    p_q = sub.add_parser("queue", help="Print promotion queue summary JSON")
    p_q.add_argument("--no-requeue-stale", action="store_true", help="Inspect without appending stale-requeue transitions")

    p_ao = sub.add_parser("action-open", help="Open a closed-loop red-team action")
    p_ao.add_argument("--source", required=True)
    p_ao.add_argument("--priority", default="P1")
    p_ao.add_argument("--category", default="SYSTEMS")
    p_ao.add_argument("--finding", required=True)
    p_ao.add_argument("--source-ref", default="")
    p_ao.add_argument("--waves-at-open", type=int, default=0)
    p_ao.add_argument("--ttl", type=float, default=None)

    p_al = sub.add_parser("action-list", help="List collapsed red-team actions")
    p_al.add_argument("--states", default=None, help="Comma-separated states filter (OPEN,IN_PROGRESS,VERIFIED,FALSIFIED)")

    p_ac = sub.add_parser("action-claim", help="Claim a red-team action (IN_PROGRESS)")
    p_ac.add_argument("action_id")
    p_ac.add_argument("--owner", required=True)
    p_ac.add_argument("--plan", default="")

    p_av = sub.add_parser("action-verify", help="Verify a red-team action with commit/artifact/ledger_wave")
    p_av.add_argument("action_id")
    p_av.add_argument("--commit", default="")
    p_av.add_argument("--artifact", default="")
    p_av.add_argument("--ledger-wave", default="")
    p_av.add_argument("--ledger-path", type=Path, default=None)
    p_av.add_argument("--delta", default=None)
    p_av.add_argument("--note", default="")

    p_af = sub.add_parser("action-falsify", help="Falsify a red-team action and log to hypotheses.jsonl")
    p_af.add_argument("action_id")
    p_af.add_argument("--mechanism-tag", required=True)
    p_af.add_argument("--summary", required=True)
    p_af.add_argument("--evidence", required=True)
    p_af.add_argument("--retry-requires", default="New evidence")
    p_af.add_argument("--hypotheses-path", type=Path, default=DEFAULT_HYPOTHESES_PATH)

    args = ap.parse_args(argv)
    if args.cmd == "claim":
        ok = claim_resource(
            args.claims_dir,
            args.resource,
            args.owner,
            ttl_sec=args.ttl,
            pid=args.pid,
            note=args.note,
            ignore_budget_halt=args.ignore_budget_halt,
        )
        print(json.dumps({"claimed": bool(ok), "budget_halted": ok is None, "resource": args.resource, "owner": args.owner}))
        return 0 if ok else 1
    if args.cmd == "release":
        ok = release_claim(args.claims_dir, args.resource, owner=args.owner)
        print(json.dumps({"released": ok, "resource": args.resource}))
        return 0
    if args.cmd == "renew":
        ok = renew_claim(args.claims_dir, args.resource, args.owner, ttl_sec=args.ttl)
        print(json.dumps({"renewed": ok, "resource": args.resource, "owner": args.owner}))
        return 0 if ok else 1
    if args.cmd == "list":
        print(json.dumps(list_active_claims(args.claims_dir), indent=2))
        return 0
    if args.cmd == "enqueue":
        rec = enqueue_candidate(
            args.queue_path,
            candidate_id=args.id,
            checkpoint_path=args.checkpoint,
            engine_sha256=args.engine_sha,
            baseline_id=args.baseline,
            seed_panel=args.panel,
            state=args.state,
            owner=args.owner,
            hypothesis_id=args.hypothesis_id,
            mechanism_tag=args.mechanism_tag,
            paradigm_family=args.paradigm_family,
            val_mean_sub_kl=args.val_mean_sub_kl,
            anchor_mode=args.anchor_mode,
            actions_path=args.actions_path if args.actions_path.exists() else None,
            override_reason=args.override_reason,
            pred_p_pass=args.pred_p_pass,
            pred_delta_elo=args.pred_delta_elo,
            predicted_effect=args.predicted_effect,
            hypotheses_path=args.hypotheses_path if args.hypotheses_path.exists() else None,
            screen_metrics=json.loads(args.metrics_json),
            note=args.note,
            pid=args.pid,
            ttl_sec=args.ttl,
        )
        print(json.dumps(rec, indent=2))
        return 0
    if args.cmd == "transition":
        rec = transition_candidate(
            args.queue_path,
            args.id,
            args.state,
            owner=args.owner,
            seed_panel=args.panel,
            note=args.note,
            gate_metrics=json.loads(args.gate_metrics_json),
            outcomes_path=args.outcomes_path,
            hypotheses_path=args.hypotheses_path if args.hypotheses_path.exists() else None,
            pid=args.pid,
            ttl_sec=args.ttl,
        )
        print(json.dumps(rec, indent=2))
        return 0
    if args.cmd == "queue":
        print(json.dumps(summarize_candidate_queue(args.queue_path, auto_requeue_stale=not args.no_requeue_stale), indent=2))
        return 0
    if args.cmd == "action-open":
        rec = open_redteam_action(
            args.actions_path,
            source=args.source,
            priority=args.priority,
            category=args.category,
            finding=args.finding,
            source_ref=args.source_ref,
            waves_at_open=args.waves_at_open,
            ttl_sec=args.ttl,
        )
        print(json.dumps(rec, indent=2))
        return 0
    if args.cmd == "action-list":
        print(json.dumps(list_redteam_actions(args.actions_path, states=args.states), indent=2))
        return 0
    if args.cmd == "action-claim":
        rec = claim_redteam_action(args.actions_path, args.action_id, args.owner, plan=args.plan)
        print(json.dumps(rec, indent=2))
        return 0
    if args.cmd == "action-verify":
        rec = verify_redteam_action(
            args.actions_path,
            args.action_id,
            commit=args.commit,
            artifact=args.artifact,
            ledger_wave=args.ledger_wave,
            ledger_path=args.ledger_path,
            delta=args.delta,
            note=args.note,
        )
        print(json.dumps(rec, indent=2))
        return 0
    if args.cmd == "action-falsify":
        rec = falsify_redteam_action(
            args.actions_path,
            args.action_id,
            mechanism_tag=args.mechanism_tag,
            summary=args.summary,
            evidence=args.evidence,
            retry_requires=args.retry_requires,
            hypotheses_path=args.hypotheses_path,
        )
        print(json.dumps(rec, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
