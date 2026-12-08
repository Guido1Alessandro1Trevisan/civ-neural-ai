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
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fc_taste import (
    DEFAULT_HYPOTHESES_PATH,
    rank_queued_candidates,
    record_outcome,
)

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
) -> bool:
    """Atomically claim a VM or GPU under flock + temp/os.replace. Returns True if acquired."""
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
    """Compact summary of taste priors + dead ends for automatic council injection."""
    rows = load_hypotheses(hypotheses_path)
    if not rows:
        return ""
    priors = [r for r in rows if r.get("kind") == "TASTE_PRIOR"][-4:]
    dead = [r for r in rows if r.get("verdict") == "DEAD_END"][-8:]
    picked = (priors + dead)[-max_rows:]
    parts = [f"[{r.get('id')}:{r.get('mechanism_tag')}] {str(r.get('summary',''))[:110]}" for r in picked]
    return " | ".join(parts)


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

    If `hypotheses_path` is provided and `mechanism_tag` matches a recorded `DEAD_END`,
    `override_reason` is required (prevents silently repeating falsified ideas).
    When `state` is in `ACTIVE_GATE_STATES` (`running_virgin` / `running_rep2`),
    stores `pid` and `expires_ts` (`now_ts + ttl_sec`, default 3600s) so crashed
    gates can be automatically reaped and requeued.
    """
    if state not in VALID_STATES:
        raise ValueError(f"Invalid candidate state {state!r}; expected one of {sorted(VALID_STATES)}")
    if hypotheses_path is not None and mechanism_tag:
        dead_matches = [
            r for r in load_hypotheses(hypotheses_path)
            if r.get("verdict") == "DEAD_END" and r.get("mechanism_tag") == mechanism_tag
        ]
        if dead_matches and not override_reason.strip():
            ids = [str(r.get("id")) for r in dead_matches]
            raise ValueError(
                f"mechanism_tag={mechanism_tag!r} matches DEAD_END {ids} in {hypotheses_path}; "
                "provide explicit --override-reason citing what structurally changed."
            )
    now_ts = time.time() if now_ts is None else float(now_ts)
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
        "override_reason": override_reason,
        "pred_p_pass": pred_p_pass,
        "pred_delta_elo": pred_delta_elo,
        "predicted_effect": predicted_effect,
        "screen_metrics": screen_metrics or {},
        "note": note,
        "updated_ts": now_ts,
    }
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
    ap = argparse.ArgumentParser(description="Atomic VM/GPU claims & durable candidate promotion queue")
    ap.add_argument("--claims-dir", type=Path, default=Path("/home/guido/civ/runs/claims"))
    ap.add_argument("--queue-path", type=Path, default=Path("/home/guido/civ/runs/candidates.jsonl"))
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_c = sub.add_parser("claim", help="Atomically claim a VM or GPU")
    p_c.add_argument("resource")
    p_c.add_argument("--owner", required=True)
    p_c.add_argument("--ttl", type=float, default=1800.0)
    p_c.add_argument("--pid", type=int, default=None)
    p_c.add_argument("--note", default="")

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

    args = ap.parse_args(argv)
    if args.cmd == "claim":
        ok = claim_resource(args.claims_dir, args.resource, args.owner, ttl_sec=args.ttl, pid=args.pid, note=args.note)
        print(json.dumps({"claimed": ok, "resource": args.resource, "owner": args.owner}))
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
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
