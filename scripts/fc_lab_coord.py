#!/usr/bin/env python3
"""Minimal, atomic file-based coordination for Civ5-Controller multi-agent tracks.

Implements the two unanimous Claude+Codex coordination upgrades:
  1. Atomic VM/GPU lease files (`runs/claims/<resource>.json` via O_CREAT|O_EXCL
     with expiry + dead-PID auto-reclaim) so disjoint VM/GPU ownership is enforced
     in code instead of LLM memory.
  2. Durable Candidate Promotion Queue (`runs/candidates.jsonl`) with explicit
     state transitions (`queued_virgin -> running_virgin -> queued_rep2 ->
     running_rep2 -> promoted | rejected`), checkpoint/engine SHA256 pinning, and
     compaction-proof handoff between fast screens and Track 6 Virgin Gates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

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


def list_active_claims(claims_dir: Path, now_ts: Optional[float] = None, purge_expired: bool = True) -> Dict[str, Dict[str, Any]]:
    """Return all currently live resource leases, optionally purging expired or dead-PID leases."""
    now_ts = time.time() if now_ts is None else now_ts
    active: Dict[str, Dict[str, Any]] = {}
    if not claims_dir.exists():
        return active
    for path in sorted(claims_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            if purge_expired:
                path.unlink(missing_ok=True)
            continue
        expires_ts = float(data.get("expires_ts", 0.0) or 0.0)
        pid = data.get("pid")
        expired = expires_ts <= now_ts or not _pid_alive(pid if isinstance(pid, int) else None)
        if expired:
            if purge_expired:
                path.unlink(missing_ok=True)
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
    """Atomically claim a VM or GPU using O_CREAT|O_EXCL. Returns True if acquired."""
    now_ts = time.time() if now_ts is None else now_ts
    claims_dir.mkdir(parents=True, exist_ok=True)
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

    for attempt in range(2):
        try:
            fd = os.open(str(claim_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            try:
                os.write(fd, json.dumps(payload, indent=2).encode("utf-8"))
            finally:
                os.close(fd)
            return True
        except FileExistsError:
            if attempt == 0:
                # Reclaim if expired or owned by a dead local PID
                try:
                    existing = json.loads(claim_path.read_text(encoding="utf-8"))
                    exp = float(existing.get("expires_ts", 0.0) or 0.0)
                    ep = existing.get("pid")
                    if exp <= now_ts or not _pid_alive(ep if isinstance(ep, int) else None):
                        claim_path.unlink(missing_ok=True)
                        continue
                except Exception:
                    claim_path.unlink(missing_ok=True)
                    continue
            return False
    return False


def release_claim(claims_dir: Path, resource: str, owner: Optional[str] = None) -> bool:
    """Release a claim (if owner is given, only release if owner matches)."""
    safe = _safe_resource_name(resource)
    claim_path = claims_dir / f"{safe}.json"
    if not claim_path.exists():
        return False
    if owner is not None:
        try:
            data = json.loads(claim_path.read_text(encoding="utf-8"))
            if data.get("owner") != owner:
                return False
        except Exception:
            pass
    claim_path.unlink(missing_ok=True)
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
    note: str = "",
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    """Append a durable promotion-queue record (compaction-proof handoff)."""
    if state not in VALID_STATES:
        raise ValueError(f"Invalid candidate state {state!r}; expected one of {sorted(VALID_STATES)}")
    now_ts = time.time() if now_ts is None else now_ts
    rec = {
        "candidate_id": candidate_id,
        "checkpoint_path": checkpoint_path,
        "checkpoint_sha256": checkpoint_sha256 or _sha256_file_short(checkpoint_path),
        "engine_sha256": engine_sha256,
        "baseline_id": baseline_id,
        "seed_panel": seed_panel,
        "state": state,
        "owner": owner,
        "screen_metrics": screen_metrics or {},
        "note": note,
        "updated_ts": now_ts,
    }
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
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    """Transition an existing candidate to a new durable state, preserving pinned hashes."""
    if new_state not in VALID_STATES:
        raise ValueError(f"Invalid candidate state {new_state!r}")
    latest = get_latest_candidates(queue_path)
    prev = latest.get(candidate_id)
    if prev is None:
        raise KeyError(f"Candidate {candidate_id!r} not found in {queue_path}")
    merged_metrics = dict(prev.get("screen_metrics", {}))
    if gate_metrics:
        merged_metrics.update(gate_metrics)
    return enqueue_candidate(
        queue_path,
        candidate_id=candidate_id,
        checkpoint_path=str(prev.get("checkpoint_path", "")),
        checkpoint_sha256=str(prev.get("checkpoint_sha256", "")),
        engine_sha256=str(prev.get("engine_sha256", "")),
        baseline_id=str(prev.get("baseline_id", "")),
        seed_panel=seed_panel or str(prev.get("seed_panel", "")),
        state=new_state,
        owner=owner or str(prev.get("owner", "")),
        screen_metrics=merged_metrics,
        note=note,
        now_ts=now_ts,
    )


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


def summarize_candidate_queue(queue_path: Path) -> Dict[str, Any]:
    latest = get_latest_candidates(queue_path)
    queued: List[Dict[str, Any]] = []
    running: List[Dict[str, Any]] = []
    promoted: List[str] = []
    rejected: List[str] = []
    for cid, rec in latest.items():
        st = rec.get("state", "")
        if st in QUEUED_GATE_STATES:
            queued.append(rec)
        elif st in ACTIVE_GATE_STATES:
            running.append(rec)
        elif st == "promoted":
            promoted.append(cid)
        elif st == "rejected":
            rejected.append(cid)
    queued.sort(key=lambda r: float(r.get("updated_ts", 0.0)))
    return {
        "total": len(latest),
        "queued": queued,
        "running": running,
        "promoted": promoted,
        "rejected": rejected,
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

    sub.add_parser("list", help="List active VM/GPU claims")

    p_e = sub.add_parser("enqueue", help="Enqueue a fast-screen winner for virgin gate")
    p_e.add_argument("--id", required=True)
    p_e.add_argument("--checkpoint", required=True)
    p_e.add_argument("--engine-sha", required=True)
    p_e.add_argument("--baseline", default="cf_trade_plus_sci_safe_c6")
    p_e.add_argument("--panel", default="")
    p_e.add_argument("--state", default="queued_virgin", choices=sorted(VALID_STATES))
    p_e.add_argument("--owner", default="orchestrator")
    p_e.add_argument("--metrics-json", default="{}")
    p_e.add_argument("--note", default="")

    p_t = sub.add_parser("transition", help="Transition candidate state")
    p_t.add_argument("--id", required=True)
    p_t.add_argument("--state", required=True, choices=sorted(VALID_STATES))
    p_t.add_argument("--owner", default="")
    p_t.add_argument("--panel", default="")
    p_t.add_argument("--note", default="")

    sub.add_parser("queue", help="Print promotion queue summary JSON")

    args = ap.parse_args(argv)
    if args.cmd == "claim":
        ok = claim_resource(args.claims_dir, args.resource, args.owner, ttl_sec=args.ttl, pid=args.pid, note=args.note)
        print(json.dumps({"claimed": ok, "resource": args.resource, "owner": args.owner}))
        return 0 if ok else 1
    if args.cmd == "release":
        ok = release_claim(args.claims_dir, args.resource, owner=args.owner)
        print(json.dumps({"released": ok, "resource": args.resource}))
        return 0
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
            screen_metrics=json.loads(args.metrics_json),
            note=args.note,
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
        )
        print(json.dumps(rec, indent=2))
        return 0
    if args.cmd == "queue":
        print(json.dumps(summarize_candidate_queue(args.queue_path), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
