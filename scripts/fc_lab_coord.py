#!/usr/bin/env python3
"""Atomic flock VM leases, durable candidate promotion queue, and canonical experiment board."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = Path("/home/guido/civ/runs")
BUDGET_HALT_LOCK_PATH = RUNS_DIR / "BUDGET_HALT.lock"
DEFAULT_EXPERIMENTS_PATH = RUNS_DIR / "experiments.jsonl"
DEFAULT_BOARD_PATH = RUNS_DIR / "BOARD.md"
DEFAULT_HYPOTHESES_PATH = REPO_ROOT / "experiments" / "hypotheses.jsonl"

VALID_STATES = {"screened_pass", "queued_virgin", "running_virgin", "queued_rep2", "running_rep2", "promoted", "rejected"}
ACTIVE_GATE_STATES = {"running_virgin", "running_rep2"}
QUEUED_GATE_STATES = {"screened_pass", "queued_virgin", "queued_rep2"}
DEFAULT_GATE_TTL_SEC = 3600.0
STALE_REQUEUE_STATE = {"running_virgin": "queued_virgin", "running_rep2": "queued_rep2"}
_QUEUE_PRIORITY = {"queued_rep2": 0, "queued_virgin": 1, "screened_pass": 2}


def _pid_alive(pid: Optional[int]) -> bool:
    if pid is None or pid <= 0:
        return True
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
def _flock_path(lock_path: Path) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

def write_text_atomic(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp", delete=False) as fh:
            tmp_name = fh.name
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, str(path))
    except Exception:
        if tmp_name:
            Path(tmp_name).unlink(missing_ok=True)
        raise
    return path

def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    write_text_atomic(path, json.dumps(payload, indent=2) + "\n")

def read_jsonl(path: Path, max_rows: Optional[int] = None) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    out: List[Dict[str, Any]] = []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for raw in (lines[:max_rows] if max_rows else lines):
        if raw.strip():
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    out.append(obj)
            except json.JSONDecodeError:
                continue
    return out

def _sha256_file_short(path_str: str) -> str:
    p = Path(path_str)
    if not path_str or not p.is_file():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]

def _claim_is_live(data: Mapping[str, Any], now_ts: float) -> bool:
    pid = data.get("pid")
    return float(data.get("expires_ts", 0.0) or 0.0) > now_ts and _pid_alive(pid if isinstance(pid, int) else None)


def _scan_claims(claims_dir: Path, now_ts: float, *, purge: bool) -> tuple[Dict[str, Dict[str, Any]], List[str]]:
    active, purged = {}, []
    if not claims_dir.exists():
        return active, purged
    with _flock_path(claims_dir / ".claims.lock"):
        for path in sorted(claims_dir.glob("*.json")):
            if path.name.startswith("."):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                live, name = isinstance(data, dict) and _claim_is_live(data, now_ts), str(data.get("resource", path.stem)) if isinstance(data, dict) else path.stem
            except Exception:
                data, live, name = {}, False, path.stem
            if live:
                active[name] = data
            elif purge:
                path.unlink(missing_ok=True)
                purged.append(name)
    return active, purged

def list_active_claims(claims_dir: Path, now_ts: Optional[float] = None, purge_expired: bool = True) -> Dict[str, Dict[str, Any]]:
    return _scan_claims(claims_dir, time.time() if now_ts is None else float(now_ts), purge=purge_expired)[0]

def purge_stale_claims(claims_dir: Path, now_ts: Optional[float] = None) -> List[str]:
    return _scan_claims(claims_dir, time.time() if now_ts is None else float(now_ts), purge=True)[1]

class BudgetHalted(RuntimeError):
    """VM admission is closed independently of resource leasing."""


def budget_halted(claims_dir: Path, budget_halt_path: Optional[Path] = None) -> bool:
    paths = (BUDGET_HALT_LOCK_PATH, REPO_ROOT / "runs" / "BUDGET_HALT.lock",
             claims_dir.parent / "BUDGET_HALT.lock", budget_halt_path)
    return any(path is not None and path.exists() for path in paths)


def require_vm_budget(claims_dir: Path) -> None:
    if budget_halted(claims_dir):
        raise BudgetHalted("BUDGET_HALT.lock present, refusing VM start")


def claim_resource(claims_dir: Path, resource: str, owner: str, ttl_sec: float = 1800.0, pid: Optional[int] = None, note: str = "", now_ts: Optional[float] = None, ignore_budget_halt: bool = False, budget_halt_path: Optional[Path] = None) -> Optional[bool]:
    # The administrative lease override never authorizes a VM start.
    if not ignore_budget_halt and budget_halted(claims_dir, budget_halt_path):
        return None
    now_ts, safe = (time.time() if now_ts is None else float(now_ts)), _safe_resource_name(resource)
    claim_path = claims_dir / f"{safe}.json"
    with _flock_path(claims_dir / ".claims.lock"):
        if claim_path.exists():
            try:
                if _claim_is_live(json.loads(claim_path.read_text(encoding="utf-8")), now_ts):
                    return False
            except Exception:
                pass
        write_json_atomic(claim_path, {"resource": safe, "owner": owner, "pid": pid, "note": note, "claimed_ts": now_ts, "expires_ts": now_ts + max(60.0, float(ttl_sec))})
        return True

def renew_claim(claims_dir: Path, resource: str, owner: str, ttl_sec: float = 1800.0, now_ts: Optional[float] = None) -> bool:
    now_ts, claim_path = (time.time() if now_ts is None else float(now_ts)), claims_dir / f"{_safe_resource_name(resource)}.json"
    if not claims_dir.exists():
        return False
    with _flock_path(claims_dir / ".claims.lock"):
        try:
            data = json.loads(claim_path.read_text(encoding="utf-8")) if claim_path.exists() else {}
        except Exception:
            return False
        if not data or data.get("owner") != owner or not _claim_is_live(data, now_ts):
            return False
        data["expires_ts"], data["renewed_ts"] = now_ts + max(60.0, float(ttl_sec)), now_ts
        write_json_atomic(claim_path, data)
        return True

def release_claim(claims_dir: Path, resource: str, owner: Optional[str] = None) -> bool:
    claim_path = claims_dir / f"{_safe_resource_name(resource)}.json"
    if not claims_dir.exists():
        return False
    with _flock_path(claims_dir / ".claims.lock"):
        if not claim_path.exists():
            return False
        if owner is not None:
            try:
                if json.loads(claim_path.read_text(encoding="utf-8")).get("owner") != owner:
                    return False
            except Exception:
                pass
        claim_path.unlink(missing_ok=True)
        return True


def _append_jsonl(path: Path, rec: Mapping[str, Any]) -> None:
    with _flock_path(path.parent / f".{path.name}.lock"):
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

def enqueue_candidate(
    queue_path: Path, *, candidate_id: str, checkpoint_path: str, engine_sha256: str, baseline_id: str,
    seed_panel: str = "", state: str = "queued_virgin", owner: str = "", screen_metrics: Optional[Dict[str, Any]] = None,
    checkpoint_sha256: str = "", hypothesis_id: str = "", mechanism_tag: str = "", paradigm_family: str = "",
    val_mean_sub_kl: Optional[float] = None, anchor_mode: str = "", override_reason: str = "",
    hypotheses_path: Optional[Path] = None, note: str = "", pid: Optional[int] = None,
    ttl_sec: float = DEFAULT_GATE_TTL_SEC, expires_ts: Optional[float] = None, now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    if state not in VALID_STATES:
        raise ValueError(f"Invalid candidate state {state!r}")
    now_ts = time.time() if now_ts is None else float(now_ts)
    if hypotheses_path is not None and mechanism_tag:
        dead = [str(r.get("id")) for r in read_jsonl(hypotheses_path) if r.get("verdict") == "DEAD_END" and r.get("mechanism_tag") == mechanism_tag]
        if dead and not override_reason.strip():
            raise ValueError(f"mechanism_tag={mechanism_tag!r} matches DEAD_END {dead}; supply --override-reason.")
    rec: Dict[str, Any] = {
        "candidate_id": candidate_id, "checkpoint_path": checkpoint_path, "checkpoint_sha256": checkpoint_sha256 or _sha256_file_short(checkpoint_path),
        "engine_sha256": engine_sha256, "baseline_id": baseline_id, "seed_panel": seed_panel, "state": state, "owner": owner,
        "hypothesis_id": hypothesis_id, "mechanism_tag": mechanism_tag, "paradigm_family": paradigm_family, "val_mean_sub_kl": val_mean_sub_kl,
        "anchor_mode": anchor_mode, "override_reason": override_reason, "screen_metrics": screen_metrics or {}, "note": str(note or ""), "updated_ts": now_ts,
    }
    if state in ACTIVE_GATE_STATES:
        rec.update({"pid": pid, "expires_ts": float(expires_ts) if expires_ts is not None else (now_ts + max(0.0, float(ttl_sec)))})
    _append_jsonl(queue_path, rec)
    return rec

def get_latest_candidates(queue_path: Path) -> Dict[str, Dict[str, Any]]:
    return {str(r["candidate_id"]).strip(): r for r in read_jsonl(queue_path) if str(r.get("candidate_id", "")).strip()}

def transition_candidate(
    queue_path: Path, candidate_id: str, new_state: str, *, owner: str = "", seed_panel: str = "", note: str = "",
    gate_metrics: Optional[Dict[str, Any]] = None, pid: Optional[int] = None, ttl_sec: float = DEFAULT_GATE_TTL_SEC,
    expires_ts: Optional[float] = None, now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    if new_state not in VALID_STATES:
        raise ValueError(f"Invalid candidate state {new_state!r}")
    prev = get_latest_candidates(queue_path).get(candidate_id)
    if prev is None:
        raise KeyError(f"Candidate {candidate_id!r} not found in {queue_path}")
    carry = {k: str(prev.get(k, "")) for k in ("checkpoint_path", "checkpoint_sha256", "engine_sha256", "baseline_id", "hypothesis_id", "mechanism_tag", "paradigm_family", "anchor_mode", "override_reason")}
    return enqueue_candidate(
        queue_path, candidate_id=candidate_id, state=new_state, owner=owner or str(prev.get("owner", "")),
        seed_panel=seed_panel or str(prev.get("seed_panel", "")), val_mean_sub_kl=prev.get("val_mean_sub_kl"),
        screen_metrics={**dict(prev.get("screen_metrics", {})), **(gate_metrics or {})}, note=note,
        pid=pid, ttl_sec=ttl_sec, expires_ts=expires_ts, now_ts=now_ts, **carry,
    )


def summarize_candidate_queue(queue_path: Path, now_ts: Optional[float] = None, auto_requeue_stale: bool = True) -> Dict[str, Any]:
    now_ts = time.time() if now_ts is None else float(now_ts)
    latest = get_latest_candidates(queue_path)
    queued, running, promoted, rejected, requeued = [], [], [], [], []
    for cid, rec in latest.items():
        st = rec.get("state", "")
        if st in QUEUED_GATE_STATES:
            queued.append(rec)
        elif st in ACTIVE_GATE_STATES:
            exp = float(rec["expires_ts"]) if rec.get("expires_ts") is not None else (float(rec.get("updated_ts", 0.0) or 0.0) + DEFAULT_GATE_TTL_SEC)
            pid_val = rec.get("pid") if (isinstance(rec.get("pid"), int) and not isinstance(rec.get("pid"), bool)) else None
            expired, pid_dead = exp <= now_ts, not _pid_alive(pid_val)
            if expired or pid_dead:
                target = STALE_REQUEUE_STATE[st]
                reason = "+".join((["ttl_expired"] if expired else []) + ([f"pid_dead({pid_val})"] if pid_dead else []))
                rec = transition_candidate(queue_path, cid, target, owner=str(rec.get("owner", "")), seed_panel=str(rec.get("seed_panel", "")), note=f"auto-requeued stale {st} ({reason})", now_ts=now_ts) if auto_requeue_stale else {**rec, "state": target, "stale_requeue_reason": reason}
                queued.append(rec)
                requeued.append(cid)
            else:
                running.append(rec)
        elif st == "promoted":
            promoted.append(cid)
        elif st == "rejected":
            rejected.append(cid)
    queued.sort(key=lambda r: (_QUEUE_PRIORITY.get(str(r.get("state", "")), 9), float(r.get("updated_ts", 0.0) or 0.0)))
    return {"total": len(latest), "queued": queued, "running": running, "promoted": promoted, "rejected": rejected, "requeued": requeued}

def load_experiments(experiments_path: Path) -> List[Dict[str, Any]]:
    return read_jsonl(experiments_path)

def record_experiment(experiments_path: Path, *, exp_id: str, hypothesis: str, status: str, champion_id: str = "", metrics: Optional[Dict[str, Any]] = None, delta_wins: Optional[float] = None, cost_usd: float = 0.0, commit: str = "", ceiling_breaches: Optional[Sequence[str]] = None, note: str = "", now_ts: Optional[float] = None, board_path: Optional[Path] = None) -> Dict[str, Any]:
    now_ts = time.time() if now_ts is None else float(now_ts)
    rec: Dict[str, Any] = {
        "ts": now_ts, "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_ts)),
        "exp_id": str(exp_id).strip(), "hypothesis": str(hypothesis).strip(), "status": str(status).strip().upper(),
        "champion_id": str(champion_id).strip(), "delta_wins": delta_wins, "cost_usd": round(max(0.0, float(cost_usd or 0.0)), 4),
        "commit": str(commit).strip(), "ceiling_breaches": list(ceiling_breaches or []), "metrics": dict(metrics or {}), "note": str(note or "").strip(),
    }
    _append_jsonl(experiments_path, rec)
    if board_path is not None:
        render_board(experiments_path, board_path)
    return rec

def render_board(experiments_path: Path, board_path: Path, *, max_recent: int = 15, queue_path: Optional[Path] = None, budget_state_path: Optional[Path] = None) -> Path:
    rows = load_experiments(experiments_path)
    promoted = [r for r in rows if str(r.get("status", "")).upper() == "PROMOTED"]
    failed = [r for r in rows if str(r.get("status", "")).upper() in {"FAILED", "REJECTED"}]
    consec_fails = 0
    for r in reversed(rows):
        st = str(r.get("status", "")).upper()
        if st == "PROMOTED":
            break
        consec_fails += int(st in {"FAILED", "REJECTED"})
    total_cost = sum(max(0.0, float(r.get("cost_usd", 0.0) or 0.0)) for r in rows)
    champion = (promoted[-1]["exp_id"] if promoted else (rows[-1].get("champion_id") or "Arm D")) if rows else "Arm D"
    breaches = sorted({b for r in rows[-5:] for b in (r.get("ceiling_breaches") or []) if b})
    budget_s = f"Logged `${total_cost:.2f}`"
    if budget_state_path and budget_state_path.is_file():
        try:
            bs = json.loads(budget_state_path.read_text(encoding="utf-8"))
            budget_s = f"`${bs.get('effective_spend_usd', total_cost):.2f}` / `${bs.get('total_budget_usd', 750.0):.2f}` (rem `${bs.get('remaining_budget_usd', 0.0):.2f}`, halted=`{bs.get('budget_halted', False)}`)"
        except Exception:
            pass
    lines = [
        "# CivRL Experiment Board",
        f"- **Champion:** `{champion}` | **Runs:** `{len(rows)}` (`{len(promoted)}` promoted, `{len(failed)}` failed, `{consec_fails}` consecutive fails) | **Budget:** {budget_s}",
        f"- **Ceilings (last 5):** `{breaches or ['none']}` | **Council Due:** `{'YES (--council)' if (consec_fails >= 3 or breaches) else 'no'}`",
    ]
    if queue_path and queue_path.is_file():
        qs = summarize_candidate_queue(queue_path, auto_requeue_stale=False)
        lines.append(f"- **Queue:** queued=`{len(qs['queued'])}` | running=`{len(qs['running'])}` | promoted=`{len(qs['promoted'])}`")
    lines += ["", "| UTC | Exp ID | Status | Delta Wins | Cost | Ceilings | Hypothesis |", "|---|---|---|---:|---:|---|---|"]
    for r in reversed(rows[-max_recent:]):
        dw = f"{float(r['delta_wins']):+g}" if r.get("delta_wins") is not None else "-"
        cb = ",".join(r.get("ceiling_breaches") or []) or "-"
        hyp = (str(r.get("hypothesis", "")) + (f" ({r['note']})" if r.get("note") else ""))[:88]
        lines.append(f"| {str(r.get('timestamp_utc', ''))[:16]} | `{r.get('exp_id')}` | `{r.get('status')}` | {dw} | ${float(r.get('cost_usd', 0.0) or 0.0):.2f} | `{cb}` | {hyp} |")
    if not rows:
        lines.append("| - | _(none)_ | - | - | $0.00 | - | Log via `fc_lab_coord.py record-exp` |")
    return write_text_atomic(board_path, "\n".join(lines) + "\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Atomic VM claims, promotion queue, and experiment board")
    for fl, df in (("--claims-dir", RUNS_DIR / "claims"), ("--queue-path", RUNS_DIR / "candidates.jsonl"), ("--experiments-path", DEFAULT_EXPERIMENTS_PATH), ("--board-path", DEFAULT_BOARD_PATH)):
        ap.add_argument(fl, type=Path, default=df)
    sub = ap.add_subparsers(dest="cmd", required=True)
    specs = {
        "claim": [("resource", {}), ("--owner", {"required": True}), ("--ttl", {"type": float, "default": 1800.0}), ("--pid", {"type": int, "default": None}), ("--note", {"default": ""}), ("--ignore-budget-halt", {"action": "store_true"})],
        "release": [("resource", {}), ("--owner", {"default": None})],
        "renew": [("resource", {}), ("--owner", {"required": True}), ("--ttl", {"type": float, "default": 1800.0})],
        "list": [], "purge": [],
        "enqueue": [("--id", {"required": True}), ("--checkpoint", {"required": True}), ("--engine-sha", {"required": True}), ("--baseline", {"default": "cf_trade_plus_sci_safe_c6"}), ("--panel", {"default": ""}), ("--state", {"default": "queued_virgin", "choices": sorted(VALID_STATES)}), ("--owner", {"default": "orchestrator"}), ("--hypothesis-id", {"default": ""}), ("--mechanism-tag", {"default": ""}), ("--paradigm-family", {"default": ""}), ("--val-mean-sub-kl", {"type": float, "default": None}), ("--anchor-mode", {"default": ""}), ("--override-reason", {"default": ""}), ("--hypotheses-path", {"type": Path, "default": DEFAULT_HYPOTHESES_PATH}), ("--metrics-json", {"default": "{}"}), ("--note", {"default": ""}), ("--pid", {"type": int, "default": None}), ("--ttl", {"type": float, "default": DEFAULT_GATE_TTL_SEC})],
        "transition": [("--id", {"required": True}), ("--state", {"required": True, "choices": sorted(VALID_STATES)}), ("--owner", {"default": ""}), ("--panel", {"default": ""}), ("--note", {"default": ""}), ("--gate-metrics-json", {"default": "{}"}), ("--pid", {"type": int, "default": None}), ("--ttl", {"type": float, "default": DEFAULT_GATE_TTL_SEC})],
        "queue": [("--no-requeue-stale", {"action": "store_true"})],
        "record-exp": [("--id", {"required": True}), ("--hypothesis", {"required": True}), ("--status", {"required": True}), ("--champion", {"default": ""}), ("--delta-wins", {"type": float, "default": None}), ("--cost-usd", {"type": float, "default": 0.0}), ("--commit", {"default": ""}), ("--ceilings", {"default": ""}), ("--metrics-json", {"default": "{}"}), ("--note", {"default": ""})],
        "render-board": [("--max-recent", {"type": int, "default": 15})],
    }
    for name, opts in specs.items():
        p = sub.add_parser(name)
        for arg, kw in opts:
            p.add_argument(arg, **kw)
    a = ap.parse_args(argv)
    if a.cmd == "claim":
        ok = claim_resource(a.claims_dir, a.resource, a.owner, ttl_sec=a.ttl, pid=a.pid, note=a.note, ignore_budget_halt=a.ignore_budget_halt)
        print(json.dumps({"claimed": bool(ok), "budget_halted": ok is None, "resource": a.resource, "owner": a.owner}))
        return 0 if ok else 1
    if a.cmd == "renew":
        ok = renew_claim(a.claims_dir, a.resource, a.owner, ttl_sec=a.ttl)
        print(json.dumps({"renewed": ok, "resource": a.resource, "owner": a.owner}))
        return 0 if ok else 1
    dispatch = {
        "release": lambda: {"released": release_claim(a.claims_dir, a.resource, owner=a.owner), "resource": a.resource},
        "list": lambda: list_active_claims(a.claims_dir),
        "purge": lambda: {"purged": purge_stale_claims(a.claims_dir)},
        "enqueue": lambda: enqueue_candidate(a.queue_path, candidate_id=a.id, checkpoint_path=a.checkpoint, engine_sha256=a.engine_sha, baseline_id=a.baseline, seed_panel=a.panel, state=a.state, owner=a.owner, hypothesis_id=a.hypothesis_id, mechanism_tag=a.mechanism_tag, paradigm_family=a.paradigm_family, val_mean_sub_kl=a.val_mean_sub_kl, anchor_mode=a.anchor_mode, override_reason=a.override_reason, hypotheses_path=a.hypotheses_path if a.hypotheses_path.exists() else None, screen_metrics=json.loads(a.metrics_json), note=a.note, pid=a.pid, ttl_sec=a.ttl),
        "transition": lambda: transition_candidate(a.queue_path, a.id, a.state, owner=a.owner, seed_panel=a.panel, note=a.note, gate_metrics=json.loads(a.gate_metrics_json), pid=a.pid, ttl_sec=a.ttl),
        "queue": lambda: summarize_candidate_queue(a.queue_path, auto_requeue_stale=not a.no_requeue_stale),
        "record-exp": lambda: record_experiment(a.experiments_path, exp_id=a.id, hypothesis=a.hypothesis, status=a.status, champion_id=a.champion, delta_wins=a.delta_wins, cost_usd=a.cost_usd, commit=a.commit, ceiling_breaches=[c.strip() for c in a.ceilings.split(",") if c.strip()], metrics=json.loads(a.metrics_json), note=a.note, board_path=a.board_path),
        "render-board": lambda: {"board_path": str(render_board(a.experiments_path, a.board_path, max_recent=a.max_recent, queue_path=a.queue_path, budget_state_path=a.experiments_path.parent / "budget_state.json"))},
    }
    print(json.dumps(dispatch[a.cmd](), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
