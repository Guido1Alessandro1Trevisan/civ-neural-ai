#!/usr/bin/env python3
"""2-Lane Asynchronous CPU<->GPU Experiment Pipeline (`scripts/fc_async_pipeline.py`).

Overlaps independent candidates across two disjoint compute lanes for ~1.5x-1.8x
steady-state wall-clock throughput:
  - Lane 1 (GPU Train Lock, max concurrency = 1): trains Candidate `i+1`.
  - Lane 2 (CPU Fleet Eval Lock, max concurrency = 1): evaluates Candidate `i`
    on the Spot CPU fleet immediately after Candidate `i`'s training completes.

Safety & Accounting Guarantees:
  - Strict resource locks: never runs >1 GPU train job or >1 CPU fleet eval batch
    simultaneously (enforced AND dynamically measured in telemetry).
  - Unconditional `finally:` cleanup hook (`--on-exit-cmd` and/or Python callback)
    guaranteed to run for GPU/VM auto-stop on success, stage failure, timeout, or
    KeyboardInterrupt.
  - Honest timing telemetry: reports actual pipelined wall-clock vs sequential sum
    (`measured_pipeline_speedup`), measured GPU<->CPU overlap seconds, and per-lane
    utilization — zero simulated/projected numbers.
  - Supports `--dry-run`, JSON pipeline manifests, and deterministic mock timed
    stages for unit testing.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import queue
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union


CommandSpec = Union[str, Sequence[str]]


@dataclasses.dataclass(frozen=True)
class CandidateJob:
    name: str
    train_cmd: Optional[CommandSpec] = None
    eval_cmd: Optional[CommandSpec] = None
    env: Dict[str, str] = dataclasses.field(default_factory=dict)
    cwd: Optional[str] = None
    train_timeout_s: Optional[float] = None
    eval_timeout_s: Optional[float] = None


@dataclasses.dataclass
class StageExecution:
    candidate: str
    stage: str  # "train" | "eval"
    lane: str  # "gpu" | "cpu_fleet"
    command: Optional[CommandSpec]
    status: str  # "ok" | "failed" | "skipped" | "dry_run" | "timeout"
    returncode: int
    start_offset_s: float
    end_offset_s: float
    duration_s: float
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class CleanupExecution:
    configured: bool
    ran: bool
    returncode: int
    duration_s: float
    command: Optional[CommandSpec] = None
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class PipelineReport:
    ok: bool
    dry_run: bool
    fail_fast: bool
    n_candidates: int
    succeeded_candidates: List[str]
    failed_candidates: List[str]
    skipped_candidates: List[str]
    total_wall_s: float
    sequential_sum_s: float
    measured_pipeline_speedup: float
    overlap_s: float
    gpu_busy_s: float
    cpu_fleet_busy_s: float
    gpu_utilization_pct: float
    cpu_fleet_utilization_pct: float
    max_concurrent_gpu: int
    max_concurrent_cpu_fleet: int
    stages: List[StageExecution]
    cleanup: CleanupExecution

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "dry_run": self.dry_run,
            "fail_fast": self.fail_fast,
            "n_candidates": self.n_candidates,
            "succeeded_candidates": self.succeeded_candidates,
            "failed_candidates": self.failed_candidates,
            "skipped_candidates": self.skipped_candidates,
            "total_wall_s": round(self.total_wall_s, 6),
            "sequential_sum_s": round(self.sequential_sum_s, 6),
            "measured_pipeline_speedup": round(self.measured_pipeline_speedup, 4),
            "overlap_s": round(self.overlap_s, 6),
            "gpu_busy_s": round(self.gpu_busy_s, 6),
            "cpu_fleet_busy_s": round(self.cpu_fleet_busy_s, 6),
            "gpu_utilization_pct": round(self.gpu_utilization_pct, 2),
            "cpu_fleet_utilization_pct": round(self.cpu_fleet_utilization_pct, 2),
            "max_concurrent_gpu": self.max_concurrent_gpu,
            "max_concurrent_cpu_fleet": self.max_concurrent_cpu_fleet,
            "stages": [s.to_dict() for s in self.stages],
            "cleanup": self.cleanup.to_dict(),
        }


StageRunnerFn = Callable[
    [CandidateJob, str, CommandSpec, Optional[float]],
    Tuple[int, str],
]


def _default_subprocess_runner(
    job: CandidateJob,
    stage: str,
    cmd: CommandSpec,
    timeout_s: Optional[float],
) -> Tuple[int, str]:
    env = os.environ.copy()
    env.update(job.env)
    env["CIV5_PIPELINE_CANDIDATE"] = job.name
    env["CIV5_PIPELINE_STAGE"] = stage
    use_shell = isinstance(cmd, str)
    try:
        proc = subprocess.run(
            cmd if use_shell else list(cmd),
            shell=use_shell,
            cwd=job.cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        err = ""
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip()
            err = tail[-400:] if tail else f"exit code {proc.returncode}"
        return int(proc.returncode), err
    except subprocess.TimeoutExpired:
        return 124, f"stage timed out after {timeout_s}s"
    except Exception as exc:
        return 1, f"{type(exc).__name__}: {exc}"


def _run_cleanup_command(cmd: CommandSpec, timeout_s: float = 120.0) -> Tuple[int, str]:
    use_shell = isinstance(cmd, str)
    try:
        proc = subprocess.run(
            cmd if use_shell else list(cmd),
            shell=use_shell,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        err = ""
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip()
            err = tail[-400:] if tail else f"exit code {proc.returncode}"
        return int(proc.returncode), err
    except Exception as exc:
        return 1, f"{type(exc).__name__}: {exc}"


def _compute_overlap_seconds(
    intervals_a: Sequence[Tuple[float, float]],
    intervals_b: Sequence[Tuple[float, float]],
) -> float:
    total = 0.0
    for a0, a1 in intervals_a:
        if a1 <= a0:
            continue
        for b0, b1 in intervals_b:
            if b1 <= b0:
                continue
            ov = min(a1, b1) - max(a0, b0)
            if ov > 0.0:
                total += ov
    return total


def run_async_pipeline(
    candidates: Sequence[CandidateJob],
    *,
    on_exit_cmd: Optional[CommandSpec] = None,
    on_exit_callback: Optional[Callable[[], Any]] = None,
    fail_fast: bool = True,
    dry_run: bool = False,
    runner: Optional[StageRunnerFn] = None,
    cleanup_timeout_s: float = 120.0,
) -> PipelineReport:
    """Execute candidates in a 2-lane GPU-train <-> CPU-fleet-eval async pipeline.

    Candidate `i`'s `eval_stage` overlaps with Candidate `i+1`'s `train_stage`,
    subject to max-1 GPU lock and max-1 CPU-fleet lock. Unconditionally executes
    `on_exit_callback` and `on_exit_cmd` in a `finally:` block.
    """
    stage_runner = runner or _default_subprocess_runner
    t_pipeline_start = time.monotonic()

    gpu_lock = threading.Lock()
    cpu_lock = threading.Lock()
    metrics_lock = threading.Lock()

    active_gpu = 0
    max_active_gpu = 0
    active_cpu = 0
    max_active_cpu = 0

    stages: List[StageExecution] = []
    candidate_status: Dict[str, str] = {}
    eval_queue: "queue.Queue[Optional[CandidateJob]]" = queue.Queue()
    abort_event = threading.Event()

    def _record_stage(entry: StageExecution) -> None:
        with metrics_lock:
            stages.append(entry)

    def _execute_stage(
        job: CandidateJob,
        stage: str,
        lane: str,
        cmd: Optional[CommandSpec],
        timeout_s: Optional[float],
        lane_lock: threading.Lock,
    ) -> StageExecution:
        nonlocal active_gpu, max_active_gpu, active_cpu, max_active_cpu
        if cmd is None or (isinstance(cmd, str) and not cmd.strip()) or (
            not isinstance(cmd, str) and len(cmd) == 0
        ):
            now = time.monotonic() - t_pipeline_start
            entry = StageExecution(
                candidate=job.name,
                stage=stage,
                lane=lane,
                command=cmd,
                status="skipped",
                returncode=0,
                start_offset_s=now,
                end_offset_s=now,
                duration_s=0.0,
            )
            _record_stage(entry)
            return entry

        if dry_run:
            now = time.monotonic() - t_pipeline_start
            entry = StageExecution(
                candidate=job.name,
                stage=stage,
                lane=lane,
                command=cmd,
                status="dry_run",
                returncode=0,
                start_offset_s=now,
                end_offset_s=now,
                duration_s=0.0,
            )
            _record_stage(entry)
            return entry

        with lane_lock:
            with metrics_lock:
                if lane == "gpu":
                    active_gpu += 1
                    if active_gpu > max_active_gpu:
                        max_active_gpu = active_gpu
                else:
                    active_cpu += 1
                    if active_cpu > max_active_cpu:
                        max_active_cpu = active_cpu
            t0 = time.monotonic()
            rc = 1
            err = ""
            try:
                rc, err = stage_runner(job, stage, cmd, timeout_s)
            except Exception as exc:
                rc = 1
                err = f"{type(exc).__name__}: {exc}"
            finally:
                t1 = time.monotonic()
                with metrics_lock:
                    if lane == "gpu":
                        active_gpu -= 1
                    else:
                        active_cpu -= 1

        status = "ok" if rc == 0 else ("timeout" if rc == 124 else "failed")
        entry = StageExecution(
            candidate=job.name,
            stage=stage,
            lane=lane,
            command=cmd,
            status=status,
            returncode=rc,
            start_offset_s=t0 - t_pipeline_start,
            end_offset_s=t1 - t_pipeline_start,
            duration_s=max(0.0, t1 - t0),
            error=err,
        )
        _record_stage(entry)
        return entry

    def _gpu_train_worker() -> None:
        try:
            for job in candidates:
                if fail_fast and abort_event.is_set():
                    with metrics_lock:
                        candidate_status[job.name] = "skipped"
                    continue
                res = _execute_stage(
                    job,
                    stage="train",
                    lane="gpu",
                    cmd=job.train_cmd,
                    timeout_s=job.train_timeout_s,
                    lane_lock=gpu_lock,
                )
                if res.status in ("ok", "skipped", "dry_run"):
                    eval_queue.put(job)
                else:
                    with metrics_lock:
                        candidate_status[job.name] = "failed"
                    if fail_fast:
                        abort_event.set()
        finally:
            eval_queue.put(None)

    def _cpu_eval_worker() -> None:
        while True:
            job = eval_queue.get()
            if job is None:
                return
            if fail_fast and abort_event.is_set():
                with metrics_lock:
                    candidate_status[job.name] = "skipped"
                continue
            res = _execute_stage(
                job,
                stage="eval",
                lane="cpu_fleet",
                cmd=job.eval_cmd,
                timeout_s=job.eval_timeout_s,
                lane_lock=cpu_lock,
            )
            if res.status in ("ok", "skipped", "dry_run"):
                with metrics_lock:
                    candidate_status[job.name] = "ok"
            else:
                with metrics_lock:
                    candidate_status[job.name] = "failed"
                if fail_fast:
                    abort_event.set()

    cleanup_configured = bool(on_exit_cmd) or (on_exit_callback is not None)
    cleanup_exec = CleanupExecution(
        configured=cleanup_configured,
        ran=False,
        returncode=0,
        duration_s=0.0,
        command=on_exit_cmd,
    )

    t_train = threading.Thread(target=_gpu_train_worker, name="gpu-train-lane")
    t_eval = threading.Thread(target=_cpu_eval_worker, name="cpu-eval-lane")

    try:
        t_train.start()
        t_eval.start()
        t_train.join()
        t_eval.join()
    except KeyboardInterrupt:
        abort_event.set()
        t_train.join(timeout=5.0)
        t_eval.join(timeout=5.0)
        raise
    finally:
        if cleanup_configured and not dry_run:
            c0 = time.monotonic()
            cb_err = ""
            cmd_rc = 0
            cmd_err = ""
            if on_exit_callback is not None:
                try:
                    on_exit_callback()
                except Exception as exc:
                    cb_err = f"callback error: {type(exc).__name__}: {exc}"
                    cmd_rc = 1
            if on_exit_cmd:
                rc2, err2 = _run_cleanup_command(on_exit_cmd, timeout_s=cleanup_timeout_s)
                if rc2 != 0:
                    cmd_rc = rc2
                    cmd_err = err2
            c1 = time.monotonic()
            combined_err = "; ".join(x for x in (cb_err, cmd_err) if x)
            cleanup_exec = CleanupExecution(
                configured=True,
                ran=True,
                returncode=cmd_rc,
                duration_s=round(max(0.0, c1 - c0), 6),
                command=on_exit_cmd,
                error=combined_err,
            )
        elif cleanup_configured and dry_run:
            cleanup_exec = CleanupExecution(
                configured=True,
                ran=False,
                returncode=0,
                duration_s=0.0,
                command=on_exit_cmd,
                error="dry_run (not executed)",
            )

    total_wall_s = max(0.0, time.monotonic() - t_pipeline_start)

    gpu_intervals = [
        (s.start_offset_s, s.end_offset_s)
        for s in stages
        if s.lane == "gpu" and s.duration_s > 0.0
    ]
    cpu_intervals = [
        (s.start_offset_s, s.end_offset_s)
        for s in stages
        if s.lane == "cpu_fleet" and s.duration_s > 0.0
    ]

    gpu_busy_s = sum(s.duration_s for s in stages if s.lane == "gpu")
    cpu_busy_s = sum(s.duration_s for s in stages if s.lane == "cpu_fleet")
    sequential_sum_s = gpu_busy_s + cpu_busy_s
    overlap_s = _compute_overlap_seconds(gpu_intervals, cpu_intervals)

    if dry_run or total_wall_s <= 0.0 or sequential_sum_s <= 0.0:
        speedup = 1.0
        gpu_util = 0.0
        cpu_util = 0.0
    else:
        speedup = sequential_sum_s / total_wall_s
        gpu_util = min(100.0, 100.0 * gpu_busy_s / total_wall_s)
        cpu_util = min(100.0, 100.0 * cpu_busy_s / total_wall_s)

    succeeded = [j.name for j in candidates if candidate_status.get(j.name) == "ok"]
    failed = [j.name for j in candidates if candidate_status.get(j.name) == "failed"]
    skipped = [
        j.name
        for j in candidates
        if candidate_status.get(j.name) not in ("ok", "failed")
    ]
    all_ok = (len(failed) == 0) and (len(skipped) == 0) and (cleanup_exec.returncode == 0)

    return PipelineReport(
        ok=all_ok,
        dry_run=dry_run,
        fail_fast=fail_fast,
        n_candidates=len(candidates),
        succeeded_candidates=succeeded,
        failed_candidates=failed,
        skipped_candidates=skipped,
        total_wall_s=total_wall_s,
        sequential_sum_s=sequential_sum_s,
        measured_pipeline_speedup=speedup,
        overlap_s=overlap_s,
        gpu_busy_s=gpu_busy_s,
        cpu_fleet_busy_s=cpu_busy_s,
        gpu_utilization_pct=gpu_util,
        cpu_fleet_utilization_pct=cpu_util,
        max_concurrent_gpu=max_active_gpu,
        max_concurrent_cpu_fleet=max_active_cpu,
        stages=stages,
        cleanup=cleanup_exec,
    )


def load_pipeline_manifest(
    path: Path,
) -> Tuple[List[CandidateJob], Optional[CommandSpec]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_cands = raw.get("candidates")
    if not isinstance(raw_cands, list) or not raw_cands:
        raise ValueError(f"Manifest {path} must define a non-empty 'candidates' list")
    jobs: List[CandidateJob] = []
    seen = set()
    for idx, item in enumerate(raw_cands):
        if not isinstance(item, Mapping) or not item.get("name"):
            raise ValueError(f"Candidate #{idx} in {path} requires a non-empty 'name'")
        name = str(item["name"])
        if name in seen:
            raise ValueError(f"Duplicate candidate name {name!r} in {path}")
        seen.add(name)
        env = {str(k): str(v) for k, v in (item.get("env") or {}).items()}
        jobs.append(
            CandidateJob(
                name=name,
                train_cmd=item.get("train_cmd"),
                eval_cmd=item.get("eval_cmd"),
                env=env,
                cwd=item.get("cwd"),
                train_timeout_s=(
                    None if item.get("train_timeout_s") is None else float(item["train_timeout_s"])
                ),
                eval_timeout_s=(
                    None if item.get("eval_timeout_s") is None else float(item["eval_timeout_s"])
                ),
            )
        )
    on_exit = raw.get("on_exit_cmd")
    return jobs, on_exit


def build_mock_candidates(
    n_candidates: int,
    *,
    train_s: float = 0.20,
    eval_s: float = 0.20,
    fail_candidate_idx: Optional[int] = None,
    fail_stage: str = "train",
) -> List[CandidateJob]:
    """Build deterministic Python-sleep mock candidate commands for local pipeline tests."""
    py = sys.executable
    jobs: List[CandidateJob] = []
    for idx in range(n_candidates):
        t_code = (
            f"import sys, time; time.sleep({train_s:.4f}); "
            f"sys.exit({1 if (fail_candidate_idx == idx and fail_stage == 'train') else 0})"
        )
        e_code = (
            f"import sys, time; time.sleep({eval_s:.4f}); "
            f"sys.exit({1 if (fail_candidate_idx == idx and fail_stage == 'eval') else 0})"
        )
        jobs.append(
            CandidateJob(
                name=f"cand_{idx + 1}",
                train_cmd=[py, "-c", t_code],
                eval_cmd=[py, "-c", e_code],
            )
        )
    return jobs


def format_pipeline_markdown(report: PipelineReport) -> str:
    lines: List[str] = []
    lines.append("# CivRL 2-Lane Async Pipeline Timing Report")
    lines.append("")
    lines.append(
        f"- **Status:** `{'OK' if report.ok else 'FAILED'}` "
        f"(dry_run=`{report.dry_run}`, fail_fast=`{report.fail_fast}`)"
    )
    lines.append(
        f"- **Measured Wall Clock:** `{report.total_wall_s:.3f}s` vs "
        f"**Sequential Sum:** `{report.sequential_sum_s:.3f}s` -> "
        f"**Measured Speedup:** `{report.measured_pipeline_speedup:.2f}x`"
    )
    lines.append(
        f"- **Measured GPU<->CPU Overlap:** `{report.overlap_s:.3f}s` | "
        f"**GPU Busy:** `{report.gpu_busy_s:.3f}s` ({report.gpu_utilization_pct:.1f}%) | "
        f"**CPU Fleet Busy:** `{report.cpu_fleet_busy_s:.3f}s` ({report.cpu_fleet_utilization_pct:.1f}%)"
    )
    lines.append(
        f"- **Lock Invariants:** `max_concurrent_gpu={report.max_concurrent_gpu}` (<=1), "
        f"`max_concurrent_cpu_fleet={report.max_concurrent_cpu_fleet}` (<=1)"
    )
    lines.append(
        f"- **Cleanup Hook:** configured=`{report.cleanup.configured}`, "
        f"ran=`{report.cleanup.ran}`, rc=`{report.cleanup.returncode}`, "
        f"duration=`{report.cleanup.duration_s:.3f}s`"
    )
    lines.append("")
    lines.append("| Candidate | Stage | Lane | Status | Start (s) | End (s) | Duration (s) | RC |")
    lines.append("|---|---|---|---|---:|---:|---:|---:|")
    for s in report.stages:
        lines.append(
            f"| `{s.candidate}` | `{s.stage}` | `{s.lane}` | `{s.status}` | "
            f"{s.start_offset_s:.3f} | {s.end_offset_s:.3f} | {s.duration_s:.3f} | {s.returncode} |"
        )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="2-Lane Async CPU<->GPU Pipeline Orchestrator with Unconditional Auto-Stop"
    )
    ap.add_argument("--manifest", default="", help="Path to JSON pipeline manifest")
    ap.add_argument(
        "--mock-candidates",
        type=int,
        default=0,
        help="Run N deterministic mock timed candidates instead of a manifest",
    )
    ap.add_argument("--mock-train-s", type=float, default=0.20)
    ap.add_argument("--mock-eval-s", type=float, default=0.20)
    ap.add_argument("--on-exit-cmd", default="", help="Unconditional cleanup/auto-stop command")
    ap.add_argument("--continue-on-error", action="store_true", help="Disable fail-fast on error")
    ap.add_argument("--dry-run", action="store_true", help="Print schedule without executing stages")
    ap.add_argument("--report-json", default="", help="Optional path to write JSON timing report")
    ap.add_argument("--report-md", default="", help="Optional path to write Markdown timing report")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    manifest_on_exit: Optional[CommandSpec] = None
    if args.manifest:
        jobs, manifest_on_exit = load_pipeline_manifest(Path(args.manifest))
    elif args.mock_candidates > 0:
        jobs = build_mock_candidates(
            args.mock_candidates,
            train_s=args.mock_train_s,
            eval_s=args.mock_eval_s,
        )
    else:
        ap.error("Provide either --manifest <path> or --mock-candidates <N>.")

    on_exit = args.on_exit_cmd or manifest_on_exit
    report = run_async_pipeline(
        jobs,
        on_exit_cmd=on_exit,
        fail_fast=(not args.continue_on_error),
        dry_run=args.dry_run,
    )

    md_text = format_pipeline_markdown(report)
    print(md_text, end="")

    if args.report_json:
        p = Path(args.report_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    if args.report_md:
        p = Path(args.report_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md_text, encoding="utf-8")

    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
