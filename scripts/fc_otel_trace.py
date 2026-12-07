#!/usr/bin/env python3
"""Lightweight OpenTelemetry + Google Cloud Trace Correlator (`scripts/fc_otel_trace.py`).

Stdlib-only tracing and cross-process correlation carrying a single canonical
`run_id` across agent -> worker -> replay -> result.

Every span written to `runs/otel_traces.jsonl` (default) includes:
  - Standard OpenTelemetry fields:
      `trace_id` (32-hex W3C), `span_id` (16-hex W3C), `parent_span_id`,
      `name`, `start_time_unix_nano`, `end_time_unix_nano`, `attributes`, `status`
  - Google Cloud Logging / Cloud Trace correlation fields:
      `logging.googleapis.com/trace`, `logging.googleapis.com/spanId`,
      `logging.googleapis.com/trace_sampled`, `run_id`

Cross-process propagation via `LabTracer.child_env()`:
  - `CIV5_LAB_RUN_ID`
  - `CIV5_OTEL_TRACE_ID`
  - `CIV5_OTEL_PARENT_SPAN_ID`
  - `CIV5_OTEL_TRACE_FILE`
  - `CIV5_GCP_PROJECT` (when set)
  - `TRACEPARENT` (W3C traceparent header)

CLI examples:
  python3 scripts/fc_otel_trace.py query --run-id run_20261207_01
  python3 scripts/fc_otel_trace.py emit --name worker.step --run-id run_01 --gcp-project my-proj --attr seed=42
  python3 scripts/fc_otel_trace.py exec --name eval.worker --run-id run_01 -- python3 -c "print('hi')"
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRACE_FILE = REPO_ROOT / "runs" / "otel_traces.jsonl"

ENV_RUN_ID = "CIV5_LAB_RUN_ID"
ENV_TRACE_ID = "CIV5_OTEL_TRACE_ID"
ENV_PARENT_SPAN_ID = "CIV5_OTEL_PARENT_SPAN_ID"
ENV_TRACE_FILE = "CIV5_OTEL_TRACE_FILE"
ENV_GCP_PROJECT = "CIV5_GCP_PROJECT"

_HEX32_RE = re.compile(r"^[0-9a-f]{32}$")
_HEX16_RE = re.compile(r"^[0-9a-f]{16}$")
_ZERO_TRACE_ID = "0" * 32
_ZERO_SPAN_ID = "0" * 16

_WRITE_LOCK = threading.Lock()


def generate_trace_id() -> str:
    """Generate a W3C-compliant non-zero 32-character lowercase hex trace_id."""
    while True:
        tid = secrets.token_hex(16)
        if tid != _ZERO_TRACE_ID:
            return tid


def generate_span_id() -> str:
    """Generate a W3C-compliant non-zero 16-character lowercase hex span_id."""
    while True:
        sid = secrets.token_hex(8)
        if sid != _ZERO_SPAN_ID:
            return sid


def generate_run_id(prefix: str = "run") -> str:
    """Generate a readable unique canonical run_id."""
    return f"{prefix}_{int(time.time())}_{secrets.token_hex(4)}"


def is_valid_trace_id(value: Optional[str]) -> bool:
    if not isinstance(value, str):
        return False
    low = value.strip().lower()
    return bool(_HEX32_RE.match(low)) and low != _ZERO_TRACE_ID


def is_valid_span_id(value: Optional[str]) -> bool:
    if not isinstance(value, str):
        return False
    low = value.strip().lower()
    return bool(_HEX16_RE.match(low)) and low != _ZERO_SPAN_ID


def format_cloud_trace(trace_id: str, project: Optional[str]) -> Optional[str]:
    """Return Google Cloud Trace resource string when GCP project is set."""
    if not project:
        return None
    proj = str(project).strip()
    if not proj:
        return None
    return f"projects/{proj}/traces/{trace_id}"


def _json_safe(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, Mapping):
        return {str(k): _json_safe(v) for k, v in val.items()}
    if isinstance(val, (list, tuple, set)):
        return [_json_safe(v) for v in val]
    return str(val)


def _normalize_trace_id(trace_id: Optional[str]) -> str:
    if trace_id is None or not str(trace_id).strip():
        env_tid = os.environ.get(ENV_TRACE_ID, "").strip().lower()
        if is_valid_trace_id(env_tid):
            return env_tid
        return generate_trace_id()
    low = str(trace_id).strip().lower()
    if not is_valid_trace_id(low):
        raise ValueError(f"Invalid W3C trace_id (expected 32 non-zero hex chars): {trace_id!r}")
    return low


def _normalize_parent_span_id(parent_span_id: Optional[str]) -> Optional[str]:
    if parent_span_id is None:
        env_pid = os.environ.get(ENV_PARENT_SPAN_ID, "").strip().lower()
        return env_pid if is_valid_span_id(env_pid) else None
    low = str(parent_span_id).strip().lower()
    if not low:
        return None
    if not is_valid_span_id(low):
        raise ValueError(f"Invalid W3C parent_span_id (expected 16 non-zero hex chars): {parent_span_id!r}")
    return low


class SpanContext:
    """Mutable handle yielded inside `with tracer.span(...):`."""

    def __init__(
        self,
        *,
        name: str,
        trace_id: str,
        span_id: str,
        parent_span_id: Optional[str],
        run_id: str,
        service_name: str,
        kind: str = "INTERNAL",
        attributes: Optional[Mapping[str, Any]] = None,
        start_time_unix_nano: Optional[int] = None,
    ) -> None:
        self.name = str(name)
        self.trace_id = trace_id
        self.span_id = span_id
        self.parent_span_id = parent_span_id
        self.run_id = run_id
        self.service_name = service_name
        self.kind = str(kind)
        self.start_time_unix_nano = (
            int(start_time_unix_nano) if start_time_unix_nano is not None else time.time_ns()
        )
        self.end_time_unix_nano: Optional[int] = None
        self.attributes: Dict[str, Any] = {}
        if attributes:
            self.set_attributes(attributes)
        self.events: List[Dict[str, Any]] = []
        self.status: Dict[str, Any] = {"code": "OK"}

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[str(key)] = _json_safe(value)

    def set_attributes(self, attrs: Mapping[str, Any]) -> None:
        for k, v in attrs.items():
            self.set_attribute(str(k), v)

    def set_status(self, code: str, message: str = "") -> None:
        status_obj: Dict[str, Any] = {"code": str(code).upper()}
        if message:
            status_obj["message"] = str(message)
        self.status = status_obj

    def add_event(self, name: str, attributes: Optional[Mapping[str, Any]] = None) -> None:
        ev: Dict[str, Any] = {
            "name": str(name),
            "time_unix_nano": time.time_ns(),
        }
        if attributes:
            ev["attributes"] = {str(k): _json_safe(v) for k, v in attributes.items()}
        self.events.append(ev)

    def to_dict(self, *, project: Optional[str] = None) -> Dict[str, Any]:
        end_ns = self.end_time_unix_nano if self.end_time_unix_nano is not None else time.time_ns()
        dur_ms = round(max(0, end_ns - self.start_time_unix_nano) / 1_000_000.0, 3)
        attrs = dict(self.attributes)
        attrs.setdefault("run_id", self.run_id)
        attrs.setdefault("service.name", self.service_name)
        record: Dict[str, Any] = {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "kind": self.kind,
            "start_time_unix_nano": self.start_time_unix_nano,
            "end_time_unix_nano": end_ns,
            "duration_ms": dur_ms,
            "attributes": attrs,
            "status": dict(self.status),
            # Google Cloud Logging / Cloud Trace correlation fields
            "run_id": self.run_id,
            "logging.googleapis.com/trace": format_cloud_trace(self.trace_id, project),
            "logging.googleapis.com/spanId": self.span_id,
            "logging.googleapis.com/trace_sampled": True,
        }
        if self.events:
            record["events"] = list(self.events)
        return record


class LabTracer:
    """Thread-safe OpenTelemetry + Google Cloud Trace span recorder & context propagator."""

    def __init__(
        self,
        *,
        run_id: Optional[str] = None,
        trace_id: Optional[str] = None,
        parent_span_id: Optional[str] = None,
        project: Optional[str] = None,
        trace_file: Optional[Path | str] = None,
        service_name: str = "civ5-lab",
        resource_attributes: Optional[Mapping[str, Any]] = None,
    ) -> None:
        env_run_id = os.environ.get(ENV_RUN_ID, "").strip()
        self.run_id: str = str(run_id).strip() if (run_id and str(run_id).strip()) else (env_run_id or generate_run_id())
        self.trace_id: str = _normalize_trace_id(trace_id)
        self.root_parent_span_id: Optional[str] = _normalize_parent_span_id(parent_span_id)

        if project is not None:
            proj_s = str(project).strip()
            self.project: Optional[str] = proj_s or None
        else:
            env_proj = (os.environ.get(ENV_GCP_PROJECT) or os.environ.get("GOOGLE_CLOUD_PROJECT") or "").strip()
            self.project = env_proj or None

        if trace_file is not None and str(trace_file).strip():
            self.trace_file: Path = Path(trace_file)
        else:
            env_tf = os.environ.get(ENV_TRACE_FILE, "").strip()
            self.trace_file = Path(env_tf) if env_tf else DEFAULT_TRACE_FILE

        self.service_name: str = str(service_name)
        self.resource_attributes: Dict[str, Any] = (
            {str(k): _json_safe(v) for k, v in resource_attributes.items()} if resource_attributes else {}
        )
        self._local = threading.local()

    @classmethod
    def from_env(
        cls,
        *,
        trace_file: Optional[Path | str] = None,
        project: Optional[str] = None,
        service_name: str = "civ5-lab",
    ) -> "LabTracer":
        """Create a LabTracer inheriting `CIV5_LAB_RUN_ID`, `CIV5_OTEL_TRACE_ID`, and parent span from env."""
        return cls(trace_file=trace_file, project=project, service_name=service_name)

    def __enter__(self) -> "LabTracer":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    def _span_stack(self) -> List[SpanContext]:
        stack = getattr(self._local, "stack", None)
        if stack is None:
            stack = []
            self._local.stack = stack
        return stack

    @property
    def current_span(self) -> Optional[SpanContext]:
        stack = self._span_stack()
        return stack[-1] if stack else None

    @property
    def current_span_id(self) -> Optional[str]:
        cur = self.current_span
        if cur is not None:
            return cur.span_id
        return self.root_parent_span_id

    def write_span(self, span: SpanContext) -> Dict[str, Any]:
        """Serialize and atomically append a finished span record to the JSONL trace file."""
        record = span.to_dict(project=self.project)
        line = json.dumps(record, sort_keys=False, separators=(",", ":")) + "\n"
        with _WRITE_LOCK:
            self.trace_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.trace_file, "a", encoding="utf-8") as fp:
                fp.write(line)
                fp.flush()
        return record

    @contextlib.contextmanager
    def span(
        self,
        name: str,
        attributes: Optional[Mapping[str, Any]] = None,
        *,
        kind: str = "INTERNAL",
        parent_span_id: Optional[str] = None,
    ) -> Iterator[SpanContext]:
        """Open a linked child span, automatically recording duration, status, and exceptions."""
        stack = self._span_stack()
        if parent_span_id is not None:
            eff_parent = _normalize_parent_span_id(parent_span_id)
        elif stack:
            eff_parent = stack[-1].span_id
        else:
            eff_parent = self.root_parent_span_id

        merged_attrs = dict(self.resource_attributes)
        if attributes:
            merged_attrs.update(attributes)

        ctx = SpanContext(
            name=name,
            trace_id=self.trace_id,
            span_id=generate_span_id(),
            parent_span_id=eff_parent,
            run_id=self.run_id,
            service_name=self.service_name,
            kind=kind,
            attributes=merged_attrs,
        )
        stack.append(ctx)
        try:
            yield ctx
        except BaseException as exc:
            ctx.set_status("ERROR", f"{type(exc).__name__}: {exc}")
            ctx.set_attribute("exception.type", type(exc).__name__)
            ctx.set_attribute("exception.message", str(exc))
            raise
        finally:
            ctx.end_time_unix_nano = time.time_ns()
            if stack and stack[-1] is ctx:
                stack.pop()
            elif ctx in stack:
                stack.remove(ctx)
            self.write_span(ctx)

    def child_env(
        self,
        base_env: Optional[Mapping[str, str]] = None,
        *,
        span_id: Optional[str] = None,
        extra: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, str]:
        """Build subprocess environment propagating `run_id`, `trace_id`, and active `parent_span_id`."""
        env = dict(base_env) if base_env is not None else dict(os.environ)
        eff_span_id = span_id if span_id is not None else self.current_span_id

        env[ENV_RUN_ID] = self.run_id
        env[ENV_TRACE_ID] = self.trace_id
        env[ENV_TRACE_FILE] = str(self.trace_file)
        if eff_span_id:
            env[ENV_PARENT_SPAN_ID] = eff_span_id
            env["TRACEPARENT"] = f"00-{self.trace_id}-{eff_span_id}-01"
        else:
            env.pop(ENV_PARENT_SPAN_ID, None)
        if self.project:
            env[ENV_GCP_PROJECT] = self.project
        if extra:
            for k, v in extra.items():
                env[str(k)] = str(v)
        return env

    def cloud_log_fields(self, *, span_id: Optional[str] = None) -> Dict[str, Any]:
        """Return Google Cloud Logging correlation fields for structured log lines."""
        eff_span = span_id if span_id is not None else self.current_span_id
        return {
            "run_id": self.run_id,
            "trace_id": self.trace_id,
            "logging.googleapis.com/trace": format_cloud_trace(self.trace_id, self.project),
            "logging.googleapis.com/spanId": eff_span,
            "logging.googleapis.com/trace_sampled": True,
        }


def make_cloud_log_entry(
    message: str,
    *,
    severity: str = "INFO",
    tracer: Optional[LabTracer] = None,
    run_id: Optional[str] = None,
    trace_id: Optional[str] = None,
    span_id: Optional[str] = None,
    project: Optional[str] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Create a JSON-serializable Google Cloud Logging entry correlated to a trace/span."""
    if tracer is not None:
        fields = tracer.cloud_log_fields(span_id=span_id)
    else:
        tid = trace_id or os.environ.get(ENV_TRACE_ID, "")
        rid = run_id or os.environ.get(ENV_RUN_ID, "")
        sid = span_id or os.environ.get(ENV_PARENT_SPAN_ID)
        proj = project or os.environ.get(ENV_GCP_PROJECT) or os.environ.get("GOOGLE_CLOUD_PROJECT")
        fields = {
            "run_id": rid,
            "trace_id": tid,
            "logging.googleapis.com/trace": format_cloud_trace(tid, proj) if tid else None,
            "logging.googleapis.com/spanId": sid,
            "logging.googleapis.com/trace_sampled": True,
        }
    entry: Dict[str, Any] = {
        "severity": str(severity).upper(),
        "message": str(message),
        "timestamp_unix_nano": time.time_ns(),
        **fields,
    }
    if extra:
        for k, v in extra.items():
            entry[str(k)] = _json_safe(v)
    return entry


def load_spans(
    trace_file: Path | str = DEFAULT_TRACE_FILE,
    *,
    run_id: Optional[str] = None,
    trace_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Read JSONL spans from `trace_file`, optionally filtered by `run_id` and/or `trace_id`."""
    p = Path(trace_file)
    if not p.is_file():
        return []
    spans: List[Dict[str, Any]] = []
    tid_filter = trace_id.strip().lower() if trace_id else None
    rid_filter = run_id.strip() if run_id else None
    with open(p, "r", encoding="utf-8") as fp:
        for raw_line in fp:
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            if rid_filter is not None:
                rec_rid = rec.get("run_id") or (rec.get("attributes") or {}).get("run_id")
                if rec_rid != rid_filter:
                    continue
            if tid_filter is not None and str(rec.get("trace_id", "")).lower() != tid_filter:
                continue
            spans.append(rec)
    return spans


def build_span_tree(spans: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Link flat span records into a nested forest ordered by `start_time_unix_nano`."""
    nodes: Dict[str, Dict[str, Any]] = {}
    ordered_ids: List[str] = []
    for idx, sp in enumerate(spans):
        sid = str(sp.get("span_id") or f"unknown_{idx}")
        nodes[sid] = {
            "span": dict(sp),
            "children": [],
        }
        ordered_ids.append(sid)

    roots: List[Dict[str, Any]] = []
    for sid in ordered_ids:
        node = nodes[sid]
        pid = node["span"].get("parent_span_id")
        if pid and str(pid) in nodes and str(pid) != sid:
            nodes[str(pid)]["children"].append(node)
        else:
            roots.append(node)

    def _sort_node(node: Dict[str, Any]) -> None:
        node["children"].sort(key=lambda c: int(c["span"].get("start_time_unix_nano") or 0))
        for ch in node["children"]:
            _sort_node(ch)

    roots.sort(key=lambda r: int(r["span"].get("start_time_unix_nano") or 0))
    for r in roots:
        _sort_node(r)
    return roots


def _fmt_attrs(attrs: Mapping[str, Any], *, max_items: int = 8) -> str:
    skip = {"run_id", "service.name"}
    items = [(k, v) for k, v in attrs.items() if k not in skip]
    if not items:
        return ""
    parts = [f"{k}={v}" for k, v in items[:max_items]]
    if len(items) > max_items:
        parts.append(f"+{len(items) - max_items} more")
    return " {" + ", ".join(parts) + "}"


def format_span_tree(
    spans: Sequence[Mapping[str, Any]],
    *,
    gcp_project: Optional[str] = None,
) -> str:
    """Render a linked span tree as a readable ASCII hierarchy."""
    if not spans:
        return "No spans found."

    run_ids = sorted({str(s.get("run_id") or (s.get("attributes") or {}).get("run_id") or "") for s in spans if s.get("run_id") or (s.get("attributes") or {}).get("run_id")})
    trace_ids = sorted({str(s.get("trace_id") or "") for s in spans if s.get("trace_id")})
    cloud_traces = sorted({str(s.get("logging.googleapis.com/trace")) for s in spans if s.get("logging.googleapis.com/trace")})
    if not cloud_traces and gcp_project and trace_ids:
        cloud_traces = [format_cloud_trace(t, gcp_project) or "" for t in trace_ids]
        cloud_traces = [c for c in cloud_traces if c]

    lines: List[str] = []
    if run_ids:
        lines.append(f"Run ID:      {', '.join(run_ids)}")
    if trace_ids:
        lines.append(f"Trace ID(s): {', '.join(trace_ids)}")
    if cloud_traces:
        lines.append(f"Cloud Trace: {', '.join(cloud_traces)}")
    lines.append(f"Total Spans: {len(spans)}")
    lines.append("")

    roots = build_span_tree(spans)

    def _render(node: Dict[str, Any], prefix: str, is_last: bool, is_root: bool) -> None:
        sp = node["span"]
        name = str(sp.get("name", "<unnamed>"))
        sid = str(sp.get("span_id", ""))
        status_obj = sp.get("status") or {}
        st_code = str(status_obj.get("code", "OK")) if isinstance(status_obj, dict) else str(status_obj)
        st_msg = f": {status_obj.get('message')}" if isinstance(status_obj, dict) and status_obj.get("message") else ""
        start_ns = sp.get("start_time_unix_nano")
        end_ns = sp.get("end_time_unix_nano")
        if "duration_ms" in sp and sp["duration_ms"] is not None:
            dur_s = f"{float(sp['duration_ms']):.2f}ms"
        elif start_ns is not None and end_ns is not None:
            dur_s = f"{max(0, int(end_ns) - int(start_ns)) / 1_000_000.0:.2f}ms"
        else:
            dur_s = "?ms"
        attr_s = _fmt_attrs(sp.get("attributes") or {})
        connector = "" if is_root else ("└─ " if is_last else "├─ ")
        lines.append(f"{prefix}{connector}{name} [span={sid}, {dur_s}, {st_code}{st_msg}]{attr_s}")
        child_prefix = "" if is_root else (prefix + ("   " if is_last else "│  "))
        children = node["children"]
        for i, ch in enumerate(children):
            _render(ch, child_prefix, i == len(children) - 1, False)

    for idx, r in enumerate(roots):
        _render(r, "", idx == len(roots) - 1, True)
    return "\n".join(lines)


def _parse_kv_attrs(raw_attrs: Sequence[str]) -> Dict[str, Any]:
    parsed: Dict[str, Any] = {}
    for item in raw_attrs:
        if "=" not in item:
            parsed[item] = True
            continue
        k, v = item.split("=", 1)
        v_s = v.strip()
        if v_s.lower() in ("true", "false"):
            parsed[k.strip()] = v_s.lower() == "true"
        else:
            try:
                parsed[k.strip()] = int(v_s)
            except ValueError:
                try:
                    parsed[k.strip()] = float(v_s)
                except ValueError:
                    parsed[k.strip()] = v_s
    return parsed


def cmd_query(args: argparse.Namespace) -> int:
    spans = load_spans(args.trace_file, run_id=args.run_id, trace_id=args.trace_id)
    if args.json:
        out = {
            "run_id": args.run_id,
            "trace_id": args.trace_id,
            "count": len(spans),
            "tree": build_span_tree(spans),
            "spans": spans,
        }
        print(json.dumps(out, indent=2))
        return 0 if spans else 1
    if not spans:
        target = args.run_id or args.trace_id or "<all>"
        print(f"No spans found for {target} in {args.trace_file}")
        return 1
    print(format_span_tree(spans, gcp_project=args.gcp_project))
    return 0


def cmd_emit(args: argparse.Namespace) -> int:
    tracer = LabTracer(
        run_id=args.run_id or None,
        trace_id=args.trace_id or None,
        parent_span_id=args.parent_span_id or None,
        project=args.gcp_project or None,
        trace_file=args.trace_file,
        service_name=args.service_name,
    )
    attrs = _parse_kv_attrs(args.attr or [])
    start_ns = time.time_ns()
    dur_ns = max(0, int(round(float(args.duration_ms) * 1_000_000.0)))
    span = SpanContext(
        name=args.name,
        trace_id=tracer.trace_id,
        span_id=generate_span_id(),
        parent_span_id=tracer.root_parent_span_id,
        run_id=tracer.run_id,
        service_name=tracer.service_name,
        attributes=attrs,
        start_time_unix_nano=start_ns - dur_ns,
    )
    span.end_time_unix_nano = start_ns
    span.set_status(args.status, args.error_message or "")
    rec = tracer.write_span(span)
    print(json.dumps(rec, indent=2))
    return 0


def cmd_exec(args: argparse.Namespace) -> int:
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("ERROR: exec requires a command after --", file=sys.stderr)
        return 2
    tracer = LabTracer(
        run_id=args.run_id or None,
        trace_id=args.trace_id or None,
        parent_span_id=args.parent_span_id or None,
        project=args.gcp_project or None,
        trace_file=args.trace_file,
        service_name=args.service_name,
    )
    attrs = _parse_kv_attrs(args.attr or [])
    attrs["exec.argv"] = cmd
    with tracer.span(args.name, attributes=attrs) as sp:
        env = tracer.child_env()
        proc = subprocess.run(cmd, env=env)
        sp.set_attribute("exec.returncode", proc.returncode)
        if proc.returncode != 0:
            sp.set_status("ERROR", f"subprocess exited with code {proc.returncode}")
        return int(proc.returncode)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Lightweight OpenTelemetry + Google Cloud Trace Correlator for CivRL Lab"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("query", help="Print the full linked span tree for a run_id or trace_id")
    q.add_argument("--run-id", default=None, help="Canonical run_id to query")
    q.add_argument("--trace-id", default=None, help="Optional 32-hex W3C trace_id filter")
    q.add_argument("--trace-file", default=str(DEFAULT_TRACE_FILE), help="Path to otel_traces.jsonl")
    q.add_argument("--gcp-project", default=None, help="Optional GCP project for Cloud Trace URL formatting")
    q.add_argument("--json", action="store_true", help="Output span tree as structured JSON")

    e = sub.add_parser("emit", help="Emit a single traced span into otel_traces.jsonl")
    e.add_argument("--name", required=True, help="Span name (e.g. worker.rollout)")
    e.add_argument("--run-id", default=None)
    e.add_argument("--trace-id", default=None)
    e.add_argument("--parent-span-id", default=None)
    e.add_argument("--gcp-project", default=None, help="GCP project for logging.googleapis.com/trace")
    e.add_argument("--trace-file", default=str(DEFAULT_TRACE_FILE))
    e.add_argument("--service-name", default="civ5-lab")
    e.add_argument("--attr", action="append", default=[], help="Span attribute key=value (repeatable)")
    e.add_argument("--status", default="OK", choices=("OK", "ERROR", "UNSET"))
    e.add_argument("--error-message", default="")
    e.add_argument("--duration-ms", type=float, default=0.0)

    x = sub.add_parser("exec", help="Run a child command inside a traced span with propagated env")
    x.add_argument("--name", required=True, help="Span name")
    x.add_argument("--run-id", default=None)
    x.add_argument("--trace-id", default=None)
    x.add_argument("--parent-span-id", default=None)
    x.add_argument("--gcp-project", default=None)
    x.add_argument("--trace-file", default=str(DEFAULT_TRACE_FILE))
    x.add_argument("--service-name", default="civ5-lab")
    x.add_argument("--attr", action="append", default=[])
    x.add_argument("command", nargs=argparse.REMAINDER)

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.cmd == "query":
        return cmd_query(args)
    if args.cmd == "emit":
        return cmd_emit(args)
    if args.cmd == "exec":
        return cmd_exec(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
