#!/usr/bin/env python3
"""Civ5 Research Lab Front-Door Telemetry CLI (`scripts/fc_lab_status.py`).

Provides one unified terminal front door (`./scripts/lab status --watch`) with
three drill-down telemetry views (zero external dependencies beyond Python stdlib
+ NumPy; works cleanly on Python 3.9+ and 3.12):

  1. View 1 — Research Agents (`lab agents` / `lab status`):
     Parses Antigravity brain `transcript.jsonl` trees (`invoke_subagent` parent
     linking), `git worktree list`, and active local processes/background jobs.
  2. View 2 — Experiments & Workers (`lab jobs` / `lab status`):
     Scans `runs/` (Gate 0 `v21_vs_v22_funnel`, `eval_games.jsonl`, `gate0*.log`,
     `phaseC*`, `lab_velocity_ledger.jsonl`, `cf_summary.json`, and optional live
     or cached GCP worker status). Strictly separates Official Non-Time Wins,
     Official Time Wins, and Turn-Cap / Unfinished Outcomes by binary x difficulty.
  3. View 3 — In-Game Decisions (`lab inspect`):
     Inspects `.fct1`/`.fct1.gz` (zero-torch binary reader), `override_trace.jsonl`
     (`CIV5_FC_TRACE_OVERRIDES=1`), `audit.json`, `summary.csv` / `eval_games.jsonl`,
     with optional SQLite `equal.db` item decoding and built-in
     `--acceptance-emergency` side-by-side `v22` vs `v21` acceptance verification.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime
import gzip
import json
import math
import os
import re
import shlex
import socket
import sqlite3
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import fc_v21_vs_v22_funnel as fnl  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - standalone fallback
    fnl = None

try:
    import fc_lab_ledger as lab_ledger  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - standalone fallback
    lab_ledger = None


# ============================================================================
# Canonical Engine Constants & Verb / Order Decoding Tables
# ============================================================================

SUBSYSTEM_NAMES: Dict[int, str] = (
    dict(fnl.SUBSYSTEM_NAMES)
    if fnl is not None
    else {
        0: "SUB_RESEARCH",
        1: "SUB_CITY_PRODUCTION",
        2: "SUB_CITY_CITIZENS",
        3: "SUB_CITY_PURCHASE",
        4: "SUB_CITY_COMBAT",
        5: "SUB_CITY_CONQUEST",
        6: "SUB_POLICY_CIVICS",
        7: "SUB_RELIGION",
        8: "SUB_TRADE_ROUTE",
        9: "SUB_SETTLER_WORKER",
        10: "SUB_MILITARY_OP",
        11: "SUB_UNIT_ORDER",
        12: "SUB_DIPLOMACY_PROACTIVE",
        13: "SUB_ESPIONAGE_CONGRESS",
        14: "SUB_GREAT_PEOPLE",
    }
)
NAME_TO_SUBSYSTEM: Dict[str, int] = {v: k for k, v in SUBSYSTEM_NAMES.items()}

CANONICAL_DIFFICULTIES: Tuple[str, ...] = (
    "Prince",
    "King",
    "Emperor",
    "Immortal",
    "Deity",
)
_DIFF_ALIAS: Dict[str, str] = {
    "prince": "Prince",
    "fair_prince": "Prince",
    "fp": "Prince",
    "handicap_prince": "Prince",
    "king": "King",
    "king_100": "King",
    "handicap_king": "King",
    "emperor": "Emperor",
    "emp": "Emperor",
    "emperor_100": "Emperor",
    "handicap_emperor": "Emperor",
    "immortal": "Immortal",
    "imm": "Immortal",
    "immortal_100": "Immortal",
    "handicap_immortal": "Immortal",
    "deity": "Deity",
    "deity_100": "Deity",
    "handicap_deity": "Deity",
    "h2h": "H2H",
}

ORDER_TYPE_NAMES: Dict[int, str] = {
    0: "ORDER_TRAIN",
    1: "ORDER_CONSTRUCT",
    2: "ORDER_CREATE",
    3: "ORDER_MAINTAIN",
}

# Canonical verb names from cpp/policy/CivFullControlNet.h:3503-3623
VERB_NAMES_BY_SUB: Dict[Tuple[int, int], str] = {
    (0, 0): "TECH_PICK",
    (0, 1): "TECH_FREE_PICK",
    (1, 4): "PROD_TRAIN",
    (1, 5): "PROD_CONSTRUCT",
    (1, 6): "PROD_CREATE",
    (1, 7): "PROD_MAINTAIN",
    (2, 8): "CITIZEN_ASSIGN_0",
    (2, 9): "CITIZEN_ASSIGN_1",
    (2, 10): "CITIZEN_ASSIGN_2",
    (2, 11): "CITIZEN_ASSIGN_3",
    (3, 12): "PURCHASE_HOLD",
    (3, 13): "BUY_UNIT",
    (3, 14): "BUY_BUILDING",
    (3, 15): "BUY_PLOT",
    (4, 16): "CITY_COMBAT_HOLD",
    (4, 17): "CITY_BOMBARD",
    (4, 18): "CITY_LETHAL_KILL",
    (4, 19): "CITY_ANTI_SIEGE",
    (5, 20): "CONQUEST_ANNEX",
    (5, 21): "CONQUEST_PUPPET",
    (5, 22): "CONQUEST_RAZE",
    (5, 23): "CONQUEST_LIBERATE",
    (6, 24): "POLICY_OPENER",
    (6, 25): "POLICY_PICK",
    (6, 26): "IDEOLOGY_TENET",
    (6, 27): "IDEOLOGY_SWITCH",
    (7, 28): "RELIGION_BELIEF_0",
    (7, 29): "RELIGION_BELIEF_1",
    (7, 30): "RELIGION_BELIEF_2",
    (7, 31): "RELIGION_BELIEF_3",
    (8, 32): "TR_EXTERNAL",
    (8, 33): "TR_INTERNAL_FOOD",
    (8, 34): "TR_INTERNAL_PROD",
    (8, 35): "TR_RELOCATE",
    (9, 36): "FOUND_OR_BUILD",
    (9, 37): "MOVE_TO_SITE",
    (9, 38): "RETREAT",
    (9, 39): "WAIT_IDLE",
    (10, 2): "OP_WITHDRAW",
    (10, 40): "OP_NONE",
    (10, 41): "OP_DEFEND",
    (10, 42): "OP_ATTACK",
    (10, 43): "OP_SIEGE",
    (11, 2): "UNIT_REBASE_DEFER",
    (11, 3): "PROMOTE_OR_UPGRADE",
    (11, 44): "RANGE_ATTACK",
    (11, 45): "AIR_OR_NUKE",
    (11, 46): "MELEE_ATTACK",
    (11, 47): "PILLAGE",
    (11, 59): "UNIT_DISBAND",
    (11, 60): "UNIT_MOVE",
    (11, 61): "UNIT_HEAL",
    (11, 62): "UNIT_FORTIFY",
    (11, 63): "UNIT_SKIP",
    (12, 48): "DIPLO_WAIT_REJECT",
    (12, 49): "DIPLO_PEACE_ACCEPT",
    (12, 50): "DIPLO_HOSTILE",
    (12, 51): "DIPLO_COOP_TRADE",
    (13, 52): "SPY_HOLD",
    (13, 53): "SPY_DEFEND",
    (13, 54): "SPY_FOREIGN_INTEL",
    (13, 55): "WC_DIPLOMAT_VOTE",
    (14, 56): "GP_SKIP",
    (14, 57): "GP_MOVE_GOAL",
    (14, 58): "GP_BUILD_IMP",
    (14, 59): "GP_ACTIVE_ABILITY",
}
VERB_NAMES_FALLBACK: Dict[int, str] = {v: name for (_, v), name in VERB_NAMES_BY_SUB.items()}

# FCT1 binary stream layout (matches scripts/fc_v21_vs_v22_funnel.py)
_FCT1_MAGIC = getattr(fnl, "_FCT1_MAGIC", 0x31544346)
_FCT1_VERSION = getattr(fnl, "_FCT1_VERSION", 1)
_FCT1_HDR = getattr(fnl, "_FCT1_HDR", struct.Struct("<6I"))
_FCT1_FTYPE = getattr(fnl, "_FCT1_FTYPE", struct.Struct("<I"))
_FCT1_WMETA = getattr(fnl, "_FCT1_WMETA", struct.Struct("<Iii2h4B"))
_FCT1_DMETA = getattr(fnl, "_FCT1_DMETA", struct.Struct("<2i4BI4h2f"))

DEFAULT_BRAIN_DIR = Path.home() / ".gemini" / "antigravity-cli" / "brain"
DEFAULT_SSH_KEY = str(Path.home() / ".ssh" / "civ5_gcp_ed25519")
DEFAULT_GCP_PROJECT = os.environ.get("CIV5_GCP_PROJECT", "reinforcenow")
DEFAULT_DB_PATH = Path("/home/guido/civ5-work/data/equal.db")

# Spot vCPU hourly cost estimate for GCP n2d-highcpu-128 (~$0.58/hr => ~$0.00453/vCPU-hr)
SPOT_VCPU_USD_PER_HOUR = 0.00453
MACHINE_HOURLY_SPOT_USD: Dict[str, float] = {
    "n2d-highcpu-128": 0.58,
    "n2d-highcpu-96": 0.44,
    "n2d-highcpu-64": 0.29,
    "n2d-standard-64": 0.42,
    "c3d-highcpu-180": 1.15,
    "g2-standard-8": 0.35,
    "g2-standard-12": 0.50,
    "a2-highgpu-1g": 1.15,
    "e2-standard-8": 0.12,
    "e2-standard-4": 0.06,
}

NA_NO_CONFIRMED = getattr(lab_ledger, "NA_NO_CONFIRMED", "N/A (0 confirmed improvements yet)")


# ============================================================================
# Shared Formatting & Parsing Helpers
# ============================================================================

class _Ansi:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def _wrap(self, code: str, text: str) -> str:
        if not self.enabled:
            return text
        return f"\033[{code}m{text}\033[0m"

    def bold(self, s: str) -> str:
        return self._wrap("1", s)

    def dim(self, s: str) -> str:
        return self._wrap("2", s)

    def cyan(self, s: str) -> str:
        return self._wrap("36", s)

    def green(self, s: str) -> str:
        return self._wrap("32", s)

    def yellow(self, s: str) -> str:
        return self._wrap("33", s)

    def red(self, s: str) -> str:
        return self._wrap("31", s)

    def magenta(self, s: str) -> str:
        return self._wrap("35", s)


def _utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def _iso_utc(dt: Optional[datetime.datetime] = None) -> str:
    d = dt or _utc_now()
    return d.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _parse_iso_ts(raw: Optional[str]) -> Optional[float]:
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        return datetime.datetime.fromisoformat(s).timestamp()
    except Exception:
        return None


def format_age(seconds: Optional[float]) -> str:
    if seconds is None or not math.isfinite(seconds):
        return "n/a"
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec}s"
    if sec < 3600:
        m = sec // 60
        rem = sec % 60
        return f"{m}m{rem:02d}s" if m < 10 and rem > 0 else f"{m}m"
    if sec < 86400:
        h = sec // 3600
        m = (sec % 3600) // 60
        return f"{h}h{m:02d}m" if m > 0 else f"{h}h"
    d = sec // 86400
    h = (sec % 86400) // 3600
    return f"{d}d{h}h" if h > 0 else f"{d}d"


def format_duration(seconds: Optional[float]) -> str:
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "n/a"
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60.0:.1f}m"
    return f"{seconds / 3600.0:.2f}h"


def _trunc(text: str, width: int) -> str:
    s = " ".join(str(text or "").split())
    if len(s) <= width:
        return s
    if width <= 3:
        return s[:width]
    return s[: width - 1] + "…"


def normalize_difficulty(raw: Any) -> str:
    s = str(raw or "").strip()
    if not s:
        return "Unknown"
    low = s.lower()
    if low in _DIFF_ALIAS:
        return _DIFF_ALIAS[low]
    for key, canon in _DIFF_ALIAS.items():
        if key in low:
            return canon
    return s.capitalize()


def normalize_sub_id(raw: Any) -> int:
    if fnl is not None:
        return int(fnl.normalize_sub_id(raw))
    if isinstance(raw, bool):
        return -1
    if isinstance(raw, int):
        return raw
    s = str(raw or "").strip()
    if not s:
        return -1
    if s.lstrip("-").isdigit():
        return int(s)
    up = s.upper()
    if up in NAME_TO_SUBSYSTEM:
        return NAME_TO_SUBSYSTEM[up]
    if not up.startswith("SUB_") and f"SUB_{up}" in NAME_TO_SUBSYSTEM:
        return NAME_TO_SUBSYSTEM[f"SUB_{up}"]
    return -1


def verb_name(sub_id: int, verb_id: int) -> str:
    if (sub_id, verb_id) in VERB_NAMES_BY_SUB:
        return VERB_NAMES_BY_SUB[(sub_id, verb_id)]
    if verb_id in VERB_NAMES_FALLBACK:
        return VERB_NAMES_FALLBACK[verb_id]
    return f"VERB_{verb_id}"


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.is_file():
        return rows
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                s = ln.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
                elif isinstance(obj, list):
                    for item in obj:
                        if isinstance(item, dict):
                            rows.append(item)
    except OSError:
        return rows
    return rows


def _render_table(headers: Sequence[str], rows: Sequence[Sequence[str]], *, right_align: Set[int] = frozenset()) -> List[str]:
    if not headers:
        return []
    widths = [len(str(h)) for h in headers]
    for r in rows:
        for i, cell in enumerate(r):
            if i < len(widths):
                widths[i] = max(widths[i], len(str(cell)))

    def _fmt_row(vals: Sequence[str]) -> str:
        parts: List[str] = []
        for i, v in enumerate(vals):
            w = widths[i]
            s = str(v)
            parts.append(s.rjust(w) if i in right_align else s.ljust(w))
        return "  ".join(parts)

    lines = [_fmt_row(headers), "  ".join("-" * w for w in widths)]
    for r in rows:
        lines.append(_fmt_row(r))
    return lines


def _git_info(repo_root: Path) -> Dict[str, str]:
    info = {"commit": "unknown", "branch": "unknown"}
    try:
        r = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if r.returncode == 0:
            info["commit"] = r.stdout.strip()
        r2 = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if r2.returncode == 0:
            info["branch"] = r2.stdout.strip()
    except Exception:
        pass
    return info


# ============================================================================
# VIEW 1: RESEARCH AGENTS (Transcripts, Worktrees, Processes)
# ============================================================================

_SUBAGENT_CREATED_RE = re.compile(r'"conversationId"\s*:\s*"([^"]+)"')
_SYSTEM_SENDER_RE = re.compile(r"sender=([0-9a-zA-Z_-]+)")
_USER_REQ_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)
_RUN_ID_RE = re.compile(
    r"(?:--run-id|--out-dir|--out)\s+([^\s\"']+) | "
    r"\b((?:v21_vs_v22_funnel|gate0|phase[A-Za-z0-9]+|cf_[A-Za-z0-9_-]+|fc_fleet_[A-Za-z0-9_-]+)[A-Za-z0-9_.-]*)\b",
    re.VERBOSE,
)
_LOG_REF_RE = re.compile(r"(?:^|[\s\"'=:/])([A-Za-z0-9_.-]+(?:gate0[A-Za-z0-9_.-]*|funnel[A-Za-z0-9_.-]*|eval[A-Za-z0-9_.-]*|phase[A-Za-z0-9_.-]*|task-[0-9]+)\.log|eval_games\.jsonl)\b")
_VM_REF_RE = re.compile(r"\b(civ5-[a-z0-9-]+|\d{1,3}(?:\.\d{1,3}){3})\b")
_AGENT_ROLE_PREFIX_RE = re.compile(r"You are (Agent\s+\d+[^.\n]{0,60})", re.IGNORECASE)
_JS_LOG_NOISE = frozenset({"console.log", "math.log", "logger.log", "window.log", "debug.log"})


def _unquote_arg(val: Any) -> str:
    """Decode Antigravity transcript JSON-encoded tool arg strings cleanly."""
    if val is None:
        return ""
    if not isinstance(val, str):
        return str(val)
    s = val.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            decoded = json.loads(s)
            if isinstance(decoded, str):
                return decoded
        except json.JSONDecodeError:
            pass
    return val


def list_git_worktrees(repo_root: Path) -> List[Dict[str, str]]:
    """Parse `git worktree list --porcelain` safely."""
    out: List[Dict[str, str]] = []
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "worktree", "list", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode != 0:
            return out
        cur: Dict[str, str] = {}
        for raw_ln in proc.stdout.splitlines():
            ln = raw_ln.strip()
            if not ln:
                if cur:
                    out.append(cur)
                    cur = {}
                continue
            if ln.startswith("worktree "):
                cur["path"] = ln[len("worktree ") :].strip()
                cur["name"] = Path(cur["path"]).name
            elif ln.startswith("HEAD "):
                cur["head"] = ln[len("HEAD ") :].strip()[:8]
            elif ln.startswith("branch "):
                cur["branch"] = ln[len("branch ") :].strip().replace("refs/heads/", "")
            elif ln == "detached":
                cur["branch"] = "detached"
        if cur:
            out.append(cur)
    except Exception:
        pass
    return out


def list_active_lab_processes() -> List[Dict[str, Any]]:
    """Inspect active local processes relevant to Civ5 experiments / evaluations."""
    procs: List[Dict[str, Any]] = []
    keywords = (
        "fc_eval",
        "fc_v21_vs_v22_funnel",
        "fc_cf_engine",
        "fc_real_bnw_rl",
        "fc_async_pipeline",
        "civ5-headless",
        "gate0",
        "run_phase",
        "run_probes",
        "pytest",
    )
    my_pid = os.getpid()
    try:
        r = subprocess.run(
            ["ps", "-eo", "pid,ppid,etime,command"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode != 0:
            return procs
        for ln in r.stdout.splitlines()[1:]:
            parts = ln.strip().split(None, 3)
            if len(parts) < 4:
                continue
            try:
                pid = int(parts[0])
                ppid = int(parts[1])
            except ValueError:
                continue
            if pid == my_pid:
                continue
            etime = parts[2]
            cmd = parts[3]
            low = cmd.lower()
            if "fc_lab_status.py" in low:
                continue
            if any(kw in low for kw in keywords):
                run_ref = _extract_run_ref(cmd)
                procs.append(
                    {
                        "pid": pid,
                        "ppid": ppid,
                        "etime": etime,
                        "command": _trunc(cmd, 110),
                        "run_ref": run_ref,
                    }
                )
    except Exception:
        pass
    return procs


def _extract_run_refs(text: str) -> List[str]:
    if not text:
        return []
    refs: List[str] = []
    for m in _RUN_ID_RE.finditer(text):
        val = (m.group(1) or m.group(2) or "").strip().strip("'\",.;:)")
        if val and not any(ch in val for ch in "(){}\n"):
            refs.append(Path(val).name if "/" in val else val)
    for m_log in _LOG_REF_RE.finditer(text):
        cand = Path(m_log.group(1).strip("'\",.;:)")).name
        if cand.lower() not in _JS_LOG_NOISE:
            refs.append(cand)
    return list(dict.fromkeys(refs))


def _extract_run_ref(text: str) -> str:
    refs = _extract_run_refs(text)
    return refs[0] if refs else ""


def _parse_single_transcript(
    conv_id: str,
    transcript_path: Path,
    *,
    worktrees: Sequence[Mapping[str, str]],
    now_ts: float,
) -> Dict[str, Any]:
    """Parse one `transcript.jsonl` file and extract agent telemetry + spawned children."""
    mtime_ts = 0.0
    try:
        mtime_ts = transcript_path.stat().st_mtime
    except OSError:
        pass

    steps: List[Dict[str, Any]] = []
    # Read efficiently: for huge transcripts (>2MB), keep first 20 lines and last 120 lines
    try:
        size = transcript_path.stat().st_size
        if size > 2_000_000:
            with transcript_path.open("r", encoding="utf-8", errors="replace") as fh:
                head_lines: List[str] = []
                tail_dq: collections.deque[str] = collections.deque(maxlen=150)
                for idx, ln in enumerate(fh):
                    if idx < 20:
                        head_lines.append(ln)
                    tail_dq.append(ln)
            raw_lines = head_lines + [x for x in tail_dq if x not in head_lines]
        else:
            raw_lines = transcript_path.read_text(encoding="utf-8", errors="replace").splitlines()
        for ln in raw_lines:
            s = ln.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    steps.append(obj)
            except json.JSONDecodeError:
                continue
    except OSError:
        pass

    parent_from_sys = ""
    role_hint = ""
    task_hint = ""
    last_ts = mtime_ts
    last_concrete = ""
    last_tool_name = ""
    last_cmd = ""
    last_step_type = ""
    last_step_status = ""
    sent_report_to_parent = False
    path_mentions: List[str] = []
    waiting_candidates: List[str] = []

    # Track invoke_subagent calls and match to subsequent "Created the following subagent" results
    pending_invocations: List[Dict[str, str]] = []
    spawned_children: Dict[str, Dict[str, str]] = {}
    recent_start_idx = max(0, len(steps) - 25)

    for step_pos, st in enumerate(steps):
        stype = str(st.get("type", "") or "")
        sstatus = str(st.get("status", "") or "")
        content = str(st.get("content", "") or "")
        created_ts = _parse_iso_ts(st.get("created_at"))
        if created_ts is not None and created_ts > last_ts:
            last_ts = created_ts
        last_step_type = stype
        last_step_status = sstatus
        is_recent_step = step_pos >= recent_start_idx

        # Capture parent sender from initial SYSTEM_MESSAGE (subagents start at step 0 with sender=<parent_id>)
        if (
            not parent_from_sys
            and step_pos <= 2
            and stype in ("SYSTEM_MESSAGE", "USER_INPUT")
            and "sender=" in content
        ):
            sm = _SYSTEM_SENDER_RE.search(content)
            if sm and sm.group(1) != conv_id:
                parent_from_sys = sm.group(1)

        # Capture role/task from initial prompt
        if not task_hint and stype in ("USER_INPUT", "SYSTEM_MESSAGE") and content:
            m_req = _USER_REQ_RE.search(content)
            snippet = m_req.group(1) if m_req else content
            if "content=" in snippet:
                snippet = snippet.split("content=", 1)[1]
            m_agent = _AGENT_ROLE_PREFIX_RE.search(snippet)
            if m_agent and not role_hint:
                role_hint = m_agent.group(1).strip()
            first_line = next((ln.strip() for ln in snippet.splitlines() if ln.strip()), "")
            task_hint = _trunc(first_line, 70)

        # Tool calls
        tcs = st.get("tool_calls") or []
        if isinstance(tcs, list):
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                tname = str(tc.get("name", "") or "")
                targs = tc.get("args") if isinstance(tc.get("args"), dict) else {}
                last_tool_name = tname
                if tname == "invoke_subagent":
                    pending_invocations.append(
                        {
                            "role": _unquote_arg(targs.get("Role", "")),
                            "prompt": _trunc(_unquote_arg(targs.get("Prompt", "")), 80),
                            "workspace": _unquote_arg(targs.get("Workspace", "")),
                        }
                    )
                    sent_report_to_parent = False
                elif tname in ("write_file", "edit_file"):
                    p = _unquote_arg(targs.get("Path", ""))
                    if p:
                        path_mentions.append(p)
                        last_concrete = f"{tname.split('_')[0]} {Path(p).name}"
                elif tname == "read_file":
                    p = _unquote_arg(targs.get("Path", ""))
                    if p:
                        path_mentions.append(p)
                elif tname == "run_command":
                    cmd = _unquote_arg(targs.get("CommandLine", ""))
                    summary = _unquote_arg(targs.get("toolSummary", ""))
                    if cmd:
                        last_cmd = cmd
                        path_mentions.append(cmd)
                        if is_recent_step:
                            waiting_candidates.extend(_extract_run_refs(cmd))
                            vm = _VM_REF_RE.search(cmd)
                            if vm:
                                waiting_candidates.append(vm.group(1))
                    if summary:
                        last_concrete = f"cmd: {summary}"
                    elif cmd:
                        last_concrete = f"cmd: {_trunc(cmd, 45)}"
                elif tname == "send_message":
                    msg = _unquote_arg(targs.get("Message", ""))
                    recip = _unquote_arg(targs.get("Recipient", ""))
                    if parent_from_sys and recip == parent_from_sys:
                        sent_report_to_parent = True
                    elif recip and recip != conv_id and step_pos >= len(steps) - 3:
                        # Subagent reporting back even if parent_from_sys is linked later from parent transcript
                        sent_report_to_parent = True
                    if msg:
                        last_concrete = f"msg: {_trunc(msg, 55)}"
                elif tname == "schedule":
                    pr = _unquote_arg(targs.get("Prompt", ""))
                    if pr and is_recent_step:
                        waiting_candidates.append(f"timer:{_trunc(pr, 30)}")

        # Tool output matching created subagents
        if stype == "GENERIC" and "Created the following subagent" in content:
            m_cid = _SUBAGENT_CREATED_RE.search(content)
            if m_cid:
                child_id = m_cid.group(1)
                if child_id != conv_id:
                    meta = pending_invocations.pop(0) if pending_invocations else {"role": "", "prompt": "", "workspace": ""}
                    spawned_children[child_id] = meta

        # Check recent command outputs for waiting cues / exit status
        if stype == "GENERIC" and content:
            if is_recent_step and ("running in the background" in content.lower() or "background task" in content.lower()):
                waiting_candidates.extend(_extract_run_refs(content) or _extract_run_refs(last_cmd))
            elif "Command exited with code" in content:
                m_ec = re.search(r"Command exited with code (\d+)", content)
                if m_ec and last_concrete.startswith("cmd:"):
                    ec = int(m_ec.group(1))
                    last_concrete = f"{last_concrete} (rc={ec})"

        # Latest planner text output
        if stype == "PLANNER_RESPONSE" and content.strip():
            first_meaningful = next(
                (ln.strip().lstrip("#*- ") for ln in content.splitlines() if ln.strip()),
                "",
            )
            if first_meaningful:
                last_concrete = _trunc(first_meaningful, 60)

    # Infer worktree by longest-prefix match across mentioned paths
    wt_label = "-"
    sorted_wts = sorted(worktrees, key=lambda w: len(w.get("path", "")), reverse=True)
    for mention in reversed(path_mentions[-25:]):
        for wt in sorted_wts:
            wpath = wt.get("path", "")
            if wpath and wpath in mention:
                br = wt.get("branch", "")
                wt_label = f"{wt.get('name', Path(wpath).name)}" + (f" ({br})" if br and br != "detached" else "")
                break
        if wt_label != "-":
            break
    if wt_label == "-":
        # Check for explicit worktree path pattern in mentions
        for mention in reversed(path_mentions[-15:]):
            m_wt = re.search(r"\.worktrees/([A-Za-z0-9._-]+)", mention)
            if m_wt:
                wt_label = m_wt.group(1)
                break

    age_s = max(0.0, now_ts - last_ts) if last_ts > 0 else None

    return {
        "agent_id": conv_id,
        "short_id": conv_id[:8],
        "parent_id": parent_from_sys,
        "parent_short": parent_from_sys[:8] if parent_from_sys else "-",
        "role": role_hint,
        "task": task_hint,
        "worktree": wt_label,
        "last_heartbeat_ts": last_ts,
        "last_heartbeat_utc": _iso_utc(datetime.datetime.fromtimestamp(last_ts, tz=datetime.timezone.utc)) if last_ts > 0 else "",
        "heartbeat_age_s": round(age_s, 1) if age_s is not None else None,
        "heartbeat_age": format_age(age_s),
        "last_concrete_output": last_concrete or "-",
        "last_tool": last_tool_name,
        "last_cmd": last_cmd,
        "last_step_type": last_step_type,
        "last_step_status": last_step_status,
        "sent_report_to_parent": sent_report_to_parent,
        "waiting_candidates": list(dict.fromkeys(waiting_candidates)),
        "spawned_children": spawned_children,
        "transcript_path": str(transcript_path),
    }


def collect_agents_view(
    *,
    brain_dir: Path = DEFAULT_BRAIN_DIR,
    repo_root: Path = REPO_ROOT,
    active_jobs: Sequence[Mapping[str, Any]] = (),
    active_processes: Optional[Sequence[Mapping[str, Any]]] = None,
    max_age_hours: Optional[float] = 48.0,
    include_all: bool = False,
    repo_only: bool = False,
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    """Collect View 1: Research Agents tree, worktrees, and active processes."""
    now = now_ts if now_ts is not None else time.time()
    worktrees = list_git_worktrees(repo_root)
    procs = list(active_processes) if active_processes is not None else list_active_lab_processes()

    raw_agents: Dict[str, Dict[str, Any]] = {}
    if brain_dir.is_dir():
        candidates: List[Tuple[float, str, Path]] = []
        for entry in brain_dir.iterdir():
            if not entry.is_dir():
                continue
            tp = entry / ".system_generated" / "logs" / "transcript.jsonl"
            if not tp.is_file():
                # Also accept direct transcript.jsonl in test fixtures
                tp_alt = entry / "transcript.jsonl"
                if tp_alt.is_file():
                    tp = tp_alt
                else:
                    continue
            try:
                mt = tp.stat().st_mtime
            except OSError:
                mt = 0.0
            candidates.append((mt, entry.name, tp))

        # Sort newest first and parse recent transcripts
        candidates.sort(key=lambda x: x[0], reverse=True)
        cutoff_s = (max_age_hours * 3600.0) if (max_age_hours is not None and not include_all) else None
        for mt, conv_id, tp in candidates:
            parsed = _parse_single_transcript(conv_id, tp, worktrees=worktrees, now_ts=now)
            # Check age using parsed timestamp (supports synthetic timestamps in tests!)
            age_s = parsed["heartbeat_age_s"]
            if cutoff_s is not None and age_s is not None and age_s > cutoff_s and len(raw_agents) >= 25:
                continue
            raw_agents[conv_id] = parsed

    # Second pass: link parent -> child via invoke_subagent metadata
    children_by_parent: Dict[str, List[str]] = collections.defaultdict(list)
    for pid, pdata in list(raw_agents.items()):
        for cid, meta in pdata.get("spawned_children", {}).items():
            if cid == pid:
                continue
            if cid in raw_agents:
                child = raw_agents[cid]
                child["parent_id"] = pid
                child["parent_short"] = pid[:8]
                if meta.get("role"):
                    child["role"] = meta["role"]
                if meta.get("prompt") and not child["task"]:
                    child["task"] = meta["prompt"]
                elif meta.get("role") and not child["task"]:
                    child["task"] = meta["role"]
                if meta.get("workspace") and child["worktree"] == "-":
                    child["worktree"] = meta["workspace"]
            if cid not in children_by_parent[pid]:
                children_by_parent[pid].append(cid)

    # Also register reverse links discovered from child SYSTEM_MESSAGE sender=
    for cid, cdata in raw_agents.items():
        pid = cdata.get("parent_id", "")
        if pid and pid != cid and cid not in children_by_parent[pid]:
            children_by_parent[pid].append(cid)

    # Apply max_age_hours filter while ALWAYS retaining linked parents/children of recent agents
    if max_age_hours is not None and not include_all:
        cutoff_s = max_age_hours * 3600.0
        keep_ids: Set[str] = set()
        for aid, adata in raw_agents.items():
            age_s = adata.get("heartbeat_age_s")
            if age_s is None or age_s <= cutoff_s:
                keep_ids.add(aid)
        # Keep parents & children of kept agents
        expanded = set(keep_ids)
        for aid in list(keep_ids):
            pid = raw_agents[aid].get("parent_id", "")
            if pid and pid in raw_agents:
                expanded.add(pid)
            for cid in children_by_parent.get(aid, []):
                if cid in raw_agents:
                    expanded.add(cid)
        raw_agents = {k: v for k, v in raw_agents.items() if k in expanded}

    # Optional --repo-only filter: keep sessions associated with repo_root worktrees + their linked tree
    if repo_only:
        wt_names = {w.get("name", "") for w in worktrees if w.get("name")}
        wt_names.add(repo_root.name)
        repo_ids: Set[str] = set()
        for aid, adata in raw_agents.items():
            wt = str(adata.get("worktree", "") or "")
            if any(wn and wn in wt for wn in wt_names):
                repo_ids.add(aid)
        expanded_repo = set(repo_ids)
        for aid in list(repo_ids):
            pid = raw_agents[aid].get("parent_id", "")
            if pid and pid in raw_agents:
                expanded_repo.add(pid)
            for cid in children_by_parent.get(aid, []):
                if cid in raw_agents:
                    expanded_repo.add(cid)
        raw_agents = {k: v for k, v in raw_agents.items() if k in expanded_repo}

    # Build active job/process lookup for `waiting_on`
    active_job_refs: Dict[str, str] = {}
    for j in active_jobs:
        rid = str(j.get("run_id", "") or "")
        if not rid:
            continue
        prog = f"{j.get('completed_unique', 0)}/{j.get('target_games', '?')}"
        status = str(j.get("status", "") or "")
        label = f"job:{rid} ({prog})" if status == "running" else f"run:{rid} ({prog})"
        active_job_refs[rid.lower()] = label
        for logp in j.get("log_files", []) or []:
            active_job_refs[Path(str(logp)).name.lower()] = label

    proc_refs: Dict[str, str] = {}
    for pr in procs:
        rr = str(pr.get("run_ref", "") or "")
        if rr:
            proc_refs[rr.lower()] = f"pid:{pr['pid']} {rr}"

    # Determine status & waiting_on for each agent
    for aid, adata in raw_agents.items():
        age_s = adata.get("heartbeat_age_s")
        is_subagent = bool(adata.get("parent_id"))
        is_done_subagent = is_subagent and bool(adata.get("sent_report_to_parent"))

        # 1. Check if waiting on active child subagents
        waiting_parts: List[str] = []
        active_kids = [
            cid[:8]
            for cid in children_by_parent.get(aid, [])
            if cid != aid
            and cid in raw_agents
            and not raw_agents[cid].get("sent_report_to_parent")
            and (raw_agents[cid].get("heartbeat_age_s") or 999999) < 1800
        ]
        if active_kids:
            waiting_parts.append(f"subagents:{','.join(active_kids)}")

        # 2. Check if waiting on a benchmark/job/VM/process (skip for completed subagents)
        matched_waiting: List[str] = []
        raw_waiting: List[str] = []
        if not is_done_subagent:
            for cand in adata.get("waiting_candidates", []):
                clow = cand.lower()
                if clow in proc_refs:
                    matched_waiting.append(proc_refs[clow])
                elif clow in active_job_refs:
                    matched_waiting.append(active_job_refs[clow])
                else:
                    # Substring match against active jobs
                    matched = False
                    for jkey, jlabel in active_job_refs.items():
                        if jkey in clow or clow in jkey:
                            matched_waiting.append(jlabel)
                            matched = True
                            break
                    if not matched and (
                        cand.startswith("civ5-")
                        or cand.endswith(".log")
                        or cand.startswith("gate0")
                        or cand.startswith("v21_vs_v22")
                        or cand.startswith("timer:")
                        or re.match(r"^\d{1,3}(?:\.\d{1,3}){3}$", cand)
                    ):
                        raw_waiting.append(cand)

        waiting_dedup = list(dict.fromkeys(waiting_parts + matched_waiting + raw_waiting))
        adata["waiting_on"] = ", ".join(waiting_dedup[:2]) if waiting_dedup else "-"

        # Status
        if is_done_subagent:
            status = "done"
        elif adata.get("last_step_status") == "RUNNING" or (age_s is not None and age_s <= 120):
            status = "waiting" if waiting_dedup and adata.get("last_step_status") != "RUNNING" else "active"
        elif waiting_dedup:
            status = "waiting"
        elif age_s is not None and age_s <= 1800:
            status = "idle"
        else:
            status = "stale"
        adata["status"] = status

        # Role / task combined display
        role = adata.get("role", "")
        task = adata.get("task", "")
        if role and task and role.lower() not in task.lower():
            adata["role_task"] = f"{role}: {task}"
        else:
            adata["role_task"] = role or task or "session"

    # Order agents as a tree: roots sorted by newest heartbeat (desc), followed by their children
    roots = [
        aid
        for aid, adata in raw_agents.items()
        if not adata.get("parent_id") or adata["parent_id"] not in raw_agents
    ]
    roots.sort(key=lambda aid: raw_agents[aid].get("last_heartbeat_ts", 0.0), reverse=True)

    ordered: List[Dict[str, Any]] = []
    visited: Set[str] = set()

    def _visit(aid: str, depth: int) -> None:
        if aid in visited or aid not in raw_agents:
            return
        visited.add(aid)
        row = dict(raw_agents[aid])
        row["depth"] = depth
        row.pop("spawned_children", None)
        row.pop("waiting_candidates", None)
        ordered.append(row)
        kids = [c for c in children_by_parent.get(aid, []) if c in raw_agents]
        kids.sort(key=lambda c: raw_agents[c].get("last_heartbeat_ts", 0.0), reverse=True)
        for c in kids:
            _visit(c, depth + 1)

    for r in roots:
        _visit(r, 0)
    for aid in sorted(raw_agents.keys()):
        _visit(aid, 0)

    return {
        "brain_dir": str(brain_dir),
        "n_agents": len(ordered),
        "n_active": sum(1 for a in ordered if a["status"] in ("active", "waiting")),
        "agents": ordered,
        "worktrees": worktrees,
        "active_processes": procs,
    }


# ============================================================================
# VIEW 2: EXPERIMENTS, WORKERS & LEDGER
# ============================================================================

def _infer_binary_label(row: Mapping[str, Any], source_path: Path, hash_to_bin: Mapping[str, str]) -> str:
    for key in ("binary", "binary_label", "engine_version", "binary_arm"):
        val = str(row.get(key, "") or "").strip()
        if val:
            return val
    bpath = str(row.get("binary_path", "") or "").lower()
    for tag in ("v22", "v21", "v20", "v19", "v18"):
        if tag in bpath:
            return tag
    ehash = str(row.get("engine_hash", row.get("binary_sha256", "")) or "").strip().lower()
    if ehash and ehash in hash_to_bin:
        return hash_to_bin[ehash]
    arm = str(row.get("arm", "") or "").strip()
    if arm:
        low_arm = arm.lower()
        for tag in ("v22", "v21", "v20", "v19"):
            if tag in low_arm:
                return tag
    # Inspect parent path parts
    for part in reversed(source_path.parts[:-1]):
        low = part.lower()
        if low in ("v21", "v22", "v20", "v19") or low.startswith("arm_v21") or low.startswith("arm_v22"):
            for tag in ("v22", "v21", "v20", "v19"):
                if tag in low:
                    return tag
    if arm:
        return arm
    ckpt = str(row.get("checkpoint", "") or "").strip()
    return ckpt or "default"


def _classify_eval_outcome(row: Mapping[str, Any]) -> Dict[str, Any]:
    rc = int(row.get("rc", 0) or 0)
    summary_valid = row.get("summary_valid", True)
    err_str = str(row.get("error", row.get("status", "")) or "").lower()
    is_timeout = bool(row.get("timeout", False)) or ("timeout" in err_str) or (rc == 124)
    valid = (rc == 0) and (summary_valid is not False) and not is_timeout

    official_ended = bool(row.get("official_ended", False))
    official_win = bool(row.get("official_win", False))
    vtype = str(row.get("victory_type", "") or "").upper()
    time_win = bool(row.get("time_win", official_win and ("TIME" in vtype)))
    non_time_win = bool(row.get("non_time_win", official_win and not time_win))
    rival_win = bool(row.get("rival_win", official_ended and not official_win))
    turn_cap_unfinished = bool(row.get("turn_cap", False)) or (valid and not official_ended)
    if turn_cap_unfinished:
        # Turn-cap / unfinished games are NEVER official wins
        official_win = False
        non_time_win = False
        time_win = False
        rival_win = False

    cp_leak_raw = row.get("cp_leak", 0)
    cp_leak = int(cp_leak_raw) if cp_leak_raw is not None else -1
    missing_audit = cp_leak < 0
    elapsed_s = float(row.get("elapsed_s", 0.0) or 0.0)
    return {
        "valid": valid,
        "rc": rc,
        "is_timeout": is_timeout,
        "official_ended": official_ended,
        "official_win": official_win,
        "non_time_win": non_time_win,
        "time_win": time_win,
        "turn_cap_unfinished": turn_cap_unfinished,
        "rival_loss": rival_win,
        "cp_leak": max(0, cp_leak),
        "missing_audit": missing_audit,
        "elapsed_s": elapsed_s,
    }


def _parse_log_telemetry(log_paths: Sequence[Path]) -> Dict[str, Any]:
    """Extract run_id, target_games, active workers, retries, timeouts, elapsed, cost from logs."""
    info: Dict[str, Any] = {
        "run_id": "",
        "target_games": None,
        "active_workers": set(),
        "retries": 0,
        "timeouts": 0,
        "estimated_cost_usd": None,
        "first_ts": None,
        "last_ts": None,
        "last_line": "",
        "completed_reported": None,
    }
    for lp in log_paths:
        if not lp.is_file():
            continue
        try:
            st = lp.stat()
            if info["last_ts"] is None or st.st_mtime > info["last_ts"]:
                info["last_ts"] = st.st_mtime
            if info["first_ts"] is None or st.st_ctime < info["first_ts"]:
                info["first_ts"] = st.st_ctime
            text = lp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        for raw_ln in text.splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            info["last_line"] = ln
            low = ln.lower()

            if not info["run_id"]:
                m_rid = re.search(r"\brun_id[=:\s]+([A-Za-z0-9_.-]+)", ln)
                if m_rid:
                    info["run_id"] = m_rid.group(1)

            m_tgt = re.search(r"(?:target(?:_games)?|planned(?:_games)?|total(?:_games)?)[=:\s]+(\d+)", low)
            if m_tgt:
                info["target_games"] = int(m_tgt.group(1))
            m_prog = re.search(r"\b(\d+)\s*/\s*(\d+)\s*(?:games?|done|complete)", low)
            if m_prog:
                info["completed_reported"] = int(m_prog.group(1))
                if info["target_games"] is None:
                    info["target_games"] = int(m_prog.group(2))

            m_vm = re.search(r"\[fleet\]\s+([a-z0-9-]+)\s+\([^)]+\)\s+(?:ready|running|started)", low)
            if m_vm:
                info["active_workers"].add(m_vm.group(1))
            m_stop = re.search(r"\[fleet\]\s+(?:stopping|stopped)\s+([a-z0-9-]+)", low)
            if m_stop:
                info["active_workers"].discard(m_stop.group(1))

            if any(tok in low for tok in ("retry", "retrying", "re-running", "preempted", "spot stockout")):
                info["retries"] += 1
            if any(tok in low for tok in ("timeout", "timed out", "rc=124")):
                info["timeouts"] += 1

            m_cost = re.search(r"(?:cost_usd|compute_usd|est_usd)[=:\s]+\$?([0-9]+(?:\.[0-9]+)?)", low)
            if m_cost:
                info["estimated_cost_usd"] = float(m_cost.group(1))

    info["active_workers"] = sorted(info["active_workers"])
    return info


def _discover_run_groups(runs_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Group `eval_games.jsonl`, logs, manifests, and `cf_summary.json` under `runs_dir`."""
    groups: Dict[str, Dict[str, Any]] = {}
    cf_studies: List[Dict[str, Any]] = []

    if not runs_dir.is_dir():
        return {"jobs": groups, "cf_studies": cf_studies}

    def _ensure(key: str, root: Path) -> Dict[str, Any]:
        if key not in groups:
            groups[key] = {
                "key": key,
                "root_dir": root,
                "eval_files": [],
                "log_files": [],
                "meta_files": [],
            }
        return groups[key]

    # Top-level gate0*.log files directly under runs_dir
    for p in sorted(runs_dir.glob("*.log")):
        stem = p.stem
        key = stem
        if stem.startswith("gate0"):
            # Associate with v21_vs_v22_funnel if that dir exists, else own group
            if (runs_dir / "v21_vs_v22_funnel").is_dir():
                key = "v21_vs_v22_funnel"
                g = _ensure(key, runs_dir / "v21_vs_v22_funnel")
            else:
                g = _ensure(key, runs_dir)
        else:
            g = _ensure(key, runs_dir)
        g["log_files"].append(p)

    # Walk subdirectories up to depth 4
    for p in sorted(runs_dir.rglob("*")):
        if not p.is_file():
            continue
        try:
            rel = p.relative_to(runs_dir)
        except ValueError:
            continue
        if len(rel.parts) < 2:
            continue
        top = rel.parts[0]
        if top.startswith("."):
            continue
        low = p.name.lower()
        top_dir = runs_dir / top
        if low == "eval_games.jsonl":
            _ensure(top, top_dir)["eval_files"].append(p)
        elif low.endswith(".log") and ("gate0" in low or "funnel" in low or "eval" in low or "phase" in low or "run" in low):
            _ensure(top, top_dir)["log_files"].append(p)
        elif low in ("funnel_plan.json", "funnel_report.json", "job_meta.json", "run_meta.json", "manifest.json"):
            _ensure(top, top_dir)["meta_files"].append(p)
        elif low == "cf_summary.json":
            try:
                data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
                if isinstance(data, dict):
                    arms = data.get("arms") if isinstance(data.get("arms"), dict) else {}
                    cp_leak = sum(int(a.get("cp_leak_total", 0) or 0) for a in arms.values() if isinstance(a, dict))
                    total_branches = sum(
                        int(a.get("total_paired_branches", 0) or 0) for a in arms.values() if isinstance(a, dict)
                    )
                    cf_studies.append(
                        {
                            "experiment": str(data.get("experiment", top)),
                            "path": str(p),
                            "n_arms": len(arms),
                            "total_paired_branches": total_branches,
                            "cp_leak_total": cp_leak,
                            "best_arm": max(
                                arms.items(),
                                key=lambda kv: float(kv[1].get("mean_delta_win_rate", -999.0))
                                if isinstance(kv[1], dict)
                                else -999.0,
                            )[0]
                            if arms
                            else "-",
                            "best_delta_win_rate": max(
                                (float(a.get("mean_delta_win_rate", 0.0)) for a in arms.values() if isinstance(a, dict)),
                                default=None,
                            ),
                            "mtime": p.stat().st_mtime,
                        }
                    )
            except Exception:
                pass

    return {"jobs": groups, "cf_studies": cf_studies}


def _aggregate_job(
    key: str,
    spec: Mapping[str, Any],
    *,
    active_processes: Sequence[Mapping[str, Any]],
    now_ts: float,
) -> Dict[str, Any]:
    eval_files: List[Path] = list(spec.get("eval_files", []))
    log_files: List[Path] = list(spec.get("log_files", []))
    meta_files: List[Path] = list(spec.get("meta_files", []))

    run_id = key
    target_games: Optional[int] = None
    hash_to_bin: Dict[str, str] = {}
    meta_cost_usd: Optional[float] = None
    meta_elapsed_s: Optional[float] = None
    meta_workers: Optional[int] = None

    for mf in meta_files:
        try:
            md = json.loads(mf.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        if not isinstance(md, dict):
            continue
        if md.get("run_id"):
            run_id = str(md["run_id"])
        for tk in ("target_games", "total_games", "planned_games", "n_target"):
            if md.get(tk) is not None:
                target_games = int(md[tk])
        integ = md.get("integrity") if isinstance(md.get("integrity"), dict) else md
        for bk, label in (("v21_binary_sha256", "v21"), ("v22_binary_sha256", "v22")):
            hv = str(integ.get(bk, "") or "").strip().lower()
            if hv:
                hash_to_bin[hv] = label
        if md.get("compute_usd") is not None:
            meta_cost_usd = float(md["compute_usd"])
        elif md.get("estimated_cost_usd") is not None:
            meta_cost_usd = float(md["estimated_cost_usd"])
        if md.get("elapsed_s") is not None:
            meta_elapsed_s = float(md["elapsed_s"])
        if md.get("active_workers") is not None:
            try:
                meta_workers = int(md["active_workers"])
            except (TypeError, ValueError):
                pass

    log_info = _parse_log_telemetry(log_files)
    if log_info["run_id"] and run_id == key:
        run_id = log_info["run_id"]
    if target_games is None and log_info["target_games"] is not None:
        target_games = int(log_info["target_games"])

    # Ingest eval_games.jsonl with strict deduplication on (binary, difficulty, map, seed, seat)
    unique_valid: Dict[Tuple[str, str, str, int, int], Dict[str, Any]] = {}
    seen_attempts: Dict[Tuple[str, str, str, int, int], int] = collections.Counter()
    row_retries = 0
    row_timeouts = 0
    row_failures = 0
    total_cpu_elapsed_s = 0.0
    latest_mtime = log_info["last_ts"] or 0.0
    earliest_ctime = log_info["first_ts"]

    for ef in eval_files:
        try:
            st = ef.stat()
            if st.st_mtime > latest_mtime:
                latest_mtime = st.st_mtime
            if earliest_ctime is None or st.st_ctime < earliest_ctime:
                earliest_ctime = st.st_ctime
        except OSError:
            pass
        for row in _read_jsonl(ef):
            if row.get("run_id") and run_id == key:
                run_id = str(row["run_id"])
            if target_games is None and row.get("target_games") is not None:
                target_games = int(row["target_games"])
            b_label = _infer_binary_label(row, ef, hash_to_bin)
            diff = normalize_difficulty(row.get("difficulty", "unknown"))
            mp = str(row.get("map", "unknown") or "unknown").strip()
            seed = int(row.get("seed", 0) or 0)
            seat = int(row.get("seat", 0) or 0)
            ukey = (b_label, diff, mp, seed, seat)

            seen_attempts[ukey] += 1
            if seen_attempts[ukey] > 1:
                row_retries += 1
            if row.get("retries"):
                row_retries += int(row["retries"])

            out = _classify_eval_outcome(row)
            total_cpu_elapsed_s += max(0.0, out["elapsed_s"])
            if out["is_timeout"]:
                row_timeouts += 1
            elif not out["valid"]:
                row_failures += 1
            if out["valid"]:
                unique_valid[ukey] = {
                    "binary": b_label,
                    "difficulty": diff,
                    "map": mp,
                    "seed": seed,
                    "seat": seat,
                    **out,
                }

    # Build binary x difficulty breakdown
    breakdown_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for rec in unique_valid.values():
        bkey = (rec["binary"], rec["difficulty"])
        if bkey not in breakdown_map:
            breakdown_map[bkey] = {
                "binary": rec["binary"],
                "difficulty": rec["difficulty"],
                "completed": 0,
                "official_non_time_wins": 0,
                "official_time_wins": 0,
                "official_total_wins": 0,
                "turn_cap_unfinished": 0,
                "rival_losses": 0,
                "cp_leak": 0,
                "missing_audit": 0,
            }
        b = breakdown_map[bkey]
        b["completed"] += 1
        if rec["non_time_win"]:
            b["official_non_time_wins"] += 1
        if rec["time_win"]:
            b["official_time_wins"] += 1
        if rec["official_win"]:
            b["official_total_wins"] += 1
        if rec["turn_cap_unfinished"]:
            b["turn_cap_unfinished"] += 1
        if rec["rival_loss"]:
            b["rival_losses"] += 1
        b["cp_leak"] += rec["cp_leak"]
        if rec["missing_audit"]:
            b["missing_audit"] += 1

    diff_order = {d: i for i, d in enumerate(CANONICAL_DIFFICULTIES)}
    breakdown = sorted(
        breakdown_map.values(),
        key=lambda x: (x["binary"], diff_order.get(x["difficulty"], 99), x["difficulty"]),
    )

    completed_unique = len(unique_valid)
    if completed_unique == 0 and log_info["completed_reported"] is not None:
        completed_unique = int(log_info["completed_reported"])

    # Infer canonical Gate 0 target=72 if funnel name matches and no explicit target
    low_key = f"{key} {run_id}".lower()
    if target_games is None:
        if "v21_vs_v22" in low_key or "gate0" in low_key:
            target_games = 72
        else:
            target_games = completed_unique if completed_unique > 0 else 0

    total_non_time = sum(b["official_non_time_wins"] for b in breakdown)
    total_time_wins = sum(b["official_time_wins"] for b in breakdown)
    total_turn_cap = sum(b["turn_cap_unfinished"] for b in breakdown)
    total_rival_losses = sum(b["rival_losses"] for b in breakdown)
    total_cp_leak = sum(b["cp_leak"] for b in breakdown)
    total_missing_audit = sum(b["missing_audit"] for b in breakdown)

    retries = row_retries + int(log_info["retries"])
    timeouts = row_timeouts + int(log_info["timeouts"])

    # Detect active workers from logs + local processes
    proc_matches = [
        p
        for p in active_processes
        if (key.lower() in p.get("command", "").lower() or run_id.lower() in p.get("command", "").lower())
    ]
    worker_names = list(log_info["active_workers"])
    active_workers_count = meta_workers if meta_workers is not None else max(len(worker_names), len(proc_matches))

    # Elapsed wall time & estimated cost
    if meta_elapsed_s is not None:
        elapsed_s = meta_elapsed_s
    elif earliest_ctime is not None and latest_mtime >= earliest_ctime and (latest_mtime - earliest_ctime) > 1.0:
        elapsed_s = latest_mtime - earliest_ctime
    else:
        elapsed_s = total_cpu_elapsed_s / max(1, active_workers_count or 1)

    if meta_cost_usd is not None:
        est_cost_usd = meta_cost_usd
    elif log_info["estimated_cost_usd"] is not None:
        est_cost_usd = float(log_info["estimated_cost_usd"])
    else:
        # Estimate from CPU-seconds on Spot vCPUs (conservative floor from wall time if workers > 0)
        cpu_hours = total_cpu_elapsed_s / 3600.0
        est_cost_usd = round(cpu_hours * SPOT_VCPU_USD_PER_HOUR, 4)

    age_since_update_s = (now_ts - latest_mtime) if latest_mtime > 0 else None
    is_recent = age_since_update_s is not None and age_since_update_s <= 600
    if active_workers_count > 0 or (target_games and completed_unique < target_games and is_recent):
        status = "running"
    elif target_games and completed_unique >= target_games and completed_unique > 0:
        status = "completed"
    elif target_games and completed_unique < target_games:
        status = "stalled" if (age_since_update_s is not None and age_since_update_s > 900) else "partial"
    else:
        status = "idle"

    return {
        "run_id": run_id,
        "group_key": key,
        "root_dir": str(spec.get("root_dir", "")),
        "status": status,
        "completed_unique": completed_unique,
        "target_games": target_games,
        "official_non_time_wins": total_non_time,
        "official_time_wins": total_time_wins,
        "turn_cap_unfinished": total_turn_cap,
        "rival_losses": total_rival_losses,
        "cp_leak": total_cp_leak,
        "missing_audit": total_missing_audit,
        "active_workers": active_workers_count,
        "worker_names": worker_names,
        "retries": retries,
        "timeouts": timeouts,
        "failures": row_failures,
        "elapsed_s": round(elapsed_s, 1),
        "elapsed_display": format_duration(elapsed_s),
        "estimated_cost_usd": round(est_cost_usd, 4),
        "last_update_age_s": round(age_since_update_s, 1) if age_since_update_s is not None else None,
        "last_update_age": format_age(age_since_update_s),
        "breakdown": breakdown,
        "log_files": [str(p) for p in log_files],
        "eval_files": [str(p) for p in eval_files],
        "last_log_line": _trunc(log_info["last_line"], 90),
    }


def collect_gcp_workers(
    *,
    with_gcp: bool = False,
    project: str = DEFAULT_GCP_PROJECT,
    cache_path: Optional[Path] = None,
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    """Query live GCP worker VMs via `gcloud` (if `--with-gcp`) or read cached snapshot."""
    now = now_ts if now_ts is not None else time.time()
    out: Dict[str, Any] = {
        "source": "disabled",
        "project": project,
        "fetched_at_utc": "",
        "cache_age": "n/a",
        "running_count": 0,
        "total_count": 0,
        "estimated_hourly_usd": 0.0,
        "instances": [],
        "error": "",
    }

    if not with_gcp:
        if cache_path is not None and cache_path.is_file():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8", errors="replace"))
                if isinstance(cached, dict):
                    ts = float(cached.get("fetched_ts", 0.0) or 0.0)
                    cached["source"] = "cache"
                    cached["cache_age"] = format_age(now - ts) if ts > 0 else "n/a"
                    return cached
            except Exception:
                pass
        return out

    cmd = [
        "gcloud",
        "compute",
        "instances",
        "list",
        f"--project={project}",
        "--format=json",
    ]
    account = os.environ.get("CIV5_GCP_ACCOUNT", "").strip()
    if account:
        cmd.append(f"--account={account}")

    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if r.returncode != 0:
            out["source"] = "error"
            out["error"] = _trunc(r.stderr or r.stdout or f"gcloud exit {r.returncode}", 120)
            return out
        raw = json.loads(r.stdout or "[]")
        instances: List[Dict[str, Any]] = []
        hourly = 0.0
        for item in raw if isinstance(raw, list) else []:
            name = str(item.get("name", ""))
            zone = str(item.get("zone", "")).rsplit("/", 1)[-1]
            mtype = str(item.get("machineType", "")).rsplit("/", 1)[-1]
            status = str(item.get("status", ""))
            sched = item.get("scheduling") if isinstance(item.get("scheduling"), dict) else {}
            prov = str(sched.get("provisioningModel", "STANDARD"))
            ip = ""
            nis = item.get("networkInterfaces") or []
            if nis and isinstance(nis, list):
                acs = nis[0].get("accessConfigs") or []
                if acs and isinstance(acs, list):
                    ip = str(acs[0].get("natIP", "") or "")
            rate = MACHINE_HOURLY_SPOT_USD.get(mtype, 0.25)
            if prov != "SPOT":
                rate *= 2.5
            if status == "RUNNING":
                hourly += rate
            instances.append(
                {
                    "name": name,
                    "zone": zone,
                    "machine_type": mtype,
                    "provisioning": prov,
                    "status": status,
                    "nat_ip": ip,
                    "est_hourly_usd": round(rate, 3),
                }
            )
        out = {
            "source": "live",
            "project": project,
            "fetched_ts": now,
            "fetched_at_utc": _iso_utc(datetime.datetime.fromtimestamp(now, tz=datetime.timezone.utc)),
            "cache_age": "0s",
            "running_count": sum(1 for i in instances if i["status"] == "RUNNING"),
            "total_count": len(instances),
            "estimated_hourly_usd": round(hourly, 3),
            "instances": instances,
            "error": "",
        }
        if cache_path is not None and cache_path.parent.is_dir():
            try:
                cache_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
            except OSError:
                pass
        return out
    except Exception as exc:
        out["source"] = "error"
        out["error"] = _trunc(str(exc), 120)
        return out


def collect_ledger_view(ledger_path: Path) -> Dict[str, Any]:
    """Load and summarize `lab_velocity_ledger.jsonl` (reusing `fc_lab_ledger.py`)."""
    empty_diff = {
        d: {
            "n_games": 0,
            "official_non_time_wins": 0,
            "official_time_wins": 0,
            "official_total_wins": 0,
            "unfinished_t360": 0,
            "cp_leak": 0,
        }
        for d in CANONICAL_DIFFICULTIES
    }
    if not ledger_path.is_file():
        return {
            "path": str(ledger_path),
            "exists": False,
            "n_waves": 0,
            "confirmed_improvements": 0,
            "minutes_per_confirmed_improvement_display": NA_NO_CONFIRMED,
            "usd_per_confirmed_improvement_display": NA_NO_CONFIRMED,
            "rolling_minutes_per_confirmed_display": NA_NO_CONFIRMED,
            "rolling_usd_per_confirmed_display": NA_NO_CONFIRMED,
            "total_wall_minutes": 0.0,
            "total_compute_usd": 0.0,
            "total_cp_leak": 0,
            "latest_wave_id": None,
            "latest_candidate": None,
            "latest_confirmed_wave_id": None,
            "latest_confirmed_candidate": None,
            "latest_wins_by_difficulty": empty_diff,
            "king": empty_diff["King"],
            "deity": empty_diff["Deity"],
        }

    if lab_ledger is not None:
        records = lab_ledger.load_ledger(ledger_path, strict=False)
        summary = lab_ledger.compute_ledger_summary(records)
        cum = summary["cumulative"]
        rol = summary["rolling"]
        wins_map = (
            summary["latest_confirmed_wins_by_difficulty"]
            if summary["latest_confirmed_wins_by_difficulty"] is not None
            else summary["latest_wave_wins_by_difficulty"]
        )
        return {
            "path": str(ledger_path),
            "exists": True,
            "n_waves": cum["n_waves"],
            "confirmed_improvements": cum["confirmed_improvements"],
            "minutes_per_confirmed_improvement": cum["minutes_per_confirmed_improvement"],
            "usd_per_confirmed_improvement": cum["usd_per_confirmed_improvement"],
            "minutes_per_confirmed_improvement_display": cum["minutes_per_confirmed_improvement_display"],
            "usd_per_confirmed_improvement_display": cum["usd_per_confirmed_improvement_display"],
            "rolling_minutes_per_confirmed_display": rol["minutes_per_confirmed_improvement_display"],
            "rolling_usd_per_confirmed_display": rol["usd_per_confirmed_improvement_display"],
            "total_wall_minutes": cum["total_wall_minutes"],
            "total_compute_usd": cum["total_compute_usd"],
            "total_cp_leak": cum["total_cp_leak"],
            "latest_wave_id": summary["latest_wave_id"],
            "latest_candidate": summary["latest_candidate"],
            "latest_confirmed_wave_id": summary["latest_confirmed_wave_id"],
            "latest_confirmed_candidate": summary["latest_confirmed_candidate"],
            "latest_wins_by_difficulty": wins_map,
            "king": wins_map.get("King", empty_diff["King"]),
            "deity": wins_map.get("Deity", empty_diff["Deity"]),
            "integrity_warnings": summary.get("integrity_warnings", []),
        }

    # Minimal standalone fallback if fc_lab_ledger is absent
    rows = _read_jsonl(ledger_path)
    total_wall = sum(float(r.get("wall_minutes", 0.0) or 0.0) for r in rows)
    total_usd = sum(float(r.get("compute_usd", 0.0) or 0.0) for r in rows)
    confirmed = sum(1 for r in rows if bool(r.get("confirmed_improvement")))
    latest = rows[-1] if rows else {}
    wins_raw = latest.get("unassisted_official_wins") if isinstance(latest.get("unassisted_official_wins"), dict) else {}
    return {
        "path": str(ledger_path),
        "exists": True,
        "n_waves": len(rows),
        "confirmed_improvements": confirmed,
        "minutes_per_confirmed_improvement_display": f"{total_wall / confirmed:.2f} min" if confirmed else NA_NO_CONFIRMED,
        "usd_per_confirmed_improvement_display": f"${total_usd / confirmed:.4f}" if confirmed else NA_NO_CONFIRMED,
        "rolling_minutes_per_confirmed_display": NA_NO_CONFIRMED,
        "rolling_usd_per_confirmed_display": NA_NO_CONFIRMED,
        "total_wall_minutes": round(total_wall, 4),
        "total_compute_usd": round(total_usd, 6),
        "total_cp_leak": sum(int(r.get("total_cp_leak", 0) or 0) for r in rows),
        "latest_wave_id": latest.get("wave_id"),
        "latest_candidate": latest.get("candidate"),
        "latest_confirmed_wave_id": None,
        "latest_confirmed_candidate": None,
        "latest_wins_by_difficulty": wins_raw or empty_diff,
        "king": wins_raw.get("King", empty_diff["King"]),
        "deity": wins_raw.get("Deity", empty_diff["Deity"]),
    }


def collect_jobs_view(
    *,
    runs_dir: Path,
    ledger_path: Optional[Path] = None,
    with_gcp: bool = False,
    gcp_project: str = DEFAULT_GCP_PROJECT,
    active_processes: Optional[Sequence[Mapping[str, Any]]] = None,
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    """Collect View 2: Experiments, Workers, CF studies, GCP fleet, and Wave Ledger."""
    now = now_ts if now_ts is not None else time.time()
    procs = list(active_processes) if active_processes is not None else list_active_lab_processes()
    discovered = _discover_run_groups(runs_dir)

    jobs: List[Dict[str, Any]] = []
    for key, spec in discovered["jobs"].items():
        jobs.append(_aggregate_job(key, spec, active_processes=procs, now_ts=now))

    # Sort running jobs first, then newest update
    status_rank = {"running": 0, "stalled": 1, "partial": 2, "completed": 3, "idle": 4}
    jobs.sort(
        key=lambda j: (
            status_rank.get(j["status"], 9),
            j["last_update_age_s"] if j["last_update_age_s"] is not None else 1e12,
            j["run_id"],
        )
    )

    cf_studies = sorted(discovered["cf_studies"], key=lambda x: x.get("mtime", 0.0), reverse=True)
    eff_ledger = ledger_path or (runs_dir / "lab_velocity_ledger.jsonl")
    ledger = collect_ledger_view(eff_ledger)
    gcp = collect_gcp_workers(
        with_gcp=with_gcp,
        project=gcp_project,
        cache_path=runs_dir / ".gcp_instances_cache.json",
        now_ts=now,
    )

    return {
        "runs_dir": str(runs_dir),
        "n_jobs": len(jobs),
        "jobs": jobs,
        "cf_studies": cf_studies,
        "ledger": ledger,
        "gcp": gcp,
    }


# ============================================================================
# VIEW 3: IN-GAME DECISIONS (`lab inspect` + `--acceptance-emergency`)
# ============================================================================

class CivDbResolver:
    """Optional read-only SQLite resolver for Civ5 `equal.db` item/unit/building/project names."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path: Optional[Path] = None
        self.tables: Dict[str, Dict[int, Tuple[str, str]]] = {}
        self._lang_map: Dict[str, str] = {}
        if db_path is not None and db_path.is_file():
            self.db_path = db_path
            self._load(db_path)

    def _load(self, db_path: Path) -> None:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            cur = conn.cursor()
            existing = {
                r[0]
                for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            if "Language_en_US" in existing:
                try:
                    for tag, txt in cur.execute("SELECT Tag, Text FROM Language_en_US").fetchall():
                        if tag and txt:
                            self._lang_map[str(tag)] = str(txt)
                except sqlite3.Error:
                    pass

            for table in ("Units", "Buildings", "Projects", "Processes", "Technologies", "Policies", "PolicyBranchTypes", "Beliefs"):
                if table not in existing:
                    continue
                cols = {r[1] for r in cur.execute(f"PRAGMA table_info({table})").fetchall()}
                if "ID" not in cols or "Type" not in cols:
                    continue
                has_desc = "Description" in cols
                sql = f"SELECT ID, Type, Description FROM {table}" if has_desc else f"SELECT ID, Type, NULL FROM {table}"
                mapping: Dict[int, Tuple[str, str]] = {}
                for row in cur.execute(sql).fetchall():
                    iid = int(row[0])
                    itype = str(row[1] or "")
                    desc = str(row[2] or "") if row[2] is not None else ""
                    pretty = self._prettify(itype, desc)
                    mapping[iid] = (pretty, itype)
                self.tables[table] = mapping
        finally:
            conn.close()

    def _prettify(self, itype: str, desc: str) -> str:
        if desc and desc in self._lang_map:
            return self._lang_map[desc]
        if desc and not desc.startswith("TXT_KEY_"):
            return desc
        cleaned = re.sub(
            r"^(?:UNIT|BUILDING|PROJECT|PROCESS|TECH|POLICY|POLICY_BRANCH|BELIEF)_",
            "",
            itype,
        )
        words = cleaned.replace("_", " ").title()
        # Preserve Civ5 acronyms like SS
        words = re.sub(r"\bSs\b", "SS", words)
        return words or itype

    def resolve(
        self,
        *,
        sub_id: int,
        verb_id: int = -1,
        item_id: int = -1,
        order_type: Optional[int] = None,
    ) -> Dict[str, Any]:
        table = ""
        fallback_kind = "Item"
        if sub_id == 1:  # SUB_CITY_PRODUCTION
            ot = order_type
            if ot is None and 4 <= verb_id <= 7:
                ot = verb_id - 4
            if ot == 0:
                table, fallback_kind = "Units", "Unit"
            elif ot == 1:
                table, fallback_kind = "Buildings", "Building"
            elif ot == 2:
                table, fallback_kind = "Projects", "Project"
            elif ot == 3:
                table, fallback_kind = "Processes", "Process"
        elif sub_id == 0:
            table, fallback_kind = "Technologies", "Tech"
        elif sub_id == 3:
            if verb_id == 13:
                table, fallback_kind = "Units", "Unit"
            elif verb_id == 14:
                table, fallback_kind = "Buildings", "Building"
        elif sub_id == 6:
            table = "PolicyBranchTypes" if verb_id == 24 else "Policies"
            fallback_kind = "Policy"
        elif sub_id == 7:
            table, fallback_kind = "Beliefs", "Belief"

        if table and table in self.tables and item_id in self.tables[table]:
            pretty, raw_type = self.tables[table][item_id]
            return {
                "resolved": True,
                "name": pretty,
                "type": raw_type,
                "table": table,
                "id": item_id,
                "display": f"{pretty} ({raw_type}, id={item_id})",
            }
        if item_id >= 0:
            return {
                "resolved": False,
                "name": f"{fallback_kind} #{item_id}",
                "type": "",
                "table": table,
                "id": item_id,
                "display": f"{fallback_kind} #{item_id}",
            }
        return {
            "resolved": False,
            "name": "-",
            "type": "",
            "table": table,
            "id": item_id,
            "display": "-",
        }


def read_fct1_decisions(
    path: Path,
    *,
    seat: Optional[int] = 0,
    turn: Optional[int] = None,
    sub_id: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Zero-torch streaming `.fct1` / `.fct1.gz` decision reader returning rich per-decision records."""
    if not path.is_file():
        return []
    raw = gzip.open(path, "rb").read() if str(path).lower().endswith(".gz") else path.read_bytes()
    n_bytes = len(raw)
    if n_bytes < _FCT1_HDR.size:
        return []

    magic, ver, dw, dc, fdtype, _res = _FCT1_HDR.unpack_from(raw, 0)
    if magic != _FCT1_MAGIC or ver != _FCT1_VERSION:
        return []
    is_fp16 = int(fdtype) == 1
    f_dt = np.dtype("<f2") if is_fp16 else np.dtype("<f4")
    f_sz = 2 if is_fp16 else 4
    dw = int(dw) if int(dw) > 0 else 24
    dc = int(dc) if int(dc) > 0 else 16

    pos = _FCT1_HDR.size
    out: List[Dict[str, Any]] = []
    decision_seq = 0

    while pos + 4 <= n_bytes:
        (ft,) = _FCT1_FTYPE.unpack_from(raw, pos)
        pos += 4
        if ft == 1:
            if pos + _FCT1_WMETA.size + 64 + 64 + 256 + 1024 > n_bytes:
                break
            _weid, _t, _s_id, _mw, _mh, _wx, _n_act, has_mp, _pad = _FCT1_WMETA.unpack_from(raw, pos)
            pos += _FCT1_WMETA.size
            mask_u8 = np.frombuffer(raw, dtype=np.uint8, count=64, offset=pos + 64)
            n_active = int(np.count_nonzero(mask_u8 != 0))
            pos += 64 + 64 + 256 + 1024
            feat_bytes = n_active * dw * f_sz
            extra = ((64 + 10) * f_sz) if has_mp else 0
            if pos + feat_bytes + extra > n_bytes:
                break
            pos += feat_bytes + extra
        elif ft == 2:
            if pos + _FCT1_DMETA.size + 16 * f_sz > n_bytes:
                break
            d_turn, s_id, sid, _ist, _orig, k_cands, weid, q0, r0, ch, _pad, log_prob, value = (
                _FCT1_DMETA.unpack_from(raw, pos)
            )
            pos += _FCT1_DMETA.size + 16 * f_sz
            k = int(k_cands)
            cands_bytes = k * (1 + 1 + 4 + dc * f_sz)
            if pos + cands_bytes > n_bytes:
                break
            c_verb = np.frombuffer(raw, dtype=np.uint8, count=k, offset=pos).astype(np.int64)
            c_rel = np.frombuffer(raw, dtype="<i2", count=k * 2, offset=pos + k + k).reshape(k, 2) if k > 0 else np.zeros((0, 2), dtype="<i2")
            c_feat = (
                np.frombuffer(raw, dtype=f_dt, count=k * dc, offset=pos + k + k + k * 4)
                .astype(np.float32)
                .reshape(k, dc)
                if k > 0
                else np.zeros((0, dc), dtype=np.float32)
            )
            pos += cands_bytes

            keep = True
            if seat is not None and int(s_id) != int(seat):
                keep = False
            if turn is not None and int(d_turn) != int(turn):
                keep = False
            if sub_id is not None and int(sid) != int(sub_id):
                keep = False

            if keep:
                cands_list: List[Dict[str, Any]] = []
                for idx in range(k):
                    v = int(c_verb[idx])
                    fv = c_feat[idx]
                    cands_list.append(
                        {
                            "idx": idx,
                            "verb": v,
                            "verb_name": verb_name(int(sid), v),
                            "rel_qr": [int(c_rel[idx, 0]), int(c_rel[idx, 1])],
                            "feat": [round(float(x), 4) for x in fv[:16]],
                            "key_features": _summarize_cand_features(int(sid), v, fv),
                            "selected": (idx == int(ch)),
                        }
                    )
                chosen = cands_list[int(ch)] if 0 <= int(ch) < len(cands_list) else None
                out.append(
                    {
                        "seq": decision_seq,
                        "source": str(path),
                        "turn": int(d_turn),
                        "seat": int(s_id),
                        "sub_id": int(sid),
                        "sub_name": SUBSYSTEM_NAMES.get(int(sid), f"SUB_{sid}"),
                        "world_id": int(weid),
                        "actor_qr": [int(q0), int(r0)],
                        "shown_k": k,
                        "legal_k": k,
                        "chosen_idx": int(ch),
                        "chosen": chosen,
                        "log_prob": round(float(log_prob), 4) if math.isfinite(float(log_prob)) else None,
                        "value": round(float(value), 4) if math.isfinite(float(value)) else None,
                        "candidates": cands_list,
                    }
                )
            decision_seq += 1
        elif ft == 3:
            pos += 16
        else:
            break
    return out


def _summarize_cand_features(sub_id: int, verb_id: int, fv: np.ndarray) -> str:
    """Compact human-readable summary of key candidate feature channels."""
    tags: List[str] = []
    if len(fv) >= 16:
        if sub_id == 1:  # SUB_CITY_PRODUCTION
            if float(fv[12]) > 0.75:
                tags.append("SPACE/APOLLO" if verb_id == 6 else "SPACE/SS_PART")
            if float(fv[8]) > 0.5:
                tags.append("f8=econ/bldg")
            if float(fv[9]) > 0.5:
                tags.append("f9=mil/def")
            tags.append(f"f0={float(fv[0]):.2f}")
            if abs(float(fv[1])) > 1e-4:
                tags.append(f"f1={float(fv[1]):.2f}")
        elif sub_id == 2:
            if float(fv[13]) > 0.5:
                tags.append("STAFF_SCIENTIST")
            tags.append(f"f0={float(fv[0]):.2f}")
        elif sub_id == 4:
            if float(fv[8]) > 0.5:
                tags.append("LETHAL_KILL")
            if float(fv[9]) > 0.5:
                tags.append("PRIORITY/SIEGE")
            if float(fv[11]) > 0.5:
                tags.append("EMBARKED")
        elif sub_id == 8:
            if verb_id == 35 or float(fv[13]) > 0.5:
                tags.append("RELOCATE")
            tags.append(f"f0={float(fv[0]):.2f}")
        elif sub_id == 14:
            if float(fv[12]) > 0.75:
                tags.append("SPACE_FLAG")
            tags.append(f"f0={float(fv[0]):.2f},f2={float(fv[2]):.2f}")
        else:
            nz = [(i, float(fv[i])) for i in range(min(len(fv), 16)) if abs(float(fv[i])) > 1e-4]
            tags = [f"f{i}={v:.2f}" for i, v in nz[:4]]
    return ", ".join(tags) if tags else "-"


def _discover_replay_artifacts(game_path: Path) -> Dict[str, Any]:
    """Locate `.fct1`/`.fct1.gz`, `override_trace.jsonl`, `audit.json`, `summary.csv`, `eval_games.jsonl`."""
    fct1s: List[Path] = []
    override_files: List[Path] = []
    audit_files: List[Path] = []
    summary_csvs: List[Path] = []
    eval_jsonls: List[Path] = []

    if game_path.is_file():
        low = game_path.name.lower()
        if low.endswith(".fct1") or low.endswith(".fct1.gz"):
            fct1s.append(game_path)
            base_dir = game_path.parent
        else:
            base_dir = game_path.parent
    else:
        base_dir = game_path

    if base_dir.is_dir():
        for p in sorted(base_dir.rglob("*")):
            if not p.is_file():
                continue
            low = p.name.lower()
            if (low.endswith(".fct1") or low.endswith(".fct1.gz")) and p not in fct1s:
                fct1s.append(p)
            elif low.endswith(".jsonl"):
                if "eval_games" in low:
                    eval_jsonls.append(p)
                else:
                    override_files.append(p)
            elif low.endswith(".json") and "audit" in low:
                audit_files.append(p)
            elif low == "summary.csv":
                summary_csvs.append(p)

    return {
        "base_dir": base_dir,
        "fct1_files": fct1s,
        "override_files": override_files,
        "audit_files": audit_files,
        "summary_csvs": summary_csvs,
        "eval_jsonls": eval_jsonls,
    }


def _parse_audit_ownership(audit_files: Sequence[Path], eval_rows: Sequence[Mapping[str, Any]], *, turn: Optional[int] = None) -> Dict[str, Any]:
    """Extract controller ownership (`neural_orders`, `cp_leak`, `unhandled`, `ownership_pct`)."""
    out: Dict[str, Any] = {
        "source": "none",
        "neural_orders": None,
        "cp_leak": None,
        "unhandled": None,
        "ownership_pct": None,
        "turn_ownership": None,
        "by_subsystem": {},
    }
    for af in audit_files:
        try:
            data = json.loads(af.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        totals = data.get("totals") if isinstance(data.get("totals"), dict) else {}
        neural = totals.get("orders_neural", data.get("neural_orders", data.get("orders_neural")))
        leak = totals.get("orders_cp_leak", data.get("cp_leak", data.get("cp_leaks")))
        unh = totals.get("unhandled_events", data.get("unhandled"))
        pct = data.get("neural_ownership_pct", totals.get("neural_ownership_pct", data.get("ownership_pct")))
        if pct is None and neural is not None and leak is not None:
            denom = int(neural) + int(leak)
            pct = (100.0 * int(neural) / denom) if denom > 0 else 100.0
        out["source"] = str(af)
        out["neural_orders"] = int(neural) if neural is not None else None
        out["cp_leak"] = int(leak) if leak is not None else None
        out["unhandled"] = int(unh) if unh is not None else None
        out["ownership_pct"] = round(float(pct), 4) if pct is not None else None
        if isinstance(data.get("subsystems"), dict):
            out["by_subsystem"] = data["subsystems"]
        if turn is not None and isinstance(data.get("turns"), list):
            for tr in data["turns"]:
                if isinstance(tr, dict) and int(tr.get("turn", -1)) == int(turn):
                    out["turn_ownership"] = tr
                    break
        return out

    # Fallback to eval_games.jsonl if no audit.json
    if eval_rows:
        r = eval_rows[0]
        out["source"] = "eval_games.jsonl"
        out["cp_leak"] = int(r["cp_leak"]) if r.get("cp_leak") is not None else None
        out["unhandled"] = int(r["unhandled"]) if r.get("unhandled") is not None else None
        out["ownership_pct"] = float(r["neural_ownership_pct"]) if r.get("neural_ownership_pct") is not None else None
    return out


def _parse_summary_csv_turn(summary_csvs: Sequence[Path], *, turn: Optional[int], seat: int) -> Optional[Dict[str, Any]]:
    if turn is None:
        return None
    for sc in summary_csvs:
        try:
            with sc.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                reader = csv.DictReader(fh)
                best: Optional[Dict[str, Any]] = None
                for row in reader:
                    t_raw = row.get("turn", row.get("Turn"))
                    s_raw = row.get("player", row.get("seat", row.get("Player", row.get("Seat", "0"))))
                    if t_raw is None:
                        continue
                    try:
                        t_i = int(float(t_raw))
                        s_i = int(float(s_raw))
                    except ValueError:
                        continue
                    if s_i != seat:
                        continue
                    if t_i == turn:
                        return {k: v for k, v in row.items() if k is not None}
                    if t_i < turn:
                        best = {k: v for k, v in row.items() if k is not None}
                if best is not None:
                    best["_nearest_prior"] = True
                    return best
        except OSError:
            continue
    return None


def _derive_city_queue_before_after(
    event: Mapping[str, Any],
    all_overrides: Sequence[Mapping[str, Any]],
    all_fct1_prod: Sequence[Mapping[str, Any]],
    resolver: CivDbResolver,
) -> Dict[str, Any]:
    """Derive city production queue before & after an event from `state_delta` + consecutive turn traces."""
    turn = int(event.get("turn", -1))
    seat = int(event.get("seat", 0))
    sd = event.get("state_delta") if isinstance(event.get("state_delta"), Mapping) else {}
    city_id = sd.get("city_id", event.get("city_id"))
    kept_existing = bool(sd.get("kept_existing_build", False))
    executed = bool(event.get("executed", True))

    def _fmt_item_from_spec(spec: Any, default_ot: Optional[int] = None) -> str:
        if spec is None:
            return ""
        if isinstance(spec, str):
            return spec
        if isinstance(spec, Mapping):
            if spec.get("name"):
                return str(spec["name"])
            ot = spec.get("order_type", default_ot)
            iid = spec.get("item_id", spec.get("id", spec.get("requested_id", -1)))
            verb = int(spec.get("verb", spec.get("requested_verb", -1)) or -1)
            res = resolver.resolve(
                sub_id=1,
                verb_id=verb,
                item_id=int(iid) if iid is not None else -1,
                order_type=int(ot) if ot is not None else None,
            )
            return res["display"]
        return str(spec)

    queue_before = ""
    before_source = ""
    queue_after = ""
    after_source = ""

    # 1. Explicit fields in state_delta
    if "queue_before" in sd and sd["queue_before"] is not None:
        qb = sd["queue_before"]
        queue_before = ", ".join(_fmt_item_from_spec(x) for x in qb) if isinstance(qb, list) else _fmt_item_from_spec(qb)
        before_source = "state_delta.queue_before"
    elif "existing_build" in sd and sd["existing_build"] is not None:
        queue_before = _fmt_item_from_spec(sd["existing_build"])
        before_source = "state_delta.existing_build"
    elif "existing_item_id" in sd:
        res = resolver.resolve(
            sub_id=1,
            item_id=int(sd["existing_item_id"]),
            order_type=int(sd["existing_order_type"]) if sd.get("existing_order_type") is not None else None,
        )
        queue_before = res["display"]
        before_source = "state_delta.existing_item_id"

    if "queue_after" in sd and sd["queue_after"] is not None:
        qa = sd["queue_after"]
        queue_after = ", ".join(_fmt_item_from_spec(x) for x in qa) if isinstance(qa, list) else _fmt_item_from_spec(qa)
        after_source = "state_delta.queue_after"
    elif "after_build" in sd and sd["after_build"] is not None:
        queue_after = _fmt_item_from_spec(sd["after_build"])
        after_source = "state_delta.after_build"
    elif "new_item_id" in sd:
        res = resolver.resolve(
            sub_id=1,
            item_id=int(sd["new_item_id"]),
            order_type=int(sd["new_order_type"]) if sd.get("new_order_type") is not None else None,
        )
        queue_after = res["display"]
        after_source = "state_delta.new_item_id"

    # 2. Infer queue_before from most recent prior executed SUB_CITY_PRODUCTION trace for same city_id
    if not queue_before:
        prior_matches: List[Mapping[str, Any]] = []
        for ov in all_overrides:
            if normalize_sub_id(ov.get("sub_id", ov.get("subsystem", -1))) != 1:
                continue
            if int(ov.get("seat", 0)) != seat:
                continue
            ov_t = int(ov.get("turn", -1))
            if ov_t >= turn:
                continue
            ov_sd = ov.get("state_delta") if isinstance(ov.get("state_delta"), Mapping) else {}
            ov_cid = ov_sd.get("city_id", ov.get("city_id"))
            if city_id is not None and ov_cid is not None and int(ov_cid) != int(city_id):
                continue
            if bool(ov.get("executed", False)):
                prior_matches.append(ov)
        if prior_matches:
            prior_matches.sort(key=lambda x: int(x.get("turn", -1)))
            prev = prior_matches[-1]
            prev_sd = prev.get("state_delta") if isinstance(prev.get("state_delta"), Mapping) else {}
            prev_verb = int(prev.get("requested_verb", -1) or -1)
            prev_id = int(prev.get("requested_id", -1) if prev.get("requested_id") is not None else -1)
            prev_ot = prev_sd.get("order_type")
            res = resolver.resolve(
                sub_id=1,
                verb_id=prev_verb,
                item_id=prev_id,
                order_type=int(prev_ot) if prev_ot is not None else None,
            )
            queue_before = f"{res['display']} (queued T{prev.get('turn')})"
            before_source = f"prior_trace:T{prev.get('turn')}"

    # 3. Fallback to prior turn .fct1 decision if still unknown
    if not queue_before and all_fct1_prod:
        prior_fct1 = [d for d in all_fct1_prod if int(d.get("turn", -1)) < turn]
        if prior_fct1:
            last_d = prior_fct1[-1]
            ch = last_d.get("chosen") or {}
            queue_before = f"prior T{last_d['turn']} FCT1 pick: {ch.get('verb_name', 'UNKNOWN')} ({ch.get('key_features', '-')})"
            before_source = f"prior_fct1:T{last_d['turn']}"

    # 4. Derive queue_after
    req_verb = int(event.get("requested_verb", -1) or -1)
    req_id = int(event.get("requested_id", -1) if event.get("requested_id") is not None else -1)
    req_ot = sd.get("order_type")
    req_res = resolver.resolve(
        sub_id=1,
        verb_id=req_verb,
        item_id=req_id,
        order_type=int(req_ot) if req_ot is not None else None,
    )

    if not queue_after:
        if not executed and kept_existing:
            if queue_before:
                queue_after = f"{queue_before} [unchanged; kept_existing_build=true]"
            else:
                queue_after = "existing build kept unchanged (kept_existing_build=true)"
            after_source = "kept_existing_build"
        elif executed:
            queue_after = f"{req_res['display']} (queued T{turn})"
            after_source = "executed_request"
        else:
            # Look for a next-turn trace for the same city
            next_matches = [
                ov
                for ov in all_overrides
                if normalize_sub_id(ov.get("sub_id", -1)) == 1
                and int(ov.get("seat", 0)) == seat
                and int(ov.get("turn", -1)) > turn
                and (
                    city_id is None
                    or (
                        isinstance(ov.get("state_delta"), Mapping)
                        and ov["state_delta"].get("city_id") == city_id
                    )
                )
            ]
            if next_matches:
                next_matches.sort(key=lambda x: int(x.get("turn", 999999)))
                nxt = next_matches[0]
                nxt_sd = nxt.get("state_delta") if isinstance(nxt.get("state_delta"), Mapping) else {}
                nxt_res = resolver.resolve(
                    sub_id=1,
                    verb_id=int(nxt.get("requested_verb", -1) or -1),
                    item_id=int(nxt.get("requested_id", -1) if nxt.get("requested_id") is not None else -1),
                    order_type=int(nxt_sd["order_type"]) if nxt_sd.get("order_type") is not None else None,
                )
                queue_after = f"next trace T{nxt.get('turn')}: {nxt_res['display']}"
                after_source = f"next_trace:T{nxt.get('turn')}"
            else:
                queue_after = "unchanged (request not executed)"
                after_source = "not_executed"

    if not queue_before:
        queue_before = f"existing build in city_id={city_id} (prior turn not in trace)" if city_id is not None else "unknown (no prior trace)"
        before_source = "inferred_unavailable"

    return {
        "city_id": city_id,
        "kept_existing_build": kept_existing,
        "queue_before": queue_before,
        "before_source": before_source,
        "queue_after": queue_after,
        "after_source": after_source,
    }


def _load_replay_bundle(game_path: Path, *, seat: int = 0) -> Dict[str, Any]:
    arts = _discover_replay_artifacts(game_path)
    override_traces: List[Dict[str, Any]] = []
    eval_games: List[Dict[str, Any]] = []

    for jp in arts["override_files"] + arts["eval_jsonls"]:
        rows = _read_jsonl(jp)
        if fnl is not None:
            eg, ov, _fe, _p1, _p2 = fnl.partition_jsonl_rows(rows)
            eval_games.extend(eg)
            override_traces.extend(ov)
        else:
            for r in rows:
                if "overridden_by" in r or "override_reason" in r or "requested_verb" in r:
                    override_traces.append(r)
                elif "cp_leak" in r or "official_win" in r:
                    eval_games.append(r)

    all_fct1: List[Dict[str, Any]] = []
    for fp in arts["fct1_files"]:
        all_fct1.extend(read_fct1_decisions(fp, seat=seat))

    return {
        "path": str(game_path),
        "artifacts": arts,
        "override_traces": override_traces,
        "eval_games": eval_games,
        "fct1_decisions": all_fct1,
    }


def inspect_game_turn(
    game_path: Path,
    *,
    turn: Optional[int] = None,
    seat: int = 0,
    sub_filter: Optional[Any] = None,
    compare_path: Optional[Path] = None,
    db_path: Optional[Path] = None,
    acceptance_emergency: bool = False,
    emergency_index: int = 0,
) -> Dict[str, Any]:
    """Collect View 3: In-Game Decisions + optional `--acceptance-emergency` + `--compare`."""
    eff_db = db_path if db_path is not None else (DEFAULT_DB_PATH if DEFAULT_DB_PATH.is_file() else None)
    resolver = CivDbResolver(eff_db)

    bundle = _load_replay_bundle(game_path, seat=seat)
    sub_id_filter: Optional[int] = None
    if sub_filter is not None and str(sub_filter).strip() != "":
        sub_id_filter = normalize_sub_id(sub_filter)

    overrides = bundle["override_traces"]
    fct1_all = bundle["fct1_decisions"]
    fct1_prod_all = [d for d in fct1_all if int(d.get("sub_id", -1)) == 1]

    emergency_section: Optional[Dict[str, Any]] = None
    target_turn = turn
    target_seat = seat

    if acceptance_emergency:
        em_events = [
            ov
            for ov in overrides
            if "emergencyinterrupt" in f"{ov.get('overridden_by', '')} {ov.get('override_reason', '')}".lower()
        ]
        if not em_events:
            return {
                "ok": False,
                "error": f"No EmergencyInterruptFilter event found in {game_path}",
                "game_path": str(game_path),
                "total_override_traces": len(overrides),
                "emergency_events_found": 0,
            }
        if emergency_index < 0 or emergency_index >= len(em_events):
            return {
                "ok": False,
                "error": f"--index {emergency_index} out of range (found {len(em_events)} EmergencyInterruptFilter events)",
                "game_path": str(game_path),
                "emergency_events_found": len(em_events),
            }
        ev = em_events[emergency_index]
        target_turn = int(ev.get("turn", 0))
        target_seat = int(ev.get("seat", seat))
        sub_id_filter = normalize_sub_id(ev.get("sub_id", 1))
        sd = ev.get("state_delta") if isinstance(ev.get("state_delta"), Mapping) else {}
        req_verb = int(ev.get("requested_verb", -1) or -1)
        req_id = int(ev.get("requested_id", -1) if ev.get("requested_id") is not None else -1)
        order_type = int(sd["order_type"]) if sd.get("order_type") is not None else (req_verb - 4 if 4 <= req_verb <= 7 else None)
        item_info = resolver.resolve(
            sub_id=sub_id_filter,
            verb_id=req_verb,
            item_id=req_id,
            order_type=order_type,
        )
        queue_info = _derive_city_queue_before_after(ev, overrides, fct1_prod_all, resolver)

        executed = bool(ev.get("executed", False))
        overridden_by = str(ev.get("overridden_by", "") or "")
        override_reason = str(ev.get("override_reason", "") or "")
        if executed:
            verdict = "EXECUTED"
        elif queue_info["kept_existing_build"]:
            verdict = "REJECTED / DISCARDED (kept existing build)"
        else:
            verdict = "REJECTED / OVERRIDDEN"

        # Side-by-side comparison with --compare (e.g. v21)
        v21_comp: Optional[Dict[str, Any]] = None
        if compare_path is not None:
            cmp_bundle = _load_replay_bundle(compare_path, seat=target_seat)
            cmp_ownership = _parse_audit_ownership(
                cmp_bundle["artifacts"]["audit_files"],
                cmp_bundle["eval_games"],
                turn=target_turn,
            )
            cmp_overrides_t = [
                ov
                for ov in cmp_bundle["override_traces"]
                if int(ov.get("turn", -1)) == target_turn
                and int(ov.get("seat", 0)) == target_seat
                and normalize_sub_id(ov.get("sub_id", -1)) == sub_id_filter
            ]
            # Prefer exact city_id match if present
            city_id = queue_info["city_id"]
            if city_id is not None:
                city_ov = [
                    ov
                    for ov in cmp_overrides_t
                    if isinstance(ov.get("state_delta"), Mapping)
                    and ov["state_delta"].get("city_id") == city_id
                ]
                if city_ov:
                    cmp_overrides_t = city_ov

            cmp_fct1_t = [
                d
                for d in cmp_bundle["fct1_decisions"]
                if int(d.get("turn", -1)) == target_turn and int(d.get("sub_id", -1)) == sub_id_filter
            ]
            cmp_ev_summary: Dict[str, Any] = {
                "compare_path": str(compare_path),
                "turn": target_turn,
                "seat": target_seat,
                "city_id": city_id,
                "ownership": cmp_ownership,
                "matching_override_traces": len(cmp_overrides_t),
                "matching_fct1_decisions": len(cmp_fct1_t),
                "fct1_chosen": cmp_fct1_t[0]["chosen"] if cmp_fct1_t else None,
            }
            if cmp_overrides_t:
                cev = cmp_overrides_t[0]
                csd = cev.get("state_delta") if isinstance(cev.get("state_delta"), Mapping) else {}
                c_verb = int(cev.get("requested_verb", -1) or -1)
                c_id = int(cev.get("requested_id", -1) if cev.get("requested_id") is not None else -1)
                c_ot = int(csd["order_type"]) if csd.get("order_type") is not None else (c_verb - 4 if 4 <= c_verb <= 7 else None)
                c_item = resolver.resolve(sub_id=sub_id_filter, verb_id=c_verb, item_id=c_id, order_type=c_ot)
                c_queue = _derive_city_queue_before_after(
                    cev,
                    cmp_bundle["override_traces"],
                    [d for d in cmp_bundle["fct1_decisions"] if int(d.get("sub_id", -1)) == 1],
                    resolver,
                )
                cmp_ev_summary.update(
                    {
                        "requested_verb": c_verb,
                        "requested_verb_name": verb_name(sub_id_filter, c_verb),
                        "requested_id": c_id,
                        "requested_item": c_item,
                        "executed": bool(cev.get("executed", False)),
                        "audit_accepted": cev.get("audit_accepted"),
                        "overridden_by": str(cev.get("overridden_by", "") or ""),
                        "override_reason": str(cev.get("override_reason", "") or ""),
                        "queue_before": c_queue["queue_before"],
                        "queue_after": c_queue["queue_after"],
                        "state_delta": dict(csd),
                    }
                )
            else:
                cmp_ev_summary.update(
                    {
                        "executed": None,
                        "overridden_by": "",
                        "override_reason": "no_override_trace_at_turn",
                        "note": "No override trace at this turn/city in compare replay (either executed cleanly or binary had no override tracer).",
                    }
                )
            v21_comp = cmp_ev_summary

        emergency_section = {
            "event_index": emergency_index,
            "total_emergency_events": len(em_events),
            "turn": target_turn,
            "seat": target_seat,
            "sub_id": sub_id_filter,
            "sub_name": SUBSYSTEM_NAMES.get(sub_id_filter, f"SUB_{sub_id_filter}"),
            "q1_arm_d_request": {
                "requested_verb": req_verb,
                "requested_verb_name": verb_name(sub_id_filter, req_verb),
                "order_type": order_type,
                "order_type_name": ORDER_TYPE_NAMES.get(order_type, f"ORDER_{order_type}") if order_type is not None else "n/a",
                "requested_id": req_id,
                "item": item_info,
            },
            "q2_city_queue_before_after": queue_info,
            "q3_engine_action_and_why": {
                "verdict": verdict,
                "executed": executed,
                "audit_accepted": ev.get("audit_accepted"),
                "overridden_by": overridden_by,
                "override_reason": override_reason,
                "state_delta": dict(sd),
            },
            "q4_v21_comparison": v21_comp,
        }

    # If turn is still None, pick the first turn with an override or first FCT1 turn
    if target_turn is None:
        if overrides:
            target_turn = int(overrides[0].get("turn", 0))
        elif fct1_all:
            target_turn = int(fct1_all[0].get("turn", 0))

    ownership = _parse_audit_ownership(
        bundle["artifacts"]["audit_files"],
        bundle["eval_games"],
        turn=target_turn,
    )
    turn_snapshot = _parse_summary_csv_turn(
        bundle["artifacts"]["summary_csvs"],
        turn=target_turn,
        seat=target_seat,
    )

    # Filter decisions & overrides for target (turn, seat, sub)
    turn_decisions: List[Dict[str, Any]] = []
    for d in fct1_all:
        if target_turn is not None and int(d["turn"]) != int(target_turn):
            continue
        if int(d["seat"]) != int(target_seat):
            continue
        if sub_id_filter is not None and int(d["sub_id"]) != int(sub_id_filter):
            continue
        turn_decisions.append(d)

    turn_overrides: List[Dict[str, Any]] = []
    for ov in overrides:
        if target_turn is not None and int(ov.get("turn", -1)) != int(target_turn):
            continue
        if int(ov.get("seat", 0)) != int(target_seat):
            continue
        ov_sub = normalize_sub_id(ov.get("sub_id", ov.get("subsystem", -1)))
        if sub_id_filter is not None and ov_sub != int(sub_id_filter):
            continue
        sd = ov.get("state_delta") if isinstance(ov.get("state_delta"), Mapping) else {}
        req_verb = int(ov.get("requested_verb", -1) or -1)
        req_id = int(ov.get("requested_id", -1) if ov.get("requested_id") is not None else -1)
        ot = int(sd["order_type"]) if sd.get("order_type") is not None else (req_verb - 4 if ov_sub == 1 and 4 <= req_verb <= 7 else None)
        item = resolver.resolve(sub_id=ov_sub, verb_id=req_verb, item_id=req_id, order_type=ot)
        rec_out = {
            "turn": int(ov.get("turn", -1)),
            "seat": int(ov.get("seat", 0)),
            "sub_id": ov_sub,
            "sub_name": SUBSYSTEM_NAMES.get(ov_sub, f"SUB_{ov_sub}"),
            "requested_verb": req_verb,
            "requested_verb_name": verb_name(ov_sub, req_verb),
            "requested_id": req_id,
            "item": item,
            "executed": bool(ov.get("executed", True)),
            "audit_accepted": ov.get("audit_accepted"),
            "overridden_by": str(ov.get("overridden_by", "") or ""),
            "override_reason": str(ov.get("override_reason", "") or ""),
            "state_delta": dict(sd),
        }
        if ov_sub == 1:
            rec_out["queue"] = _derive_city_queue_before_after(ov, overrides, fct1_prod_all, resolver)
        turn_overrides.append(rec_out)

    # Also build general compare summary if --compare was given without --acceptance-emergency
    compare_view: Optional[Dict[str, Any]] = None
    if compare_path is not None and not acceptance_emergency:
        compare_view = inspect_game_turn(
            compare_path,
            turn=target_turn,
            seat=target_seat,
            sub_filter=sub_filter,
            compare_path=None,
            db_path=eff_db,
            acceptance_emergency=False,
        )

    return {
        "ok": True,
        "game_path": str(game_path),
        "db_path": str(eff_db) if eff_db is not None else "",
        "turn": target_turn,
        "seat": target_seat,
        "sub_filter": SUBSYSTEM_NAMES.get(sub_id_filter, str(sub_id_filter)) if sub_id_filter is not None else "ALL",
        "ownership": ownership,
        "turn_snapshot": turn_snapshot,
        "decisions": turn_decisions,
        "override_traces": turn_overrides,
        "totals": {
            "fct1_decisions_in_game": len(fct1_all),
            "fct1_decisions_at_turn": len(turn_decisions),
            "override_traces_in_game": len(overrides),
            "override_traces_at_turn": len(turn_overrides),
        },
        "acceptance_emergency": emergency_section,
        "compare": compare_view,
    }


# ============================================================================
# Remote SSH Snapshot Fetcher (`--remote`)
# ============================================================================

def fetch_remote_snapshot(
    *,
    remote: str,
    ssh_key: str,
    subcommand: str,
    remote_dir: Optional[str] = None,
    with_gcp: bool = False,
    brain_dir: Optional[str] = None,
    runs_dir: Optional[str] = None,
    max_age_hours: Optional[float] = None,
    include_all_agents: bool = False,
    timeout_s: int = 25,
) -> Dict[str, Any]:
    """Run remote `fc_lab_status.py <subcommand> --once --json` over SSH and parse JSON."""
    key_expanded = os.path.expanduser(ssh_key)
    extra_args: List[str] = [subcommand, "--once", "--json"]
    if with_gcp:
        extra_args.append("--with-gcp")
    if brain_dir:
        extra_args.extend(["--brain-dir", brain_dir])
    if runs_dir:
        extra_args.extend(["--runs-dir", runs_dir])
    if max_age_hours is not None:
        extra_args.extend(["--max-age-hours", str(max_age_hours)])
    if include_all_agents:
        extra_args.append("--all-agents")
    quoted_args = " ".join(shlex.quote(a) for a in extra_args)

    if remote_dir:
        probe_dirs = [remote_dir]
    else:
        probe_dirs = ["$HOME/civ", "$HOME/civ5-work/civ", "$HOME/civ5-work", "$HOME/civ5"]
    probe_snippet = " ".join(f'"{d}"' for d in probe_dirs)

    remote_script = (
        f"SCRIPT=''; "
        f"for d in {probe_snippet}; do "
        f"  if [ -f \"$d/scripts/fc_lab_status.py\" ]; then SCRIPT=\"$d/scripts/fc_lab_status.py\"; REPO=\"$d\"; break; fi; "
        f"done; "
        f"if [ -z \"$SCRIPT\" ]; then echo '{{\"error\":\"fc_lab_status.py not found on remote\"}}' >&2; exit 2; fi; "
        f"PY=''; "
        f"if [ -x \"$REPO/.venv/bin/python3\" ]; then PY=\"$REPO/.venv/bin/python3\"; "
        f"elif command -v python3.12 >/dev/null 2>&1; then PY=\"$(command -v python3.12)\"; "
        f"else PY=python3; fi; "
        f"\"$PY\" \"$SCRIPT\" {quoted_args}"
    )

    ssh_cmd = [
        "ssh",
        "-n",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ConnectTimeout=10",
    ]
    if key_expanded and Path(key_expanded).is_file():
        ssh_cmd.extend(["-i", key_expanded])
    ssh_cmd.extend([remote, remote_script])

    proc = subprocess.run(ssh_cmd, capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"ssh exit {proc.returncode}").strip()
        raise RuntimeError(f"Remote telemetry fetch failed ({remote}): {err}")
    data = json.loads(proc.stdout)
    if isinstance(data, dict):
        data["remote_source"] = remote
    return data


# ============================================================================
# Terminal Renderers (Views 1, 2, 3)
# ============================================================================

def render_agents_section(agents_view: Mapping[str, Any], ansi: _Ansi) -> List[str]:
    lines: List[str] = []
    hdr = f"VIEW 1 — RESEARCH AGENTS ({agents_view.get('n_active', 0)} active / {agents_view.get('n_agents', 0)} shown)"
    lines.append(ansi.bold(ansi.cyan(hdr)))
    agents = agents_view.get("agents") or []
    if not agents:
        lines.append(ansi.dim(f"  No agent transcripts found in {agents_view.get('brain_dir', '')}"))
    else:
        rows: List[List[str]] = []
        for a in agents:
            depth = int(a.get("depth", 0) or 0)
            prefix = ("  " * max(0, depth - 1) + "└─ ") if depth > 0 else ""
            rows.append(
                [
                    prefix + str(a.get("short_id", "")),
                    str(a.get("parent_short", "-")),
                    str(a.get("status", "")).upper(),
                    _trunc(str(a.get("role_task", "")), 34),
                    _trunc(str(a.get("worktree", "-")), 20),
                    str(a.get("heartbeat_age", "n/a")),
                    _trunc(str(a.get("waiting_on", "-")), 26),
                    _trunc(str(a.get("last_concrete_output", "-")), 38),
                ]
            )
        tbl = _render_table(
            ["AGENT", "PARENT", "STATE", "ROLE / TASK", "WORKTREE", "HB AGE", "WAITING ON", "LAST CONCRETE OUTPUT"],
            rows,
            right_align={5},
        )
        lines.extend("  " + ln for ln in tbl)

    wts = agents_view.get("worktrees") or []
    procs = agents_view.get("active_processes") or []
    wt_summary = ", ".join(f"{w.get('name')}({w.get('branch', '?')})" for w in wts[:6]) or "none"
    lines.append(ansi.dim(f"  Worktrees ({len(wts)}): {wt_summary}"))
    if procs:
        lines.append(ansi.yellow(f"  Active local lab processes ({len(procs)}):"))
        for pr in procs[:5]:
            lines.append(f"    pid={pr['pid']} [{pr['etime']}] {pr['command']}")
    return lines


def render_jobs_section(jobs_view: Mapping[str, Any], ansi: _Ansi) -> List[str]:
    lines: List[str] = []
    lines.append(ansi.bold(ansi.cyan(f"VIEW 2 — EXPERIMENTS, WORKERS & WAVE LEDGER ({jobs_view.get('n_jobs', 0)} runs)")))

    # Wave ledger North-Star bar right on main screen
    led = jobs_view.get("ledger") or {}
    king = led.get("king") or {}
    deity = led.get("deity") or {}
    lines.append(
        "  "
        + ansi.bold("Wave Ledger:")
        + f" waves={led.get('n_waves', 0)} confirmed={led.get('confirmed_improvements', 0)}"
        + f" | min/imp={led.get('minutes_per_confirmed_improvement_display', NA_NO_CONFIRMED)}"
        + f" | $/imp={led.get('usd_per_confirmed_improvement_display', NA_NO_CONFIRMED)}"
        + f" | total_cp_leak={led.get('total_cp_leak', 0)}"
    )
    lines.append(
        "  "
        + ansi.bold("Fresh-Map Official Wins:")
        + f" King NonTime={king.get('official_non_time_wins', 0)}/{king.get('n_games', 0)}"
        + f" Time={king.get('official_time_wins', 0)} TurnCap={king.get('unfinished_t360', 0)} leak={king.get('cp_leak', 0)}"
        + f"  ||  Deity NonTime={deity.get('official_non_time_wins', 0)}/{deity.get('n_games', 0)}"
        + f" Time={deity.get('official_time_wins', 0)} TurnCap={deity.get('unfinished_t360', 0)} leak={deity.get('cp_leak', 0)}"
    )
    if led.get("latest_wave_id"):
        lines.append(
            ansi.dim(
                f"  Latest wave: {led['latest_wave_id']} ({led.get('latest_candidate', '-')})"
                + (
                    f" | Latest confirmed: {led['latest_confirmed_wave_id']} ({led.get('latest_confirmed_candidate', '-')})"
                    if led.get("latest_confirmed_wave_id")
                    else " | 0 confirmed improvements yet"
                )
            )
        )

    jobs = jobs_view.get("jobs") or []
    if not jobs:
        lines.append(ansi.dim(f"  No experiment runs found in {jobs_view.get('runs_dir', '')}"))
    else:
        lines.append("")
        summary_rows: List[List[str]] = []
        for j in jobs:
            tgt = j.get("target_games", 0)
            prog = f"{j.get('completed_unique', 0)}/{tgt}" if tgt else str(j.get("completed_unique", 0))
            summary_rows.append(
                [
                    _trunc(str(j.get("run_id", "")), 26),
                    str(j.get("status", "")).upper(),
                    prog,
                    str(j.get("official_non_time_wins", 0)),
                    str(j.get("official_time_wins", 0)),
                    str(j.get("turn_cap_unfinished", 0)),
                    str(j.get("cp_leak", 0)),
                    str(j.get("active_workers", 0)),
                    str(j.get("retries", 0)),
                    str(j.get("timeouts", 0)),
                    str(j.get("elapsed_display", "n/a")),
                    f"${float(j.get('estimated_cost_usd', 0.0)):.3f}",
                ]
            )
        tbl = _render_table(
            ["RUN ID", "STATE", "DONE/N", "NON-TIME", "TIME-WIN", "TURN-CAP", "LEAK", "WKRS", "RETRY", "T/O", "ELAPSED", "EST $"],
            summary_rows,
            right_align={2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
        )
        lines.extend("  " + ln for ln in tbl)

        # Binary x Difficulty breakdown for runs with eval games
        bd_rows: List[List[str]] = []
        for j in jobs:
            for b in j.get("breakdown") or []:
                bd_rows.append(
                    [
                        _trunc(str(j.get("run_id", "")), 22),
                        str(b.get("binary", "")),
                        str(b.get("difficulty", "")),
                        str(b.get("completed", 0)),
                        str(b.get("official_non_time_wins", 0)),
                        str(b.get("official_time_wins", 0)),
                        str(b.get("turn_cap_unfinished", 0)),
                        str(b.get("rival_losses", 0)),
                        str(b.get("cp_leak", 0)),
                    ]
                )
        if bd_rows:
            lines.append("")
            lines.append("  " + ansi.bold("Breakdown by Binary x Difficulty (Official Non-Time vs Official Time vs Turn-Cap):"))
            bd_tbl = _render_table(
                ["RUN ID", "BINARY", "DIFFICULTY", "DONE", "NON-TIME WIN", "TIME WIN", "TURN-CAP", "RIVAL LOSS", "CP_LEAK"],
                bd_rows,
                right_align={3, 4, 5, 6, 7, 8},
            )
            lines.extend("  " + ln for ln in bd_tbl)

    # CF studies
    cfs = jobs_view.get("cf_studies") or []
    if cfs:
        lines.append("")
        lines.append("  " + ansi.bold("Counterfactual Studies (`cf_summary.json`):"))
        cf_rows = [
            [
                _trunc(str(c.get("experiment", "")), 28),
                str(c.get("n_arms", 0)),
                str(c.get("total_paired_branches", 0)),
                str(c.get("best_arm", "-")),
                f"{c['best_delta_win_rate']:+.3f}" if c.get("best_delta_win_rate") is not None else "n/a",
                str(c.get("cp_leak_total", 0)),
            ]
            for c in cfs[:6]
        ]
        cf_tbl = _render_table(
            ["EXPERIMENT", "ARMS", "BRANCHES", "TOP ARM", "BEST ΔWIN", "CP_LEAK"],
            cf_rows,
            right_align={1, 2, 4, 5},
        )
        lines.extend("  " + ln for ln in cf_tbl)

    # GCP fleet
    gcp = jobs_view.get("gcp") or {}
    if gcp.get("source") in ("live", "cache"):
        lines.append("")
        lines.append(
            f"  {ansi.bold('GCP Workers')} ({gcp['source']}, age={gcp.get('cache_age', 'n/a')}): "
            f"{gcp.get('running_count', 0)}/{gcp.get('total_count', 0)} RUNNING | "
            f"est burn=${float(gcp.get('estimated_hourly_usd', 0.0)):.2f}/hr"
        )
        running = [i for i in (gcp.get("instances") or []) if i.get("status") == "RUNNING"]
        if running:
            g_rows = [
                [i["name"], i["zone"], i["machine_type"], i["provisioning"], i["nat_ip"] or "-", f"${i['est_hourly_usd']:.2f}/h"]
                for i in running
            ]
            g_tbl = _render_table(["VM", "ZONE", "TYPE", "MODEL", "IP", "RATE"], g_rows, right_align={5})
            lines.extend("    " + ln for ln in g_tbl)
    elif gcp.get("source") == "error":
        lines.append(ansi.yellow(f"  GCP Workers error: {gcp.get('error', '')}"))

    return lines


def render_status_dashboard(snapshot: Mapping[str, Any], *, ansi: _Ansi, views: Tuple[str, ...] = ("agents", "jobs")) -> str:
    lines: List[str] = []
    meta = snapshot.get("meta") or {}
    host = snapshot.get("remote_source") or meta.get("host", "local")
    git_str = f"{meta.get('branch', '?')}@{meta.get('commit', '?')}"
    title = f"CIV5 RESEARCH LAB TELEMETRY  |  {host}  |  {git_str}  |  {meta.get('timestamp_utc', _iso_utc())}"
    bar = "=" * max(len(title), 78)
    lines.append(ansi.bold(bar))
    lines.append(ansi.bold(title))
    lines.append(ansi.bold(bar))
    lines.append("")

    if "agents" in views and "agents" in snapshot:
        lines.extend(render_agents_section(snapshot["agents"], ansi))
        lines.append("")
    if "jobs" in views and "jobs" in snapshot:
        lines.extend(render_jobs_section(snapshot["jobs"], ansi))
        lines.append("")
    return "\n".join(lines)


def render_inspect_view(report: Mapping[str, Any], *, ansi: _Ansi) -> str:
    lines: List[str] = []
    if not report.get("ok", True):
        lines.append(ansi.red(f"ERROR: {report.get('error', 'unknown error')}"))
        return "\n".join(lines)

    hdr = (
        f"VIEW 3 — IN-GAME DECISIONS  |  Turn {report.get('turn')}  Seat {report.get('seat')}  "
        f"Sub {report.get('sub_filter')}  |  {Path(str(report.get('game_path', ''))).name}"
    )
    lines.append(ansi.bold("=" * max(len(hdr), 78)))
    lines.append(ansi.bold(hdr))
    lines.append(ansi.bold("=" * max(len(hdr), 78)))

    # Controller ownership
    own = report.get("ownership") or {}
    pct_str = f"{own['ownership_pct']:.2f}%" if own.get("ownership_pct") is not None else "n/a"
    lines.append(
        f"Controller Ownership: neural_orders={own.get('neural_orders', 'n/a')} | "
        f"cp_leak={own.get('cp_leak', 'n/a')} | unhandled={own.get('unhandled', 'n/a')} | "
        f"ownership_pct={pct_str}"
    )
    if own.get("turn_ownership"):
        to = own["turn_ownership"]
        lines.append(
            ansi.dim(
                f"  Turn {to.get('turn')} audit: offered={to.get('decisions_offered')} "
                f"neural={to.get('orders_neural')} cp_leak={to.get('orders_cp_leak')} "
                f"rejected={to.get('orders_rejected')}"
            )
        )
    if report.get("turn_snapshot"):
        snap = report["turn_snapshot"]
        snap_keys = [k for k in ("cities", "pop", "sci", "prod", "gpt", "gold", "treasury", "happiness", "military", "score") if k in snap]
        if snap_keys:
            summary_txt = " ".join(f"{k}={snap[k]}" for k in snap_keys)
            lines.append(ansi.dim(f"  Empire Snapshot (summary.csv): {summary_txt}"))

    # Acceptance Emergency 4-Question Section
    em = report.get("acceptance_emergency")
    if em:
        lines.append("")
        lines.append(
            ansi.bold(
                ansi.magenta(
                    f"ACCEPTANCE TEST — EmergencyInterruptFilter "
                    f"(event {em['event_index'] + 1}/{em['total_emergency_events']}, "
                    f"T{em['turn']} seat={em['seat']} {em['sub_name']})"
                )
            )
        )
        q1 = em["q1_arm_d_request"]
        q2 = em["q2_city_queue_before_after"]
        q3 = em["q3_engine_action_and_why"]
        q4 = em.get("q4_v21_comparison")

        lines.append(
            f"  1. Arm D Request: {q1['requested_verb_name']} (verb={q1['requested_verb']}, "
            f"{q1['order_type_name']}) -> {q1['item']['display']}"
        )
        lines.append(
            f"  2. City Queue (city_id={q2.get('city_id')}): "
            f"BEFORE={q2['queue_before']}  ==>  AFTER={q2['queue_after']}"
        )
        lines.append(
            f"  3. Engine Action & Why: {q3['verdict']} | executed={str(q3['executed']).lower()} | "
            f"overridden_by={q3['overridden_by']} | reason={q3['override_reason']}"
            + (f" | audit_accepted={q3['audit_accepted']}" if q3.get("audit_accepted") is not None else "")
        )
        if q4:
            cmp_item = q4.get("requested_item", {}).get("display", "-") if isinstance(q4.get("requested_item"), dict) else "-"
            lines.append(f"  4. Matching v21 Comparison ({Path(q4['compare_path']).name}, T{q4['turn']} seat={q4['seat']} city_id={q4.get('city_id')}):")
            cmp_rows = [
                [
                    "Target (v22)",
                    q1["item"]["display"],
                    q2["queue_before"],
                    q2["queue_after"],
                    str(q3["executed"]).lower(),
                    f"{q3['overridden_by']}:{q3['override_reason']}",
                ],
                [
                    "Compare (v21)",
                    cmp_item,
                    str(q4.get("queue_before", "-")),
                    str(q4.get("queue_after", "-")),
                    str(q4.get("executed")).lower() if q4.get("executed") is not None else "n/a",
                    f"{q4.get('overridden_by', '')}:{q4.get('override_reason', '')}".strip(":"),
                ],
            ]
            c_tbl = _render_table(["ARM", "REQUESTED ITEM", "QUEUE BEFORE", "QUEUE AFTER", "EXEC", "ENGINE / REASON"], cmp_rows)
            lines.extend("     " + ln for ln in c_tbl)
        else:
            lines.append("  4. Matching v21 Comparison: Not provided (pass --compare <v21_replay_dir>)")

    # Override traces at turn
    ovs = report.get("override_traces") or []
    lines.append("")
    lines.append(ansi.bold(f"Engine Execution & Override Traces at Turn {report.get('turn')} ({len(ovs)}):"))
    if not ovs:
        lines.append(ansi.dim("  (none recorded at this turn/filter)"))
    else:
        ov_rows: List[List[str]] = []
        for ov in ovs:
            q = ov.get("queue") or {}
            q_txt = f"{q.get('queue_before', '')} -> {q.get('queue_after', '')}" if q else json.dumps(ov.get("state_delta", {}))
            ov_rows.append(
                [
                    str(ov["sub_name"]),
                    f"{ov['requested_verb_name']} ({ov['requested_verb']})",
                    ov["item"]["display"],
                    str(ov["executed"]).lower(),
                    ov["overridden_by"] or "-",
                    ov["override_reason"] or "-",
                    _trunc(q_txt, 54),
                ]
            )
        o_tbl = _render_table(
            ["SUBSYSTEM", "VERB", "ITEM", "EXEC", "OVERRIDDEN BY", "REASON", "STATE DELTA / QUEUE"],
            ov_rows,
        )
        lines.extend("  " + ln for ln in o_tbl)

    # FCT1 decisions & legal/shown candidates
    decs = report.get("decisions") or []
    lines.append("")
    lines.append(ansi.bold(f"PureCivFormer Decisions & Candidates at Turn {report.get('turn')} ({len(decs)}):"))
    if not decs:
        lines.append(ansi.dim("  (no .fct1 decisions matched this turn/seat/subsystem)"))
    else:
        for d in decs:
            ch = d.get("chosen") or {}
            lines.append(
                f"  [{d['sub_name']}] seq={d['seq']} actor_qr={d['actor_qr']} "
                f"shown={d['shown_k']} legal={d['legal_k']} | "
                f"PureCivFormer chose idx={d['chosen_idx']} ({ch.get('verb_name', '?')}) "
                f"lp={d.get('log_prob')} val={d.get('value')}"
            )
            c_rows: List[List[str]] = []
            for c in d.get("candidates", [])[:16]:
                c_rows.append(
                    [
                        str(c["idx"]),
                        "*" if c["selected"] else "",
                        f"{c['verb_name']} ({c['verb']})",
                        str(c["rel_qr"]),
                        c["key_features"],
                    ]
                )
            if c_rows:
                ct = _render_table(["IDX", "PICK", "VERB", "REL_QR", "KEY FEATURES"], c_rows, right_align={0})
                lines.extend("    " + ln for ln in ct)

    return "\n".join(lines)


# ============================================================================
# CLI Construction & Main Entry Point
# ============================================================================

def build_status_snapshot(
    *,
    repo_root: Path,
    runs_dir: Path,
    brain_dir: Path,
    ledger_path: Optional[Path] = None,
    with_gcp: bool = False,
    gcp_project: str = DEFAULT_GCP_PROJECT,
    max_age_hours: Optional[float] = 48.0,
    include_all_agents: bool = False,
    repo_only: bool = False,
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    now = now_ts if now_ts is not None else time.time()
    procs = list_active_lab_processes()
    jobs_view = collect_jobs_view(
        runs_dir=runs_dir,
        ledger_path=ledger_path,
        with_gcp=with_gcp,
        gcp_project=gcp_project,
        active_processes=procs,
        now_ts=now,
    )
    agents_view = collect_agents_view(
        brain_dir=brain_dir,
        repo_root=repo_root,
        active_jobs=jobs_view["jobs"],
        active_processes=procs,
        max_age_hours=max_age_hours,
        include_all=include_all_agents,
        repo_only=repo_only,
        now_ts=now,
    )
    ginfo = _git_info(repo_root)
    return {
        "meta": {
            "host": socket.gethostname(),
            "repo_root": str(repo_root),
            "commit": ginfo["commit"],
            "branch": ginfo["branch"],
            "timestamp_utc": _iso_utc(datetime.datetime.fromtimestamp(now, tz=datetime.timezone.utc)),
        },
        "agents": agents_view,
        "jobs": jobs_view,
    }


def _add_common_status_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--watch", action="store_true", help="Continuously refresh telemetry in terminal")
    p.add_argument("--interval", type=float, default=5.0, help="Refresh interval in seconds for --watch (default: 5)")
    p.add_argument("--once", action="store_true", help="Print one snapshot and exit (default)")
    p.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON")
    p.add_argument("--no-color", action="store_true", help="Disable ANSI terminal colors")
    p.add_argument("--remote", type=str, default=None, help="Fetch snapshot via SSH (e.g. guido@34.63.209.11)")
    p.add_argument("--ssh-key", type=str, default=DEFAULT_SSH_KEY, help="SSH private key for --remote")
    p.add_argument("--remote-dir", type=str, default=None, help="Optional repo path on remote host")
    p.add_argument("--repo-root", type=str, default=str(REPO_ROOT), help="Path to civ repository root")
    p.add_argument("--runs-dir", type=str, default=None, help="Path to runs/ directory (default: <repo-root>/runs)")
    p.add_argument("--brain-dir", type=str, default=str(DEFAULT_BRAIN_DIR), help="Path to Antigravity brain directory")
    p.add_argument("--ledger", type=str, default=None, help="Path to lab_velocity_ledger.jsonl")
    p.add_argument("--with-gcp", action="store_true", help="Query live GCP workers via gcloud compute instances list")
    p.add_argument("--gcp-project", type=str, default=DEFAULT_GCP_PROJECT, help="GCP project ID for --with-gcp")
    p.add_argument("--max-age-hours", type=float, default=48.0, help="Show agents active within N hours (default: 48)")
    p.add_argument("--all-agents", action="store_true", help="Show all agent transcripts regardless of age")
    p.add_argument("--repo-only", action="store_true", help="Show only agent sessions linked to this repository's worktrees")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lab",
        description="Civ5 Research Lab Telemetry Front Door (Agents, Experiments/Workers, In-Game Decisions)",
    )
    sub = parser.add_subparsers(dest="command")

    p_status = sub.add_parser("status", help="Combined Research Agents + Experiments & Workers + Ledger dashboard")
    _add_common_status_args(p_status)

    p_agents = sub.add_parser("agents", help="View 1: Research Agents tree, worktrees, and active processes")
    _add_common_status_args(p_agents)

    p_jobs = sub.add_parser("jobs", help="View 2: Experiments, Workers, Binary x Difficulty results, and Wave Ledger")
    _add_common_status_args(p_jobs)

    p_inspect = sub.add_parser("inspect", help="View 3: In-Game Decisions (.fct1, override_trace, audit.json, equal.db)")
    p_inspect.add_argument("--game", type=str, required=True, help="Replay directory or .fct1/.fct1.gz file")
    p_inspect.add_argument("--turn", type=int, default=None, help="Turn number to inspect")
    p_inspect.add_argument("--seat", type=int, default=0, help="Player seat (default: 0)")
    p_inspect.add_argument("--sub", type=str, default=None, help="Subsystem ID (0..14) or name (e.g. SUB_CITY_PRODUCTION)")
    p_inspect.add_argument("--compare", type=str, default=None, help="Other replay dir (e.g. matching v21 replay) for side-by-side comparison")
    p_inspect.add_argument("--db", type=str, default=None, help="Optional Civ5 equal.db SQLite path for item name resolution")
    p_inspect.add_argument(
        "--acceptance-emergency",
        action="store_true",
        help="Auto-find EmergencyInterruptFilter event and answer all 4 acceptance questions",
    )
    p_inspect.add_argument("--index", type=int, default=0, help="0-based index of EmergencyInterruptFilter event (default: 0)")
    p_inspect.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON")
    p_inspect.add_argument("--no-color", action="store_true", help="Disable ANSI terminal colors")

    return parser


def _use_color(args: argparse.Namespace) -> bool:
    if getattr(args, "as_json", False) or getattr(args, "no_color", False):
        return False
    if os.environ.get("NO_COLOR"):
        return False
    return sys.stdout.isatty()


def _run_status_like(args: argparse.Namespace, views: Tuple[str, ...]) -> int:
    ansi = _Ansi(_use_color(args))
    repo_root = Path(args.repo_root).expanduser().resolve()
    runs_dir = Path(args.runs_dir).expanduser().resolve() if args.runs_dir else (repo_root / "runs")
    brain_dir = Path(args.brain_dir).expanduser()
    ledger_path = Path(args.ledger).expanduser() if args.ledger else None

    def _get_snapshot() -> Dict[str, Any]:
        if args.remote:
            return fetch_remote_snapshot(
                remote=args.remote,
                ssh_key=args.ssh_key,
                subcommand=args.command or "status",
                remote_dir=args.remote_dir,
                with_gcp=bool(args.with_gcp),
                brain_dir=args.brain_dir if args.brain_dir != str(DEFAULT_BRAIN_DIR) else None,
                runs_dir=args.runs_dir,
                max_age_hours=args.max_age_hours,
                include_all_agents=bool(args.all_agents),
            )
        return build_status_snapshot(
            repo_root=repo_root,
            runs_dir=runs_dir,
            brain_dir=brain_dir,
            ledger_path=ledger_path,
            with_gcp=bool(args.with_gcp),
            gcp_project=args.gcp_project,
            max_age_hours=args.max_age_hours,
            include_all_agents=bool(args.all_agents),
            repo_only=bool(args.repo_only),
        )

    watch = bool(args.watch) and not bool(args.once)
    interval = max(0.5, float(args.interval))

    if not watch:
        try:
            snap = _get_snapshot()
        except Exception as exc:
            if args.as_json:
                print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
            else:
                print(ansi.red(f"ERROR: {exc}"), file=sys.stderr)
            return 1
        if args.as_json:
            payload = snap
            if views == ("agents",):
                payload = {"meta": snap.get("meta", {}), "agents": snap.get("agents", {})}
            elif views == ("jobs",):
                payload = {"meta": snap.get("meta", {}), "jobs": snap.get("jobs", {})}
            print(json.dumps(payload, indent=2, default=str))
        else:
            print(render_status_dashboard(snap, ansi=ansi, views=views))
        return 0

    # Watch loop
    try:
        while True:
            try:
                snap = _get_snapshot()
                if args.as_json:
                    print(json.dumps(snap, default=str), flush=True)
                else:
                    if sys.stdout.isatty():
                        sys.stdout.write("\033[2J\033[H")
                    print(render_status_dashboard(snap, ansi=ansi, views=views), flush=True)
                    print(ansi.dim(f"[watching every {interval:.1f}s — Ctrl+C to exit]"), flush=True)
            except Exception as exc:
                print(ansi.red(f"[watch error @ {_iso_utc()}] {exc}"), file=sys.stderr, flush=True)
            time.sleep(interval)
    except KeyboardInterrupt:
        return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    arg_list = list(sys.argv[1:] if argv is None else argv)
    if not arg_list or arg_list[0].startswith("-"):
        # Allow `./scripts/lab --watch` as shorthand for `./scripts/lab status --watch`
        if not arg_list or arg_list[0] not in ("-h", "--help"):
            arg_list = ["status"] + arg_list

    parser = build_arg_parser()
    args = parser.parse_args(arg_list)

    if args.command == "status":
        return _run_status_like(args, views=("agents", "jobs"))
    if args.command == "agents":
        return _run_status_like(args, views=("agents",))
    if args.command == "jobs":
        return _run_status_like(args, views=("jobs",))
    if args.command == "inspect":
        ansi = _Ansi(_use_color(args))
        game_p = Path(args.game).expanduser()
        if not game_p.exists():
            msg = f"Replay path does not exist: {game_p}"
            if args.as_json:
                print(json.dumps({"ok": False, "error": msg}, indent=2))
            else:
                print(ansi.red(f"ERROR: {msg}"), file=sys.stderr)
            return 2
        cmp_p = Path(args.compare).expanduser() if args.compare else None
        if cmp_p is not None and not cmp_p.exists():
            msg = f"Compare replay path does not exist: {cmp_p}"
            if args.as_json:
                print(json.dumps({"ok": False, "error": msg}, indent=2))
            else:
                print(ansi.red(f"ERROR: {msg}"), file=sys.stderr)
            return 2
        db_p = Path(args.db).expanduser() if args.db else None
        report = inspect_game_turn(
            game_p,
            turn=args.turn,
            seat=int(args.seat),
            sub_filter=args.sub,
            compare_path=cmp_p,
            db_path=db_p,
            acceptance_emergency=bool(args.acceptance_emergency),
            emergency_index=int(args.index),
        )
        if args.as_json:
            print(json.dumps(report, indent=2, default=str))
        else:
            print(render_inspect_view(report, ansi=ansi))
        return 0 if report.get("ok", True) else 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
