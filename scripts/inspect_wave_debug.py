#!/usr/bin/env python3
"""One-Command Live & Offline Wave Diagnostic Dashboard for Civ V RL.

Modes:
  1. Live Cloud Wave X-Ray (<2s, single batched SSH call):
       python scripts/inspect_wave_debug.py --live <LEARNER_IP> \
           [--ports 8090,8091,8092,8093] [--ssh-key ~/.ssh/civ5_gcp_ed25519] \
           [--out-md experiments/debug_report_live.md] [--out-json ...]

  2. Offline Harvest / Checkpoint X-Ray (<3s):
       python scripts/inspect_wave_debug.py --harvest weights/w3_harvest \
           [--traj /tmp/test_v4_2L.cvtraj] \
           [--out-md experiments/debug_report_wave3_xray.md] [--out-json ...]
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import re
import shlex
import struct
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

DEFAULT_PORTS = "8090,8091,8092,8093"
DEFAULT_SSH_KEY = "~/.ssh/civ5_gcp_ed25519"
DEFAULT_SSH_USER = "guido"

MAJOR_HOOK_NAMES: Tuple[str, ...] = (
    "CITY_PROD",
    "TECH",
    "POLICY",
    "MIL_NAV_OP",
    "WAR_DEC_PCE",
    "SETTLE",
    "TACT_TEMPO",
    "PEACE_TRTY",
)

SPECIALIST_ROLES: Tuple[str, ...] = (
    "tactical",
    "diplo",
    "civics",
    "econ",
    "citystate",
    "barbarian",
)

CORE_LIVE_ROLES: Tuple[str, ...] = (
    "major",
    "tactical",
    "diplo",
    "civics",
    "citystate",
    "barbarian",
)

SPEC_HOOK_NAMES: Dict[str, Tuple[str, ...]] = {
    "tactical": (
        "TH0_UNIT_ACT",
        "TH1_TARGET",
        "TH2_CITY_BOMB",
        "TH3_PROMO",
        "TH4_RETREAT",
    ),
    "diplo": (
        "DH0_ALLY_PACT",
        "DH1_COOP_WAR",
        "DH2_DEAL_EVAL",
        "DH3_WAR_BRIBE",
    ),
    "civics": (
        "CFH0_PANTHEON",
        "CFH1_WORLD_CONG",
    ),
    "econ": (
        "EH0_WORKER",
        "EH1_TRADE",
        "EH2_PURCHASE",
        "EH3_SPEC",
    ),
    "citystate": (
        "CSH0_CITY_PROD",
        "CSH1_TACT_POST",
    ),
    "barbarian": (
        "BH0_BARB_TACT",
    ),
}

# Thresholds for PINNED_LOW / PINNED_HIGH beta checks
BETA_THRESHOLDS: Dict[str, Tuple[float, float]] = {
    "major": (0.51, 2.95),
    "tactical": (0.01, 0.79),
    "diplo": (0.09, 0.79),
    "civics": (0.09, 0.79),
    "econ": (0.09, 0.79),
    "citystate": (0.51, 1.48),
    "barbarian": (0.51, 1.48),
}


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def _fmt_flags_v4(ent_flags: int) -> str:
    bits: List[str] = []
    if ent_flags & 1:
        bits.append("SB")
    if ent_flags & 2:
        bits.append("GTrXL")
    if ent_flags & ~3:
        bits.append(f"0x{ent_flags & ~3:x}")
    return f"{ent_flags}({'+'.join(bits)})" if bits else "0"


def _fmt_bytes(n: Optional[int]) -> str:
    if n is None:
        return "-"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}MB"
    if n >= 1_000:
        return f"{n / 1_000:.1f}KB"
    return f"{n}B"


def _fmt_f(v: Optional[float], spec: str = ".4f", dash: str = "-") -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return dash
    return format(v, spec)


def _fmt_pct(v: Optional[float], spec: str = ".1f", dash: str = "-") -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return dash
    return f"{format(v, spec)}%"


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[str]], aligns: Optional[Sequence[str]] = None) -> str:
    if not headers:
        return ""
    widths = [len(str(h)) for h in headers]
    str_rows = [[str(c) for c in r] for r in rows]
    for r in str_rows:
        for i, c in enumerate(r):
            if i < len(widths):
                widths[i] = max(widths[i], len(c))
    if aligns is None:
        aligns = ["l"] * len(headers)

    def _pad(val: str, w: int, a: str) -> str:
        if a == "r":
            return val.rjust(w)
        if a == "c":
            return val.center(w)
        return val.ljust(w)

    def _sep(w: int, a: str) -> str:
        w = max(w, 3)
        if a == "r":
            return "-" * (w - 1) + ":"
        if a == "c":
            return ":" + "-" * (w - 2) + ":"
        return "-" * w

    lines = [
        "| " + " | ".join(_pad(str(h), widths[i], aligns[i]) for i, h in enumerate(headers)) + " |",
        "| " + " | ".join(_sep(widths[i], aligns[i]) for i in range(len(headers))) + " |",
    ]
    for r in str_rows:
        lines.append(
            "| " + " | ".join(_pad(r[i] if i < len(r) else "", widths[i], aligns[i]) for i in range(len(headers))) + " |"
        )
    return "\n".join(lines)


def _beta_pin_flag(role: str, beta_val: float) -> str:
    lo, hi = BETA_THRESHOLDS.get(role, (0.51, 2.95))
    if beta_val <= lo:
        return "PINNED_LOW"
    if beta_val >= hi:
        return "PINNED_HIGH"
    return ""


def _extract_nested_float(obj: Any, candidate_keys: Sequence[str]) -> Optional[float]:
    """Recursively search dict for any matching key returning a float."""
    if not isinstance(obj, dict):
        return None
    for k in candidate_keys:
        if k in obj and obj[k] is not None:
            try:
                return float(obj[k])
            except (TypeError, ValueError):
                pass
    for v in obj.values():
        if isinstance(v, dict):
            found = _extract_nested_float(v, candidate_keys)
            if found is not None:
                return found
    return None


def _extract_nested_int(obj: Any, candidate_keys: Sequence[str]) -> Optional[int]:
    val = _extract_nested_float(obj, candidate_keys)
    return int(round(val)) if val is not None else None


# ---------------------------------------------------------------------------
# Fast binary header parser (no torch required; also used remotely over SSH)
# ---------------------------------------------------------------------------
def inspect_cvnn_header(path: Path, check_nan: bool = True) -> Dict[str, Any]:
    """Parse header & NaN health of any CVN3/CVN4/TMNN/DPNN/CFNN/ECNN/CSNN/BRNN file."""
    info: Dict[str, Any] = {
        "path": str(path),
        "name": path.name,
        "exists": path.exists(),
    }
    if not path.exists():
        return info
    raw = path.read_bytes()
    size = len(raw)
    info["bytes"] = size
    try:
        info["mtime"] = path.stat().st_mtime
    except OSError:
        info["mtime"] = None
    if size < 8:
        info["magic"] = "SHORT"
        info["error"] = f"too small ({size}B)"
        return info

    magic_str = raw[:4].decode("ascii", errors="replace")
    info["magic"] = magic_str
    hdr_bytes = 0

    if magic_str == "CVN3" and size >= 64:
        hdr = struct.unpack_from("<16I", raw, 0)
        hdr_bytes = 64
        info.update(
            {
                "version": hdr[1],
                "hooks": hdr[2],
                "num_civs": hdr[3],
                "d_civ": hdr[4],
                "d_z": hdr[5],
                "d_m": hdr[6],
                "d_s": hdr[7],
                "d_c": hdr[8],
                "d_h": hdr[9],
                "d_ff": hdr[10],
                "num_blocks": hdr[11],
                "d_p": hdr[12],
                "attn_heads": hdr[13],
                "attn_dim": hdr[14],
            }
        )
    elif magic_str == "CVN4" and size >= 96:
        hdr = struct.unpack_from("<24I", raw, 0)
        hdr_bytes = 96
        info.update(
            {
                "version": hdr[1],
                "hooks": hdr[2],
                "num_civs": hdr[3],
                "d_civ": hdr[4],
                "d_z": hdr[5],
                "d_m": hdr[6],
                "d_s": hdr[7],
                "d_c": hdr[8],
                "d_h": hdr[9],
                "d_ff": hdr[10],
                "num_blocks": hdr[11],
                "d_p": hdr[12],
                "attn_heads": hdr[13],
                "attn_dim": hdr[14],
                "ent_version": hdr[16],
                "d_e": hdr[17],
                "n_ent_heads": hdr[18],
                "n_ent_layers": hdr[19],
                "n_pma_seeds": hdr[20],
                "d_ffn": hdr[21],
                "ent_flags": hdr[22],
            }
        )
    elif magic_str in ("TMNN", "CSNN", "BRNN") and size >= 32:
        hdr = struct.unpack_from("<8I", raw, 0)
        hdr_bytes = 32
        info.update(
            {
                "version": hdr[1],
                "hooks": hdr[2],
                "d_s": hdr[3],
                "d_c": hdr[4],
                "d_h": hdr[5],
                "d_p": hdr[6],
                "d_strat": hdr[7] if magic_str == "TMNN" else 0,
            }
        )
    elif magic_str in ("DPNN", "CFNN", "ECNN") and size >= 36:
        hdr = struct.unpack_from("<9I", raw, 0)
        hdr_bytes = 36
        info.update(
            {
                "version": hdr[1],
                "hooks": hdr[2],
                "d_s": hdr[3],
                "d_z": hdr[4],
                "d_c": hdr[5],
                "d_h": hdr[6],
                "d_p": hdr[7],
                "d_strat": hdr[8] if magic_str == "DPNN" else 0,
            }
        )
    else:
        info["error"] = f"unrecognized magic={magic_str!r} size={size}"

    if check_nan and hdr_bytes > 0 and (size - hdr_bytes) % 4 == 0:
        import numpy as np

        arr = np.frombuffer(raw, dtype="<f4", offset=hdr_bytes)
        nan_cnt = int(np.isnan(arr).sum())
        inf_cnt = int(np.isinf(arr).sum())
        info["num_floats"] = int(arr.size)
        info["nan_count"] = nan_cnt
        info["inf_count"] = inf_cnt
        info["nonfinite_count"] = nan_cnt + inf_cnt
    return info


# ---------------------------------------------------------------------------
# Log parser (shared by offline & live modes)
# ---------------------------------------------------------------------------
_RE_MAJOR_PUB = re.compile(
    r"(?:\[(\d{2}:\d{2}:\d{2})\].*?)?\[major\]\s+published\s+major_v(\d+)\s*\(([^)]*(?:\([^)]*\)[^)]*)*)\)"
)
_RE_TIMING = re.compile(
    r"(?:\[(\d{2}:\d{2}:\d{2})\].*?)?\[major\]\s+timing:\s+.*?\btotal=([0-9.]+)s"
)
_RE_SPEC_PUB = re.compile(
    r"\[(tactical|diplo|civics|econ|citystate|barbarian)\]\s+published\s+\S+\s*\(upd=(\d+)"
)
_RE_KV = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^,\s)]+(?:\([^)]*\))?)")


def _parse_float_prefix(s: Optional[str]) -> Optional[float]:
    if not s:
        return None
    m = re.match(r"^[+-]?[0-9]+(?:\.[0-9]+)?", s.strip())
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def parse_training_log(log_path: Path) -> Dict[str, Any]:
    """Parse major training curve (start -> mid -> end), timings, and specialist counts."""
    text = log_path.read_text(encoding="utf-8", errors="replace")
    major_rows: List[Dict[str, Any]] = []
    step_times: List[float] = []
    spec_max_upd: Dict[str, int] = {r: 0 for r in SPECIALIST_ROLES}
    debug_lines: List[str] = []

    for line in text.splitlines():
        if "[debug-metrics]" in line:
            debug_lines.append(line.strip())
        m_maj = _RE_MAJOR_PUB.search(line)
        if m_maj:
            ts_str, ver_s, body = m_maj.group(1), m_maj.group(2), m_maj.group(3)
            kv = dict(_RE_KV.findall(body))
            major_rows.append(
                {
                    "ts": ts_str,
                    "ver": int(ver_s),
                    "upd": int(_parse_float_prefix(kv.get("upd")) or int(ver_s)),
                    "steps": int(_parse_float_prefix(kv.get("steps")) or 0),
                    "ev_w": _parse_float_prefix(kv.get("ev_w")),
                    "ev_s": _parse_float_prefix(kv.get("ev_s")),
                    "kl_f": _parse_float_prefix(kv.get("kl_f")),
                    "kl_e": _parse_float_prefix(kv.get("kl_e")),
                    "aux": _parse_float_prefix(kv.get("aux")),
                    "asi": _parse_float_prefix(kv.get("asi")),
                    "rung": kv.get("rung"),
                    "hard_wr": _parse_float_prefix(kv.get("hard_wr")),
                    "hard_wr_raw": kv.get("hard_wr"),
                }
            )
            continue
        m_t = _RE_TIMING.search(line)
        if m_t:
            try:
                step_times.append(float(m_t.group(2)))
            except ValueError:
                pass
            continue
        m_sp = _RE_SPEC_PUB.search(line)
        if m_sp:
            role, upd_s = m_sp.group(1), m_sp.group(2)
            spec_max_upd[role] = max(spec_max_upd.get(role, 0), int(upd_s))

    if not major_rows:
        return {
            "log_file": log_path.name,
            "total_updates": 0,
            "avg_step_s": (sum(step_times) / len(step_times)) if step_times else None,
            "spec_updates": spec_max_upd,
            "last_debug_line": debug_lines[-1] if debug_lines else None,
        }

    start = major_rows[0]
    mid = major_rows[len(major_rows) // 2]
    end = major_rows[-1]
    return {
        "log_file": log_path.name,
        "total_updates": end["upd"],
        "num_major_lines": len(major_rows),
        "avg_step_s": (sum(step_times) / len(step_times)) if step_times else None,
        "start": start,
        "mid": mid,
        "end": end,
        "spec_updates": spec_max_upd,
        "last_debug_line": debug_lines[-1] if debug_lines else None,
    }


# ---------------------------------------------------------------------------
# MODE 1: Live Cloud Wave X-Ray (Single Batched SSH Call, <2s)
# ---------------------------------------------------------------------------
_REMOTE_PROBE_PY = r"""
import glob, json, os, re, struct, subprocess, sys, time, urllib.request

ports = [int(p) for p in sys.argv[1].split(",") if p.strip()]
now = time.time()

out = {
    "host_time": now,
    "hostname": os.uname().nodename,
    "gpus": [],
    "ports": {},
}

# 1. nvidia-smi
try:
    p = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=2.5,
    )
    if p.returncode == 0:
        for line in p.stdout.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 6:
                out["gpus"].append({
                    "index": int(parts[0]),
                    "name": parts[1],
                    "util_pct": float(parts[2]),
                    "mem_used_mib": float(parts[3]),
                    "mem_total_mib": float(parts[4]),
                    "temp_c": float(parts[5]),
                })
except Exception as e:
    out["gpu_error"] = str(e)

# 2. Discover running coev_learner_server processes by port -> pid, work_dir, stdout log
proc_by_port = {}
try:
    for pid_s in os.listdir("/proc"):
        if not pid_s.isdigit():
            continue
        try:
            raw = open(f"/proc/{pid_s}/cmdline", "rb").read()
        except OSError:
            continue
        if b"coev_learner_server" not in raw:
            continue
        argv = [a.decode("utf-8", "replace") for a in raw.split(b"\x00") if a]
        port_val = None
        work_dir = None
        for i, a in enumerate(argv):
            if a == "--port" and i + 1 < len(argv):
                try:
                    port_val = int(argv[i + 1])
                except ValueError:
                    pass
            elif a.startswith("--port="):
                try:
                    port_val = int(a.split("=", 1)[1])
                except ValueError:
                    pass
            elif a in ("--work-dir", "--work_dir") and i + 1 < len(argv):
                work_dir = argv[i + 1]
            elif a.startswith("--work-dir=") or a.startswith("--work_dir="):
                work_dir = a.split("=", 1)[1]
        log_path = None
        for fd_num in ("1", "2"):
            try:
                tgt = os.readlink(f"/proc/{pid_s}/fd/{fd_num}")
                if tgt.startswith("/") and os.path.isfile(tgt) and not tgt.startswith("/dev/"):
                    log_path = tgt
                    break
            except OSError:
                pass
        if port_val is not None:
            proc_by_port[port_val] = {
                "pid": int(pid_s),
                "work_dir": work_dir,
                "log_path": log_path,
            }
except Exception as e:
    out["proc_scan_error"] = str(e)

def audit_cvnn(path):
    res = {"file": os.path.basename(path), "path": path}
    try:
        st = os.stat(path)
        res["bytes"] = st.st_size
        res["mtime"] = st.st_mtime
        res["age_s"] = round(max(0.0, now - st.st_mtime), 1)
        with open(path, "rb") as f:
            hdr_raw = f.read(96)
        if len(hdr_raw) < 8:
            res["magic"] = "SHORT"
            return res
        magic = hdr_raw[:4].decode("ascii", "replace")
        res["magic"] = magic
        if magic == "CVN3" and len(hdr_raw) >= 64:
            h = struct.unpack_from("<16I", hdr_raw, 0)
            res["version"], res["hooks"] = h[1], h[2]
        elif magic == "CVN4" and len(hdr_raw) >= 96:
            h = struct.unpack_from("<24I", hdr_raw, 0)
            res.update({
                "version": h[1], "hooks": h[2],
                "d_e": h[17], "n_ent_heads": h[18], "n_ent_layers": h[19],
                "n_pma_seeds": h[20], "d_ffn": h[21], "ent_flags": h[22],
            })
        elif magic in ("TMNN", "CSNN", "BRNN") and len(hdr_raw) >= 32:
            h = struct.unpack_from("<8I", hdr_raw, 0)
            res["version"], res["hooks"] = h[1], h[2]
            if magic == "TMNN":
                res["d_strat"] = h[7]
        elif magic in ("DPNN", "CFNN", "ECNN") and len(hdr_raw) >= 36:
            h = struct.unpack_from("<9I", hdr_raw, 0)
            res["version"], res["hooks"] = h[1], h[2]
            if magic == "DPNN":
                res["d_strat"] = h[8]
    except Exception as e:
        res["error"] = str(e)
    return res

def tail_text(path, max_bytes=131072):
    try:
        sz = os.path.getsize(path)
        with open(path, "rb") as f:
            if sz > max_bytes:
                f.seek(sz - max_bytes)
            data = f.read()
        return data.decode("utf-8", "replace")
    except Exception:
        return ""

for port in ports:
    pinfo = {
        "port": port,
        "reachable": False,
        "status": None,
        "proc": proc_by_port.get(port),
        "latest_major_line": None,
        "latest_timing_line": None,
        "latest_debug_lines": [],
        "log_mtime_age_s": None,
        "debug_metrics_tail": [],
        "binaries": {},
    }
    try:
        req = urllib.request.urlopen(f"http://127.0.0.1:{port}/status", timeout=2.0)
        pinfo["status"] = json.loads(req.read().decode("utf-8", "replace"))
        pinfo["reachable"] = True
    except Exception as e:
        pinfo["status_error"] = str(e)

    proc = pinfo["proc"] or {}
    work_dir = proc.get("work_dir")
    log_path = proc.get("log_path")

    # Fallback log search if proc exited or fd/1 unavailable
    if not log_path:
        candidates = []
        for pat in ("/home/*/*.log", "/home/*/civ5-work/*.log", "/home/*/civ5-work/*/*.log", "/tmp/*.log"):
            candidates.extend(glob.glob(pat))
        candidates.sort(key=lambda x: os.path.getmtime(x) if os.path.exists(x) else 0, reverse=True)
        needle = f":{port} "
        needle2 = f":{port}\n"
        for c in candidates[:40]:
            try:
                head = open(c, "rb").read(4096).decode("utf-8", "replace")
                if needle in head or needle2 in head or f"0.0.0.0:{port}" in head:
                    log_path = c
                    break
            except OSError:
                continue

    if log_path and os.path.isfile(log_path):
        pinfo["log_path"] = log_path
        try:
            pinfo["log_mtime_age_s"] = round(max(0.0, now - os.path.getmtime(log_path)), 1)
        except OSError:
            pass
        txt = tail_text(log_path)
        for line in reversed(txt.splitlines()):
            s = line.strip()
            if pinfo["latest_major_line"] is None and "published major_v" in s:
                pinfo["latest_major_line"] = s
            if pinfo["latest_timing_line"] is None and "[major] timing:" in s:
                pinfo["latest_timing_line"] = s
            if "[debug-metrics]" in s and len(pinfo["latest_debug_lines"]) < 2:
                pinfo["latest_debug_lines"].append(s)
            if pinfo["latest_major_line"] and pinfo["latest_timing_line"] and len(pinfo["latest_debug_lines"]) >= 2:
                break
        pinfo["latest_debug_lines"].reverse()

    if work_dir and os.path.isdir(work_dir):
        pinfo["work_dir"] = work_dir
        dm_path = os.path.join(work_dir, "debug_metrics.jsonl")
        if os.path.isfile(dm_path):
            pinfo["debug_metrics_path"] = dm_path
            dm_txt = tail_text(dm_path, 32768)
            lines = [ln.strip() for ln in dm_txt.splitlines() if ln.strip()]
            parsed_tail = []
            for ln in lines[-5:]:
                try:
                    parsed_tail.append(json.loads(ln))
                except Exception:
                    parsed_tail.append({"raw": ln})
            pinfo["debug_metrics_tail"] = parsed_tail

        for role in ("major", "tactical", "diplo", "civics", "econ", "citystate", "barbarian"):
            for suffix in ("latest", "ema"):
                fp = os.path.join(work_dir, f"policy_{role}_{suffix}.cvnn")
                if os.path.isfile(fp):
                    pinfo["binaries"][role] = audit_cvnn(fp)
                    break

    out["ports"][str(port)] = pinfo

print(json.dumps(out))
"""


def _run_live_probe(
    learner_ip: str,
    ports: Sequence[int],
    ssh_key: str,
    ssh_user: str,
    timeout_s: int,
) -> Dict[str, Any]:
    target = learner_ip if "@" in learner_ip else f"{ssh_user}@{learner_ip}"
    cmd = [
        "ssh",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        f"ConnectTimeout={max(2, min(timeout_s, 10))}",
        "-o",
        "BatchMode=yes",
    ]
    key_path = os.path.expanduser(ssh_key)
    if ssh_key and os.path.isfile(key_path):
        cmd.extend(["-i", key_path])
    ports_csv = ",".join(str(p) for p in ports)
    remote_cmd = f"python3 -c {shlex.quote(_REMOTE_PROBE_PY)} {shlex.quote(ports_csv)}"
    cmd.extend([target, remote_cmd])

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 5)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"SSH probe to {target} failed (rc={proc.returncode}, {elapsed:.2f}s): "
            f"{(proc.stderr or proc.stdout).strip()[:400]}"
        )
    data = json.loads(proc.stdout)
    data["_probe_elapsed_s"] = round(elapsed, 3)
    data["_target"] = target
    return data


def _evaluate_live_red_flags(probe: Dict[str, Any], ports: Sequence[int]) -> List[Dict[str, str]]:
    flags: List[Dict[str, str]] = []

    # 1. VRAM_DANGER (>37.5 GB / 40.9 GB or >92%)
    for g in probe.get("gpus", []):
        used_gb = float(g.get("mem_used_mib", 0.0)) / 1024.0
        tot_gb = float(g.get("mem_total_mib", 1.0)) / 1024.0
        if used_gb > 37.5 or (tot_gb > 0 and used_gb / tot_gb > 0.92):
            flags.append(
                {
                    "code": "VRAM_DANGER",
                    "scope": f"GPU{g['index']}",
                    "detail": f"{used_gb:.1f}/{tot_gb:.1f} GB ({100.0 * used_gb / max(tot_gb, 1e-6):.1f}%)",
                }
            )

    active_gpms: List[Tuple[int, float]] = []
    for port in ports:
        pinfo = probe.get("ports", {}).get(str(port), {})
        if not pinfo.get("reachable"):
            flags.append(
                {
                    "code": "PORT_DOWN",
                    "scope": f":{port}",
                    "detail": pinfo.get("status_error", "unreachable"),
                }
            )
            continue
        st = pinfo.get("status") or {}
        done = bool(st.get("done"))
        games = int(st.get("games_received") or 0)
        gpm = float(st.get("games_per_min") or 0.0)
        uptime_s = float(st.get("uptime_s") or 0.0)
        parse_errs = int(st.get("parse_errors") or 0)
        versions = st.get("versions") or {}
        buffers = st.get("buffers") or {}
        arch = str(st.get("arch") or "")

        if not done and (uptime_s >= 60.0 or games >= 20):
            active_gpms.append((port, gpm))

        # 2. PARSE_ERRORS
        if parse_errs > 0:
            flags.append(
                {
                    "code": "PARSE_ERRORS",
                    "scope": f":{port}",
                    "detail": f"parse_errors={parse_errs} (dropped_bp={st.get('dropped_backpressure', 0)})",
                }
            )

        # 3. SILENT_BRAIN
        if games >= 200:
            silent_roles: List[str] = []
            for role in CORE_LIVE_ROLES:
                if int(versions.get(role) or 0) == 0:
                    silent_roles.append(role)
            econ_buf = buffers.get("econ") or {}
            if (int(econ_buf.get("len") or 0) > 0 or "econ" in (pinfo.get("binaries") or {})) and int(
                versions.get("econ") or 0
            ) == 0:
                silent_roles.append("econ")
            if silent_roles:
                flags.append(
                    {
                        "code": "SILENT_BRAIN",
                        "scope": f":{port}",
                        "detail": f"{','.join(silent_roles)} == 0 after games={games}",
                    }
                )

        # 4. DEAD_ENTITY_BRANCH (from debug_metrics.jsonl or /status debug_summary)
        maj_v = int(versions.get("major") or 0)
        dm_sources: List[Dict[str, Any]] = []
        if isinstance(st.get("debug_summary"), dict):
            dm_sources.append(st["debug_summary"])
        tail = pinfo.get("debug_metrics_tail") or []
        if tail and isinstance(tail[-1], dict):
            dm_sources.append(tail[-1])
        is_v4 = ("v4" in arch.lower()) or ((pinfo.get("binaries") or {}).get("major", {}).get("magic") == "CVN4")
        if is_v4:
            for src in dm_sources:
                flip_pct = _extract_nested_float(
                    src, ("action_flip_pct", "entity_action_flip_pct", "ent_action_flip_pct", "flip_pct")
                )
                upd_val = _extract_nested_int(src, ("upd", "update", "major_upd", "major_version"))
                eff_upd = upd_val if upd_val is not None else maj_v
                if flip_pct is not None and eff_upd >= 15 and flip_pct < 2.0:
                    flags.append(
                        {
                            "code": "DEAD_ENTITY_BRANCH",
                            "scope": f":{port}",
                            "detail": f"action_flip_pct={flip_pct:.2f}% < 2.0% at upd={eff_upd}",
                        }
                    )
                    break

        # 5. STALLED_ARM (no update in >3 min on an active arm)
        if not done:
            maj_bin = (pinfo.get("binaries") or {}).get("major") or {}
            bin_age = maj_bin.get("age_s")
            log_age = pinfo.get("log_mtime_age_s")
            stale_age: Optional[float] = None
            stale_src = ""
            if bin_age is not None:
                stale_age = float(bin_age)
                stale_src = "policy_major_latest.cvnn"
            elif log_age is not None:
                stale_age = float(log_age)
                stale_src = "log"
            elif uptime_s > 180.0 and maj_v == 0:
                stale_age = uptime_s
                stale_src = "uptime (v0)"
            if stale_age is not None and stale_age > 180.0:
                flags.append(
                    {
                        "code": "STALLED_ARM",
                        "scope": f":{port}",
                        "detail": f"no major update for {stale_age:.0f}s (>180s via {stale_src}, major_v={maj_v})",
                    }
                )

    # 6. GPM_IMBALANCE (<50% of fleet max gpm)
    if len(active_gpms) >= 2:
        max_gpm = max(g for _, g in active_gpms)
        if max_gpm >= 1.0:
            for port, gpm in active_gpms:
                if gpm < 0.50 * max_gpm:
                    flags.append(
                        {
                            "code": "GPM_IMBALANCE",
                            "scope": f":{port}",
                            "detail": f"gpm={gpm:.1f} < 50% of fleet max {max_gpm:.1f} ({100.0 * gpm / max_gpm:.0f}%)",
                        }
                    )

    return flags


def render_live_report(probe: Dict[str, Any], ports: Sequence[int], flags: List[Dict[str, str]]) -> str:
    now_str = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines: List[str] = []
    lines.append(
        f"# Live Wave Diagnostic Dashboard — `{probe.get('_target', '')}` ({probe.get('hostname', '')})"
    )
    lines.append(
        f"_Generated {now_str} | SSH probe: **{probe.get('_probe_elapsed_s', 0.0):.2f}s** | Ports: `{','.join(map(str, ports))}`_"
    )
    lines.append("")

    # Red Flags
    lines.append("## 1. Red Flags")
    if not flags:
        lines.append("**ALL CLEAR** — zero live red flags detected.")
    else:
        for f in flags:
            lines.append(f"- **[{f['code']}]** `{f['scope']}` — {f['detail']}")
    lines.append("")

    # GPUs
    lines.append("## 2. GPU Telemetry (`nvidia-smi`)")
    gpus = probe.get("gpus") or []
    if gpus:
        g_rows = []
        for g in gpus:
            used_gb = g["mem_used_mib"] / 1024.0
            tot_gb = g["mem_total_mib"] / 1024.0
            pct = 100.0 * used_gb / max(tot_gb, 1e-6)
            status = "VRAM_DANGER" if (used_gb > 37.5 or pct > 92.0) else "OK"
            g_rows.append(
                [
                    f"GPU{g['index']}",
                    g["name"],
                    f"{g['util_pct']:.0f}%",
                    f"{used_gb:.2f} / {tot_gb:.2f} GB ({pct:.1f}%)",
                    f"{g['temp_c']:.0f}C",
                    status,
                ]
            )
        lines.append(_md_table(["GPU", "Model", "Util", "VRAM", "Temp", "Health"], g_rows, ["l", "l", "r", "r", "r", "l"]))
    else:
        lines.append(f"_No GPU data ({probe.get('gpu_error', 'nvidia-smi unavailable')})._")
    lines.append("")

    # Arm Status Table
    lines.append("## 3. Arm `/status` Summary")
    s_headers = [
        "Port",
        "Arch",
        "State",
        "Games",
        "GPM",
        "Wall",
        "BP/Err",
        "Versions (M/T/D/C/CS/B)",
        "Debug Summary",
    ]
    s_rows = []
    for port in ports:
        pinfo = probe.get("ports", {}).get(str(port), {})
        if not pinfo.get("reachable"):
            s_rows.append([str(port), "-", "DOWN", "-", "-", "-", "-", "-", pinfo.get("status_error", "unreachable")])
            continue
        st = pinfo.get("status") or {}
        vers = st.get("versions") or {}
        v_str = "/".join(str(vers.get(r, 0)) for r in CORE_LIVE_ROLES)
        if int(vers.get("econ") or 0) > 0:
            v_str += f"/E{vers['econ']}"
        wall_m = float(st.get("elapsed_wall_s") or 0.0) / 60.0
        max_m = float(st.get("max_wall_minutes") or 0.0)
        wall_str = f"{wall_m:.1f}/{max_m:.0f}m" if max_m > 0 else f"{wall_m:.1f}m"
        state = "DONE" if st.get("done") else "RUN"
        dm = st.get("debug_summary")
        if not dm and (pinfo.get("debug_metrics_tail") or []):
            dm = pinfo["debug_metrics_tail"][-1]
        dm_str = "-"
        if isinstance(dm, dict):
            parts = []
            flip = _extract_nested_float(dm, ("action_flip_pct", "entity_action_flip_pct", "flip_pct"))
            dlog = _extract_nested_float(dm, ("mean_abs_dlogit", "mean_dlogit"))
            gce = _extract_nested_float(dm, ("gamma_ce",))
            if flip is not None:
                parts.append(f"flip={flip:.1f}%")
            if dlog is not None:
                parts.append(f"|dL|={dlog:.3f}")
            if gce is not None:
                parts.append(f"g_ce={gce:+.4f}")
            alarms = dm.get("alarms")
            if isinstance(alarms, list) and alarms:
                parts.append(f"ALARMS:{','.join(str(x) for x in alarms[:3])}")
            dm_str = " ".join(parts) if parts else json.dumps(dm)[:60]
        s_rows.append(
            [
                str(port),
                str(st.get("arch", "-")),
                state,
                str(st.get("games_received", 0)),
                f"{float(st.get('games_per_min') or 0.0):.1f}",
                wall_str,
                f"{st.get('dropped_backpressure', 0)}/{st.get('parse_errors', 0)}",
                v_str,
                dm_str,
            ]
        )
    lines.append(_md_table(s_headers, s_rows, ["r", "l", "l", "r", "r", "r", "r", "l", "l"]))
    lines.append("")

    # Binary Header Audit
    lines.append("## 4. Live Binary Header Audit (`policy_*_latest.cvnn`)")
    b_headers = ["Port", "Major", "Tactical", "Diplo", "Civics", "Econ", "CS", "Barb"]
    b_rows = []
    for port in ports:
        pinfo = probe.get("ports", {}).get(str(port), {})
        bins = pinfo.get("binaries") or {}
        row = [str(port)]
        for role in ("major", "tactical", "diplo", "civics", "econ", "citystate", "barbarian"):
            bi = bins.get(role)
            if not bi:
                row.append("-")
                continue
            magic = bi.get("magic", "?")
            sz = _fmt_bytes(bi.get("bytes"))
            extra = ""
            if role == "major" and magic == "CVN4":
                extra = f" d={bi.get('d_e')} L={bi.get('n_ent_layers')} f={bi.get('ent_flags')}"
            elif role in ("tactical", "diplo"):
                extra = f" ds={bi.get('d_strat', 0)}"
            age = f" {bi['age_s']:.0f}s" if bi.get("age_s") is not None else ""
            row.append(f"{magic} {sz}{extra}{age}")
        b_rows.append(row)
    lines.append(_md_table(b_headers, b_rows, ["r"] + ["l"] * 7))
    lines.append("")

    # Latest Log Lines + debug_metrics.jsonl
    lines.append("## 5. Latest Log Telemetry & `debug_metrics.jsonl`")
    for port in ports:
        pinfo = probe.get("ports", {}).get(str(port), {})
        lines.append(f"### Port `:{port}` (`{pinfo.get('work_dir', '-')}`)")
        if pinfo.get("latest_major_line"):
            lines.append(f"- **major:** `{pinfo['latest_major_line']}`")
        if pinfo.get("latest_timing_line"):
            lines.append(f"- **timing:** `{pinfo['latest_timing_line']}`")
        if pinfo.get("latest_debug_lines"):
            for dl in pinfo["latest_debug_lines"]:
                lines.append(f"- **debug-metrics:** `{dl}`")
        tail = pinfo.get("debug_metrics_tail") or []
        if tail:
            lines.append(f"- **debug_metrics.jsonl (last):** `{json.dumps(tail[-1])[:240]}`")
        if not any(
            (pinfo.get("latest_major_line"), pinfo.get("latest_timing_line"), pinfo.get("latest_debug_lines"), tail)
        ):
            lines.append("- _No log/debug telemetry found._")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# MODE 2: Offline Harvest / Checkpoint X-Ray (<3s)
# ---------------------------------------------------------------------------
def _discover_arm_dirs(root: Path) -> List[Tuple[str, Path]]:
    """Discover either a single checkpoint dir or sorted multi-arm subdirs."""
    major_candidates = (
        "policy_major_ema.cvnn",
        "policy_major_latest.cvnn",
        "policy_major.cvnn",
        "policy_v4.cvnn",
        "policy_v3.cvnn",
    )
    if any((root / name).is_file() for name in major_candidates):
        return [(root.name, root)]
    arms: List[Tuple[str, Path]] = []
    for sub in sorted(root.iterdir()):
        if sub.is_dir() and any((sub / name).is_file() for name in major_candidates):
            arms.append((sub.name, sub))
    return arms


def _find_role_file(arm_dir: Path, role: str) -> Optional[Path]:
    if role == "major":
        names = (
            "policy_major_ema.cvnn",
            "policy_major_latest.cvnn",
            "policy_major.cvnn",
            "policy_v4.cvnn",
            "policy_v3.cvnn",
        )
    else:
        names = (
            f"policy_{role}_ema.cvnn",
            f"policy_{role}_latest.cvnn",
            f"policy_{role}.cvnn",
        )
    for nm in names:
        p = arm_dir / nm
        if p.is_file():
            return p
    return None


def _prepare_traj_context(traj_path: Path, max_rows: int = 0) -> Dict[str, Any]:
    """Read `.cvtraj` (or `COEV1BIN` `.bin`) ONCE and pre-build padded entity + GRU tensors."""
    import numpy as np
    import torch

    from civ_ai.civ5.models.major_v3 import build_plan_memory_group
    from civ_ai.civ5.models.major_v4 import (
        D_CITY,
        D_OPP,
        D_UNIT,
        K_CITY_MAX,
        K_OPP_MAX,
        K_UNIT_MAX,
    )
    from civ_ai.civ5.training.coev_episode_parser import COEV1_MAGIC, unpack_episode_coev1
    from civ_ai.civ5.training.dataset import TrajBatchV2, read_cvtraj_v2

    raw8 = traj_path.read_bytes()[:8]
    if raw8 == COEV1_MAGIC:
        ep = unpack_episode_coev1(traj_path.read_bytes())
        arr = ep["arrays"]
        n = int(arr["turn"].shape[0])
        nc = arr["num_cands"].astype(np.int32)
        flat_b = arr["flat_base"].astype(np.float32)
        flat_c = arr["flat_cands"].astype(np.float32)
        base_scores = np.zeros((n, 16), dtype=np.float32)
        cands = np.zeros((n, 16, 24), dtype=np.float32)
        cand_mask = np.zeros((n, 16), dtype=bool)
        off = 0
        for i in range(n):
            k = int(nc[i])
            base_scores[i, :k] = flat_b[off : off + k]
            cands[i, :k] = flat_c[off : off + k]
            cand_mask[i, :k] = True
            off += k
        batch = TrajBatchV2(
            turn=arr["turn"].astype(np.int32),
            player_id=arr["player_id"].astype(np.int32),
            civ_id=arr["civ_id"].astype(np.int64),
            hook_id=arr["hook_id"].astype(np.int64),
            num_cands=nc,
            chosen_idx=arr["chosen_idx"].astype(np.int64),
            temp=arr["temp"].astype(np.float32),
            log_prob=arr["log_prob"].astype(np.float32),
            z=arr["z"].astype(np.float32),
            m=arr["m"].astype(np.float32),
            s=arr["s"].astype(np.float32),
            base_scores=base_scores,
            cands=cands,
            cand_mask=cand_mask,
        )
    else:
        batch = read_cvtraj_v2(traj_path)

    n = len(batch)
    by_p: Dict[int, List[int]] = defaultdict(list)
    for idx, pid in enumerate(batch.player_id):
        by_p[int(pid)].append(idx)
    traj_indices: List[np.ndarray] = []
    for pid in sorted(by_p.keys()):
        arr_i = np.asarray(by_p[pid], dtype=np.int64)
        order = np.argsort(batch.turn[arr_i], kind="stable")
        traj_indices.append(arr_i[order])

    plan_group = build_plan_memory_group(batch.turn, traj_indices, num_steps=n, device=torch.device("cpu"))

    multi = np.flatnonzero(batch.num_cands > 1)
    if max_rows > 0 and len(multi) > max_rows:
        stride = max(1, len(multi) // max_rows)
        multi = multi[::stride][:max_rows]

    # Pre-pad ragged ENT1 snapshots into [U, K, D] tensors ONCE
    ent_city_t = ent_opp_t = ent_unit_t = ent_counts_t = ent_snap_all_t = ent_snap_multi_t = None
    has_entities = bool(batch.has_entities and batch.num_entity_snaps > 0)
    if has_entities:
        u_sz = int(batch.num_entity_snaps)
        c_pad = np.zeros((u_sz, K_CITY_MAX, D_CITY), dtype=np.float32)
        o_pad = np.zeros((u_sz, K_OPP_MAX, D_OPP), dtype=np.float32)
        u_pad = np.zeros((u_sz, K_UNIT_MAX, D_UNIT), dtype=np.float32)
        counts = np.zeros((u_sz, 3), dtype=np.int64)

        c_off = batch.ent_city_offsets
        o_off = batch.ent_opp_offsets
        u_off = batch.ent_unit_offsets
        c_flat = batch.ent_cities_flat
        o_flat = batch.ent_opps_flat
        u_flat = batch.ent_units_flat
        assert c_off is not None and o_off is not None and u_off is not None
        assert c_flat is not None and o_flat is not None and u_flat is not None

        for i in range(u_sz):
            cs, ce = int(c_off[i]), int(c_off[i + 1])
            nc = min(ce - cs, K_CITY_MAX)
            if nc > 0:
                c_pad[i, :nc] = c_flat[cs : cs + nc]
            os_, oe = int(o_off[i]), int(o_off[i + 1])
            no = min(oe - os_, K_OPP_MAX)
            if no > 0:
                o_pad[i, :no] = o_flat[os_ : os_ + no]
            us, ue = int(u_off[i]), int(u_off[i + 1])
            nu = min(ue - us, K_UNIT_MAX)
            if nu > 0:
                u_pad[i, :nu] = u_flat[us : us + nu]
            counts[i] = (nc, no, nu)

        ent_city_t = torch.from_numpy(c_pad)
        ent_opp_t = torch.from_numpy(o_pad)
        ent_unit_t = torch.from_numpy(u_pad)
        ent_counts_t = torch.from_numpy(counts)
        assert batch.step_to_snap is not None
        ent_snap_all_t = torch.from_numpy(batch.step_to_snap.astype(np.int64))
        ent_snap_multi_t = torch.from_numpy(batch.step_to_snap[multi].astype(np.int64))

    # Precompute base_centered on multi-cand rows
    base_m = batch.base_scores[multi]
    mask_m = batch.cand_mask[multi]
    b_masked = np.where(mask_m, base_m, -1e9)
    b_max = b_masked.max(axis=1, keepdims=True)
    b_cen = np.where(mask_m, np.clip(base_m - b_max, -3.5, 0.0), 0.0)

    return {
        "path": str(traj_path),
        "n_total": n,
        "n_multi": int(len(multi)),
        "has_entities": has_entities,
        "num_snaps": int(batch.num_entity_snaps),
        "multi": multi,
        "plan_group": plan_group,
        "s_all": torch.from_numpy(batch.s),
        "z_all": torch.from_numpy(batch.z),
        "civ_all": torch.from_numpy(batch.civ_id),
        "turn_all": torch.from_numpy(batch.turn),
        "hk_m_np": batch.hook_id[multi],
        "hk_m": torch.from_numpy(batch.hook_id[multi]),
        "civ_m": torch.from_numpy(batch.civ_id[multi]),
        "z_m": torch.from_numpy(batch.z[multi]),
        "s_m": torch.from_numpy(batch.s[multi]),
        "bs_m": torch.from_numpy(base_m),
        "cd_m": torch.from_numpy(batch.cands[multi]),
        "mk_m": torch.from_numpy(mask_m),
        "mk_m_np": mask_m,
        "b_cen_np": b_cen,
        "ent_city": ent_city_t,
        "ent_opp": ent_opp_t,
        "ent_unit": ent_unit_t,
        "ent_counts": ent_counts_t,
        "ent_snap_all": ent_snap_all_t,
        "ent_snap_multi": ent_snap_multi_t,
    }


def _compute_residual_and_ablation(
    base_cen: Any,
    mask: Any,
    logits_on: Any,
    logits_off: Optional[Any],
    hook_ids: Any,
    num_hooks: int,
) -> Dict[str, Any]:
    """Compute overall + per-hook base vs beta*delta, override%, base_swamped%, and causal ablation."""
    import numpy as np

    scaled_delta = np.where(mask, logits_on - base_cen, 0.0)
    k_arr = np.maximum(1, mask.sum(axis=1)).astype(np.float64)

    def _within_std(x: np.ndarray) -> np.ndarray:
        xm = np.where(mask, x, 0.0).astype(np.float64)
        mu = xm.sum(axis=1, keepdims=True) / k_arr[:, None]
        var = np.where(mask, (xm - mu) ** 2, 0.0).sum(axis=1) / k_arr
        return np.sqrt(np.maximum(0.0, var))

    std_base_row = _within_std(base_cen)
    std_sd_row = _within_std(scaled_delta)

    base_arg = np.argmax(np.where(mask, base_cen, -1e9), axis=1)
    delta_arg = np.argmax(np.where(mask, scaled_delta, -1e9), axis=1)
    logit_on_arg = np.argmax(np.where(mask, logits_on, -1e9), axis=1)

    nn_override_row = (logit_on_arg != base_arg).astype(np.float64)
    swamped_row = ((delta_arg != base_arg) & (logit_on_arg == base_arg)).astype(np.float64)

    has_abl = logits_off is not None
    if has_abl:
        dlog_abs = np.abs(logits_on - logits_off)
        logit_off_arg = np.argmax(np.where(mask, logits_off, -1e9), axis=1)
        flip_row = (logit_on_arg != logit_off_arg).astype(np.float64)
    else:
        dlog_abs = None
        flip_row = None

    def _agg(idxs: np.ndarray) -> Dict[str, Any]:
        cnt = int(len(idxs))
        if cnt == 0:
            return {"N": 0}
        sb = float(std_base_row[idxs].mean())
        ssd = float(std_sd_row[idxs].mean())
        res: Dict[str, Any] = {
            "N": cnt,
            "std_base": sb,
            "std_beta_delta": ssd,
            "ratio_std": float(ssd / max(1e-8, sb)),
            "override_pct": float(nn_override_row[idxs].mean() * 100.0),
            "base_swamped_pct": float(swamped_row[idxs].mean() * 100.0),
        }
        if has_abl and dlog_abs is not None and flip_row is not None:
            mk_sub = mask[idxs]
            dl_sub = dlog_abs[idxs][mk_sub]
            res["mean_abs_dlogit"] = float(dl_sub.mean()) if dl_sub.size > 0 else 0.0
            res["max_abs_dlogit"] = float(dl_sub.max()) if dl_sub.size > 0 else 0.0
            res["action_flip_pct"] = float(flip_row[idxs].mean() * 100.0)
        return res

    all_idx = np.arange(len(hook_ids), dtype=np.int64)
    per_hook: Dict[int, Dict[str, Any]] = {}
    for h in range(num_hooks):
        h_idx = np.flatnonzero(hook_ids == h)
        if len(h_idx) > 0:
            per_hook[h] = _agg(h_idx)

    return {
        "has_ablation": has_abl,
        "overall": _agg(all_idx),
        "per_hook": per_hook,
    }


def _inspect_arm_offline(arm_name: str, arm_dir: Path, traj_ctx: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    import numpy as np
    import torch

    from civ_ai.civ5.models.civics import load_civics_cvnn
    from civ_ai.civ5.models.diplo import load_diplo_cvnn
    from civ_ai.civ5.models.econ import load_econ_cvnn
    from civ_ai.civ5.models.major_v3 import (
        BETA_MAX,
        BETA_MIN,
        CivNeuralPolicyNetV3,
        load_cvnn_v3,
    )
    from civ_ai.civ5.models.major_v4 import (
        CivNeuralPolicyNetV4,
        load_cvn4,
    )
    from civ_ai.civ5.models.minors_coev import (
        BRNN_MAGIC,
        CSNN_MAGIC,
        CoEvRolePolicyNet,
        load_cvnn_role,
    )
    from civ_ai.civ5.models.tactical import load_tactical_cvnn

    arm_res: Dict[str, Any] = {
        "arm": arm_name,
        "dir": str(arm_dir),
        "major": {},
        "major_hooks": [],
        "specialists": {},
        "ablation": None,
        "log": None,
        "red_flags": [],
    }

    p_maj = _find_role_file(arm_dir, "major")
    if p_maj is None:
        arm_res["red_flags"].append({"code": "MISSING_MAJOR", "scope": arm_name, "detail": "no policy_major*.cvnn"})
        return arm_res

    hdr = inspect_cvnn_header(p_maj, check_nan=True)
    magic = hdr.get("magic")
    num_hooks = int(hdr.get("hooks") or 7)
    if hdr.get("nonfinite_count", 0) > 0:
        arm_res["red_flags"].append(
            {
                "code": "NAN_WEIGHTS",
                "scope": f"{arm_name}/major",
                "detail": f"nan={hdr.get('nan_count', 0)} inf={hdr.get('inf_count', 0)}",
            }
        )

    model: Any = None
    if magic == "CVN4":
        model = CivNeuralPolicyNetV4(
            num_hooks=num_hooks,
            num_civs=int(hdr["num_civs"]),
            d_civ=int(hdr["d_civ"]),
            d_z=int(hdr["d_z"]),
            d_m=int(hdr["d_m"]),
            d_s=int(hdr["d_s"]),
            d_c=int(hdr["d_c"]),
            d_h=int(hdr["d_h"]),
            d_ff=int(hdr["d_ff"]),
            num_blocks=int(hdr["num_blocks"]),
            d_p=int(hdr["d_p"]),
            attn_heads=int(hdr["attn_heads"]),
            attn_dim=int(hdr["attn_dim"]),
            d_e=int(hdr["d_e"]),
            n_ent_heads=int(hdr["n_ent_heads"]),
            n_ent_layers=int(hdr["n_ent_layers"]),
            n_pma_seeds=int(hdr["n_pma_seeds"]),
            d_ffn=int(hdr["d_ffn"]),
            ent_flags=int(hdr["ent_flags"]),
        )
        load_cvn4(model, p_maj)
    elif magic == "CVN3":
        model = CivNeuralPolicyNetV3(
            num_hooks=num_hooks,
            num_civs=int(hdr["num_civs"]),
            d_civ=int(hdr["d_civ"]),
            d_z=int(hdr["d_z"]),
            d_m=int(hdr["d_m"]),
            d_s=int(hdr["d_s"]),
            d_c=int(hdr["d_c"]),
            d_h=int(hdr["d_h"]),
            d_ff=int(hdr["d_ff"]),
            num_blocks=int(hdr["num_blocks"]),
            d_p=int(hdr["d_p"]),
            attn_heads=int(hdr["attn_heads"]),
            attn_dim=int(hdr["attn_dim"]),
        )
        load_cvnn_v3(model, p_maj)
    else:
        arm_res["red_flags"].append(
            {"code": "BAD_MAGIC", "scope": f"{arm_name}/major", "detail": f"unsupported magic {magic!r}"}
        )
        return arm_res

    model.eval()
    gamma_attn = float(model.cand_attn.gamma_attn.item())
    gamma_ce: Optional[float] = None
    max_w_ent_trunk: Optional[float] = None
    max_w_me: Optional[float] = None
    max_w_dist: Optional[float] = None

    if magic == "CVN4":
        gamma_ce = float(model.cand_ent_attn.gamma_ce.item())
        max_w_ent_trunk = float(model.ent_trunk_proj.weight.detach().abs().max().item())
        max_w_me = float(
            max(
                model.ent_gru_gate.weight.detach().abs().max().item(),
                model.ent_gru_cand.weight.detach().abs().max().item(),
            )
        )
        w_dists = [
            float(layer.w_dist.detach().abs().max().item())
            for layer in model.entity_encoder.layers
            if getattr(layer, "w_dist", None) is not None
        ]
        if w_dists:
            max_w_dist = max(w_dists)

    arm_res["major"] = {
        "file": p_maj.name,
        "magic": magic,
        "bytes": hdr["bytes"],
        "hooks": num_hooks,
        "d_e": hdr.get("d_e"),
        "n_ent_layers": hdr.get("n_ent_layers"),
        "ent_flags": hdr.get("ent_flags"),
        "gamma_attn": gamma_attn,
        "gamma_ce": gamma_ce,
        "max_w_ent_trunk": max_w_ent_trunk,
        "max_w_me": max_w_me,
        "max_w_dist": max_w_dist,
        "nonfinite_count": hdr.get("nonfinite_count", 0),
    }

    # Per-hook major beta & weight norms
    beta_raw = model.beta.detach().cpu().numpy()
    beta_eff = model.beta.clamp(BETA_MIN, BETA_MAX).detach().cpu().numpy()
    for i, h in enumerate(model.hooks):
        nm = MAJOR_HOOK_NAMES[i] if i < len(MAJOR_HOOK_NAMES) else f"H{i}"
        wc = float(np.linalg.norm(h.cand_proj.weight.detach().cpu().numpy()))
        wo = float(np.linalg.norm(h.out_proj.weight.detach().cpu().numpy()))
        b_val = float(beta_eff[i])
        b_raw_val = float(beta_raw[i])
        pin = _beta_pin_flag("major", b_val)
        if pin:
            arm_res["red_flags"].append(
                {"code": pin, "scope": f"{arm_name}/major/H{i}({nm})", "detail": f"beta={b_val:.4f}"}
            )
        arm_res["major_hooks"].append(
            {
                "hook_id": i,
                "name": nm,
                "beta": b_val,
                "beta_raw": b_raw_val,
                "norm_W_c": wc,
                "norm_w_out": wo,
                "flag": pin,
            }
        )

    # Specialists header + beta/weight norms
    for role in SPECIALIST_ROLES:
        p_sp = _find_role_file(arm_dir, role)
        if p_sp is None:
            continue
        shdr = inspect_cvnn_header(p_sp, check_nan=True)
        if shdr.get("nonfinite_count", 0) > 0:
            arm_res["red_flags"].append(
                {
                    "code": "NAN_WEIGHTS",
                    "scope": f"{arm_name}/{role}",
                    "detail": f"nan={shdr.get('nan_count', 0)} inf={shdr.get('inf_count', 0)}",
                }
            )
        sp_mod = None
        try:
            if role == "tactical":
                sp_mod = load_tactical_cvnn(p_sp)
            elif role == "diplo":
                sp_mod = load_diplo_cvnn(p_sp)
            elif role == "civics":
                sp_mod = load_civics_cvnn(p_sp)
            elif role == "econ":
                sp_mod = load_econ_cvnn(p_sp)
            elif role == "citystate":
                sp_mod = CoEvRolePolicyNet(num_hooks=int(shdr.get("hooks") or 2), magic=CSNN_MAGIC)
                load_cvnn_role(sp_mod, p_sp)
            elif role == "barbarian":
                sp_mod = CoEvRolePolicyNet(num_hooks=int(shdr.get("hooks") or 1), magic=BRNN_MAGIC)
                load_cvnn_role(sp_mod, p_sp)
        except Exception as e:
            arm_res["specialists"][role] = {
                "file": p_sp.name,
                "magic": shdr.get("magic"),
                "bytes": shdr.get("bytes"),
                "d_strat": shdr.get("d_strat", 0),
                "nonfinite_count": shdr.get("nonfinite_count", 0),
                "load_error": str(e),
            }
            continue

        sp_hooks: List[Dict[str, Any]] = []
        sp_beta = sp_mod.beta.detach().cpu().numpy()
        snames = SPEC_HOOK_NAMES.get(role, ())
        file_hooks = int(shdr.get("hooks") or len(sp_mod.hooks))
        for i in range(min(file_hooks, len(sp_mod.hooks))):
            h = sp_mod.hooks[i]
            nm = snames[i] if i < len(snames) else f"{role[:2].upper()}H{i}"
            wc = float(np.linalg.norm(h.cand_proj.weight.detach().cpu().numpy()))
            wo = float(np.linalg.norm(h.out_proj.weight.detach().cpu().numpy()))
            bv = float(sp_beta[i])
            pin = _beta_pin_flag(role, bv)
            if pin:
                arm_res["red_flags"].append(
                    {"code": pin, "scope": f"{arm_name}/{role}/{nm}", "detail": f"beta={bv:.4f}"}
                )
            sp_hooks.append(
                {
                    "hook_id": i,
                    "name": nm,
                    "beta": bv,
                    "norm_W_c": wc,
                    "norm_w_out": wo,
                    "flag": pin,
                }
            )
        w_strat_norm = None
        if hasattr(sp_mod, "strat_proj") and sp_mod.strat_proj is not None:
            w_strat_norm = float(np.linalg.norm(sp_mod.strat_proj.weight.detach().cpu().numpy()))

        arm_res["specialists"][role] = {
            "file": p_sp.name,
            "magic": shdr.get("magic"),
            "version": shdr.get("version"),
            "bytes": shdr.get("bytes"),
            "hooks": shdr.get("hooks"),
            "d_strat": int(shdr.get("d_strat") or 0),
            "norm_W_strat": w_strat_norm,
            "nonfinite_count": shdr.get("nonfinite_count", 0),
            "hook_stats": sp_hooks,
        }

    # Causal Entity Ablation + Residual Analysis on --traj
    if traj_ctx is not None and traj_ctx["n_multi"] > 0:
        with torch.inference_mode():
            multi = traj_ctx["multi"]
            plan_group = traj_ctx["plan_group"]
            if magic == "CVN4" and traj_ctx["has_entities"]:
                enc = model.encode_entities(
                    traj_ctx["ent_city"],
                    traj_ctx["ent_opp"],
                    traj_ctx["ent_unit"],
                    traj_ctx["ent_counts"],
                )
                m32_on = model.unroll_plan_memory(
                    traj_ctx["s_all"],
                    traj_ctx["z_all"],
                    traj_ctx["civ_all"],
                    plan_group=plan_group,
                    encoded_entities=enc,
                    ent_snap_idx=traj_ctx["ent_snap_all"],
                )
                logits_on_t, _, _ = model(
                    traj_ctx["hk_m"],
                    traj_ctx["civ_m"],
                    traj_ctx["z_m"],
                    m32_on[multi],
                    traj_ctx["s_m"],
                    traj_ctx["bs_m"],
                    traj_ctx["cd_m"],
                    cand_mask=traj_ctx["mk_m"],
                    sparse_hooks=True,
                    compute_value=False,
                    encoded_entities=enc,
                    ent_snap_idx=traj_ctx["ent_snap_multi"],
                )
                # Entities ablated: encoded_entities=None disables all 3 causal entity pathways
                m32_off = model.unroll_plan_memory(
                    traj_ctx["s_all"],
                    traj_ctx["z_all"],
                    traj_ctx["civ_all"],
                    plan_group=plan_group,
                    encoded_entities=None,
                )
                logits_off_t, _, _ = model(
                    traj_ctx["hk_m"],
                    traj_ctx["civ_m"],
                    traj_ctx["z_m"],
                    m32_off[multi],
                    traj_ctx["s_m"],
                    traj_ctx["bs_m"],
                    traj_ctx["cd_m"],
                    cand_mask=traj_ctx["mk_m"],
                    sparse_hooks=True,
                    compute_value=False,
                    encoded_entities=None,
                )
                logits_on = logits_on_t.cpu().numpy()
                logits_off = logits_off_t.cpu().numpy()
            else:
                m32 = model.unroll_plan_memory(
                    traj_ctx["s_all"],
                    traj_ctx["z_all"],
                    traj_ctx["civ_all"],
                    plan_group=plan_group,
                )
                logits_on_t, _, _ = model(
                    traj_ctx["hk_m"],
                    traj_ctx["civ_m"],
                    traj_ctx["z_m"],
                    m32[multi],
                    traj_ctx["s_m"],
                    traj_ctx["bs_m"],
                    traj_ctx["cd_m"],
                    cand_mask=traj_ctx["mk_m"],
                    sparse_hooks=True,
                    compute_value=False,
                )
                logits_on = logits_on_t.cpu().numpy()
                logits_off = None

        abl = _compute_residual_and_ablation(
            traj_ctx["b_cen_np"],
            traj_ctx["mk_m_np"],
            logits_on,
            logits_off,
            traj_ctx["hk_m_np"],
            num_hooks,
        )
        arm_res["ablation"] = abl
        if abl.get("has_ablation"):
            ov = abl["overall"]
            if ov.get("action_flip_pct", 0.0) < 2.0:
                arm_res["red_flags"].append(
                    {
                        "code": "DEAD_ENTITY_BRANCH",
                        "scope": f"{arm_name}/major",
                        "detail": (
                            f"overall action_flip%={ov.get('action_flip_pct', 0.0):.2f}% < 2.0% "
                            f"(mean|dL|={ov.get('mean_abs_dlogit', 0.0):.4f})"
                        ),
                    }
                )

    # Log curve summary
    logs = sorted(arm_dir.glob("*.log"))
    if logs:
        log_summary = parse_training_log(logs[-1])
        arm_res["log"] = log_summary
        tot_u = int(log_summary.get("total_updates") or 0)
        if tot_u >= 10:
            sp_upds = log_summary.get("spec_updates") or {}
            silent = [
                r
                for r in ("tactical", "diplo", "civics", "citystate", "barbarian")
                if int(sp_upds.get(r, 0)) == 0
            ]
            if silent:
                arm_res["red_flags"].append(
                    {
                        "code": "SILENT_BRAIN",
                        "scope": f"{arm_name}/log",
                        "detail": f"{','.join(silent)} had 0 updates across {tot_u} major updates",
                    }
                )

    return arm_res


def render_harvest_report(
    harvest_dir: Path,
    arms: List[Dict[str, Any]],
    traj_ctx: Optional[Dict[str, Any]],
    elapsed_s: float,
) -> str:
    now_str = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines: List[str] = []
    lines.append(f"# Offline Checkpoint X-Ray — `{harvest_dir}`")
    traj_note = (
        f" | Traj: `{Path(traj_ctx['path']).name}` ({traj_ctx['n_multi']}/{traj_ctx['n_total']} multi-cand, "
        f"ENT1={traj_ctx['num_snaps']} snaps)"
        if traj_ctx is not None
        else " | Traj: _none_"
    )
    lines.append(f"_Generated {now_str} | Runtime: **{elapsed_s:.2f}s** | Arms: **{len(arms)}**{traj_note}_")
    lines.append("")

    # 1. Red Flags
    all_flags = [f for a in arms for f in a.get("red_flags", [])]
    lines.append("## 1. Red Flags & Alerts")
    if not all_flags:
        lines.append("**ALL CLEAR** — zero NaNs, zero pinned betas, zero dead entity branches, zero silent brains.")
    else:
        for f in all_flags:
            lines.append(f"- **[{f['code']}]** `{f['scope']}` — {f['detail']}")
    lines.append("")

    # 2. Header & Weight Health Table
    lines.append("## 2. Header & Weight Health")
    h_cols = [
        "Arm",
        "Magic",
        "Bytes",
        "H",
        "d_e",
        "L",
        "Flags",
        "g_attn",
        "g_ce",
        "max|W_ent|",
        "max|w_dist|",
        "NaN",
        "Specialists (size / d_strat)",
    ]
    h_rows = []
    for a in arms:
        m = a.get("major") or {}
        sp_parts = []
        for role in SPECIALIST_ROLES:
            si = (a.get("specialists") or {}).get(role)
            if not si:
                continue
            tag = role[:2] if role != "citystate" else "cs"
            if role == "tactical":
                tag = "ta"
            elif role == "diplo":
                tag = "dp"
            elif role == "civics":
                tag = "cf"
            elif role == "econ":
                tag = "ec"
            elif role == "barbarian":
                tag = "br"
            ds = si.get("d_strat", 0)
            ds_s = f"/ds{ds}" if role in ("tactical", "diplo") else ""
            nan_s = "!" if si.get("nonfinite_count", 0) > 0 else ""
            sp_parts.append(f"{tag}:{si.get('bytes', 0)//1000}k{ds_s}{nan_s}")
        ent_f = _fmt_flags_v4(int(m["ent_flags"])) if m.get("ent_flags") is not None else "-"
        nan_ok = "OK" if m.get("nonfinite_count", 0) == 0 else f"NaN:{m.get('nonfinite_count')}"
        h_rows.append(
            [
                a["arm"],
                str(m.get("magic", "-")),
                f"{m.get('bytes', 0):,}",
                str(m.get("hooks", "-")),
                str(m["d_e"]) if m.get("d_e") is not None else "-",
                str(m["n_ent_layers"]) if m.get("n_ent_layers") is not None else "-",
                ent_f,
                _fmt_f(m.get("gamma_attn"), "+.4f"),
                _fmt_f(m.get("gamma_ce"), "+.4f"),
                _fmt_f(m.get("max_w_ent_trunk"), ".4f"),
                _fmt_f(m.get("max_w_dist"), ".4f"),
                nan_ok,
                " ".join(sp_parts) if sp_parts else "-",
            ]
        )
    lines.append(
        _md_table(
            h_cols,
            h_rows,
            ["l", "l", "r", "r", "r", "r", "l", "r", "r", "r", "r", "l", "l"],
        )
    )
    lines.append("")

    # 3. Per-Hook beta & Weight Norm Matrix (H0..H7)
    lines.append("## 3. Per-Hook `beta` & Weight Norm Matrix (`H0..H7`)")
    max_hooks = max((len(a.get("major_hooks", [])) for a in arms), default=7)
    b_cols = ["Hook"] + [a["arm"] for a in arms]
    b_rows = []
    for h_idx in range(max_hooks):
        nm = MAJOR_HOOK_NAMES[h_idx] if h_idx < len(MAJOR_HOOK_NAMES) else f"H{h_idx}"
        row = [f"H{h_idx} {nm}"]
        for a in arms:
            hooks = a.get("major_hooks", [])
            if h_idx >= len(hooks):
                row.append("-")
                continue
            hs = hooks[h_idx]
            flag = f" **{hs['flag']}**" if hs["flag"] else ""
            row.append(f"b={hs['beta']:.3f} Wc={hs['norm_W_c']:.2f} wo={hs['norm_w_out']:.2f}{flag}")
        b_rows.append(row)
    lines.append(_md_table(b_cols, b_rows, ["l"] + ["l"] * len(arms)))
    lines.append("")

    # Compact Specialist beta & pinning table
    lines.append("### Specialist `beta` & Pinning Audit")
    sp_cols = ["Arm", "Tactical (<=0.79)", "Diplo (<=0.79)", "Civics (<=0.79)", "CS (0.51..1.48)", "Barb (0.51..1.48)"]
    has_econ = any("econ" in (a.get("specialists") or {}) for a in arms)
    if has_econ:
        sp_cols.insert(4, "Econ (<=0.79)")
    sp_rows = []
    role_order = ["tactical", "diplo", "civics"] + (["econ"] if has_econ else []) + ["citystate", "barbarian"]
    for a in arms:
        row = [a["arm"]]
        for role in role_order:
            si = (a.get("specialists") or {}).get(role)
            if not si or not si.get("hook_stats"):
                row.append("-")
                continue
            parts = []
            for hs in si["hook_stats"]:
                tag = "!" if hs["flag"] else ""
                parts.append(f"{hs['beta']:.2f}{tag}")
            row.append("/".join(parts))
        sp_rows.append(row)
    lines.append(_md_table(sp_cols, sp_rows, ["l"] * len(sp_cols)))
    lines.append("")

    # 4. Per-Hook Causal Entity Ablation & Residual Authority
    if traj_ctx is not None:
        lines.append("## 4. Per-Hook Causal Entity Ablation & Residual Authority")
        ov_cols = [
            "Arm",
            "N",
            "mean|dL|",
            "max|dL|",
            "flip%",
            "std(base)",
            "std(b*d)",
            "ratio",
            "override%",
            "swamped%",
        ]
        ov_rows = []
        for a in arms:
            abl = a.get("ablation") or {}
            ov = abl.get("overall") or {}
            ov_rows.append(
                [
                    a["arm"],
                    str(ov.get("N", 0)),
                    _fmt_f(ov.get("mean_abs_dlogit"), ".4f"),
                    _fmt_f(ov.get("max_abs_dlogit"), ".4f"),
                    _fmt_pct(ov.get("action_flip_pct")),
                    _fmt_f(ov.get("std_base"), ".3f"),
                    _fmt_f(ov.get("std_beta_delta"), ".3f"),
                    _fmt_f(ov.get("ratio_std"), ".2f"),
                    _fmt_pct(ov.get("override_pct")),
                    _fmt_pct(ov.get("base_swamped_pct")),
                ]
            )
        lines.append("### Overall Summary")
        lines.append(_md_table(ov_cols, ov_rows, ["l", "r", "r", "r", "r", "r", "r", "r", "r", "r"]))
        lines.append("")

        lines.append("### Per-Hook Breakdown (`H0..H7`)")
        ph_cols = [
            "Arm",
            "Hook",
            "N",
            "mean|dL|",
            "max|dL|",
            "flip%",
            "std(base)",
            "std(b*d)",
            "override%",
            "swamped%",
        ]
        ph_rows = []
        for a in arms:
            abl = a.get("ablation") or {}
            per_h = abl.get("per_hook") or {}
            for h_idx in sorted(per_h.keys()):
                st = per_h[h_idx]
                nm = MAJOR_HOOK_NAMES[h_idx] if h_idx < len(MAJOR_HOOK_NAMES) else f"H{h_idx}"
                ph_rows.append(
                    [
                        a["arm"],
                        f"H{h_idx} {nm}",
                        str(st.get("N", 0)),
                        _fmt_f(st.get("mean_abs_dlogit"), ".4f"),
                        _fmt_f(st.get("max_abs_dlogit"), ".4f"),
                        _fmt_pct(st.get("action_flip_pct")),
                        _fmt_f(st.get("std_base"), ".3f"),
                        _fmt_f(st.get("std_beta_delta"), ".3f"),
                        _fmt_pct(st.get("override_pct")),
                        _fmt_pct(st.get("base_swamped_pct")),
                    ]
                )
        lines.append(_md_table(ph_cols, ph_rows, ["l", "l", "r", "r", "r", "r", "r", "r", "r", "r"]))
        lines.append("")

    # 5. Training Log Curve Summary
    has_logs = any(a.get("log") and a["log"].get("total_updates", 0) > 0 for a in arms)
    if has_logs:
        lines.append("## 5. Training Log Curve Summary (`start -> mid -> end`)")
        l_cols = [
            "Arm",
            "Upds",
            "Step(s)",
            "ev_w",
            "ev_s",
            "kl_f",
            "kl_e",
            "aux",
            "hard_wr",
            "Rung",
            "Specs (T/D/C/CS/B)",
        ]
        l_rows = []
        for a in arms:
            lg = a.get("log")
            if not lg or not lg.get("total_updates"):
                l_rows.append([a["arm"], "0"] + ["-"] * 9)
                continue
            s, m, e = lg["start"], lg["mid"], lg["end"]

            def _curve(key: str, fmt: str) -> str:
                return f"{_fmt_f(s.get(key), fmt)}->{_fmt_f(m.get(key), fmt)}->{_fmt_f(e.get(key), fmt)}"

            sp = lg.get("spec_updates") or {}
            sp_s = "/".join(str(sp.get(r, 0)) for r in ("tactical", "diplo", "civics", "citystate", "barbarian"))
            l_rows.append(
                [
                    a["arm"],
                    str(lg["total_updates"]),
                    _fmt_f(lg.get("avg_step_s"), ".1f"),
                    _curve("ev_w", ".2f"),
                    _curve("ev_s", ".2f"),
                    _curve("kl_f", ".3f"),
                    _curve("kl_e", ".4f"),
                    _curve("aux", ".4f"),
                    _curve("hard_wr", ".3f"),
                    f"{s.get('rung', '-')}->{e.get('rung', '-')}",
                    sp_s,
                ]
            )
        lines.append(_md_table(l_cols, l_rows, ["l", "r", "r", "l", "l", "l", "l", "l", "l", "l", "l"]))
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="One-Command Live & Offline Wave Diagnostic Dashboard for Civ V RL."
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", type=str, help="Learner VM IP or user@IP for single-SSH live wave X-ray.")
    mode.add_argument("--harvest", type=str, help="Local harvested wave dir or single checkpoint dir.")

    # Mode 1 options
    ap.add_argument("--ports", type=str, default=DEFAULT_PORTS, help=f"Comma-separated learner ports (default: {DEFAULT_PORTS}).")
    ap.add_argument("--ssh-key", type=str, default=DEFAULT_SSH_KEY, help=f"SSH private key path (default: {DEFAULT_SSH_KEY}).")
    ap.add_argument("--ssh-user", type=str, default=DEFAULT_SSH_USER, help=f"SSH username when --live has no user@ prefix (default: {DEFAULT_SSH_USER}).")
    ap.add_argument("--ssh-timeout", type=int, default=8, help="SSH connect/read timeout in seconds (default: 8).")

    # Mode 2 options
    ap.add_argument("--traj", type=str, default=None, help="Optional .cvtraj (with ENT1) or COEV1BIN .bin for causal ablation & residual audit.")
    ap.add_argument("--max-rows", type=int, default=0, help="Optional max multi-candidate rows to evaluate from --traj (0 = all).")

    # Outputs
    ap.add_argument("--tag", type=str, default=None, help="Optional report tag (auto-sets --out-md to experiments/debug_report_<tag>.md if --out-md omitted).")
    ap.add_argument("--out-md", type=str, default=None, help="Write Markdown diagnostic report to this path.")
    ap.add_argument("--out-json", type=str, default=None, help="Optional path to write full JSON diagnostic payload.")

    args = ap.parse_args(argv)
    t0 = time.perf_counter()

    out_md_path: Optional[Path] = None
    if args.out_md:
        out_md_path = Path(args.out_md)
    elif args.tag:
        out_md_path = Path("experiments") / f"debug_report_{args.tag}.md"

    if args.live:
        ports = [int(p.strip()) for p in args.ports.split(",") if p.strip()]
        probe = _run_live_probe(
            learner_ip=args.live.strip(),
            ports=ports,
            ssh_key=args.ssh_key,
            ssh_user=args.ssh_user,
            timeout_s=args.ssh_timeout,
        )
        flags = _evaluate_live_red_flags(probe, ports)
        md = render_live_report(probe, ports, flags)
        payload: Dict[str, Any] = {
            "mode": "live",
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "ports": ports,
            "red_flags": flags,
            "probe": probe,
        }
    else:
        harvest_dir = Path(args.harvest).expanduser()
        if not harvest_dir.exists():
            print(f"ERROR: harvest directory not found: {harvest_dir}", file=sys.stderr)
            return 2
        arm_dirs = _discover_arm_dirs(harvest_dir)
        if not arm_dirs:
            print(f"ERROR: no policy_major*.cvnn checkpoints discovered under: {harvest_dir}", file=sys.stderr)
            return 2

        traj_ctx: Optional[Dict[str, Any]] = None
        if args.traj:
            traj_p = Path(args.traj).expanduser()
            if not traj_p.is_file():
                print(f"ERROR: trajectory file not found: {traj_p}", file=sys.stderr)
                return 2
            traj_ctx = _prepare_traj_context(traj_p, max_rows=args.max_rows)

        arms_data = [_inspect_arm_offline(name, d, traj_ctx) for name, d in arm_dirs]
        elapsed_s = time.perf_counter() - t0
        md = render_harvest_report(harvest_dir, arms_data, traj_ctx, elapsed_s)
        payload = {
            "mode": "harvest",
            "harvest_dir": str(harvest_dir),
            "traj": args.traj,
            "elapsed_s": round(elapsed_s, 3),
            "red_flags": [f for a in arms_data for f in a.get("red_flags", [])],
            "arms": arms_data,
        }

    print(md)
    if out_md_path is not None:
        out_md_path.parent.mkdir(parents=True, exist_ok=True)
        out_md_path.write_text(md, encoding="utf-8")
        print(f"\n[inspect_wave_debug] wrote Markdown report -> {out_md_path} ({time.perf_counter() - t0:.2f}s)")
    if args.out_json:
        jp = Path(args.out_json)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        print(f"[inspect_wave_debug] wrote JSON report -> {jp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
