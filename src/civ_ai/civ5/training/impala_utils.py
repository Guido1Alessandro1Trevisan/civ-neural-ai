#!/usr/bin/env python3
"""Production Async IMPALA Learner Server for Civ V Neural Policy v2.

Designed for continuous streaming training on `civ5-rl-gpu-v2` (4x L4 GPU / CUDA BF16,
also supports `mps` and `cpu`) fed by up to 600 vCPUs of Spot VM actor fleets with
zero batch barriers.

HTTP API (stdlib `http.server.ThreadingHTTPServer` on `0.0.0.0:8765`):
  - `GET /weights.cvnn`: serves latest atomic v2 `.cvnn` bytes (779,952 B) from RAM
    with header `X-Policy-Version: <ver>` (<1 ms). Supports `X-Have-Version` -> 304.
  - `GET /status`: returns JSON metrics:
    `{policy_version, games_received, steps_trained, updates_done, games_per_min,
      ev_win, ev_shp, bckl, clip_frac, asi, turns, target_games, done, ...}`
  - `POST /game`: accepts a gzipped or raw tar archive of one finished game
    (`traj_v2.cvtraj`, `summary.csv`, optional `wars.csv`, `events.csv`, `job.json`),
    parses it in a background parser thread pool using `civ_ai.civ5.training.dataset`, and
    pushes the parsed trajectory + returns into a thread-safe ring buffer.
    Returns `410 Gone` once `--target-games` is reached (or shutdown is triggered).

Continuous Learner Loop:
  - Runs concurrently on GPU with HTTP ingest.
  - As soon as `>= --min-batch-games` (default 32) fresh games arrive, moves the
    batch onto GPU, computes off-policy clipped PPO + V-trace-style importance ratio
    clipping (`--clip-rho`, default 1.5) + MoDA quality-gated style rewards (hard
    no-flip guard) + KL anchor to `bc.cvnn`, runs `--epochs` (default 2) of direct
    GPU tensor-sliced updates (`--batch-size`, default 2048), exports atomic
    `latest.cvnn` in memory + disk, and increments `policy_version`.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import contextlib
import csv
import gzip
import io
import json
import math
import multiprocessing
import os
import signal
import sys
import tarfile
import tempfile
import threading
import time
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from civ_ai.civ5.training.dataset import (
    TrajBatchV2,
    anneal_alpha,
    compute_decomposed_returns_v2,
    parse_game_outcomes_v2,
    read_cvtraj_v2,
)
from civ_ai.civ5.models.major_v2 import (
    ARCHETYPES_10D,
    CVNN_MAGIC,
    CVNN_VERSION,
    D_S_EMPIRE,
    D_Z,
    HEADER_STRUCT_V2,
    NUM_HOOKS,
    CivNeuralPolicyNetV2,
    expected_cvnn_v2_num_floats,
    export_cvnn_v2,
)
from civ_ai.civ5.training.rl_ops import (
    _safe_quantile,
    _standardize_per_hook,
    anneal_moda_quantile,
    explained_variance,
    load_weights_into_v2,
    masked_kl_div,
    masked_log_probs_and_entropy,
)

EXPECTED_CVNN_BYTES = HEADER_STRUCT_V2.size + expected_cvnn_v2_num_floats() * 4

_ARCH10_NAMES = list(ARCHETYPES_10D.keys())
_ARCH10_MAT = np.stack([ARCHETYPES_10D[k] for k in _ARCH10_NAMES], axis=0)
_ASI_METRIC_KEYS = (
    "cities", "sci", "pop", "mil", "naval", "techs", "wars",
    "gold", "wonders", "policies", "tall", "faith", "cs", "caps",
)
_ASI_SIGNATURE_AXES = {
    "Warmonger": ("mil", "wars", "caps"),
    "ScienceTurtle": ("sci", "techs"),
    "NavalRaider": ("naval",),
    "WideExpander": ("cities", "pop"),
    "DiploGold": ("gold",),
    "WonderCulture": ("wonders", "policies"),
    "OpportunistBackstabber": ("caps", "wars"),
    "DefensiveFortress": ("tall", "mil"),
    "FaithZealot": ("faith", "wonders"),
    "CityStatePatron": ("cs", "gold"),
}


def _log(*args: Any) -> None:
    print(time.strftime("[%H:%M:%S]"), "[learner]", *args, file=sys.stderr, flush=True)


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or val == "":
        return default
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def parse_games_curriculum(spec: Optional[str]) -> List[Tuple[int, int]]:
    """Parse game-count turn curriculum like '0:150,500:200,1500:250'."""
    if not spec or not spec.strip():
        return []
    stages: List[Tuple[int, int]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"Invalid curriculum stage {part!r}; expected 'games:turns'")
        g_s, t_s = part.split(":", 1)
        stages.append((int(g_s.strip()), int(t_s.strip())))
    stages.sort(key=lambda x: x[0])
    return stages


def turns_for_games(games_received: int, curriculum: Sequence[Tuple[int, int]], fallback: int = 150) -> int:
    turns = int(fallback)
    for threshold, stage_turns in curriculum:
        if games_received >= threshold:
            turns = int(stage_turns)
        else:
            break
    return turns


# ---------------------------------------------------------------------------
# In-Memory .cvnn v2 Serialization (Zero Disk I/O in HTTP Hot Path)
# ---------------------------------------------------------------------------
def serialize_cvnn_v2_bytes(model: CivNeuralPolicyNetV2) -> bytes:
    """Serialize policy weights of `model` to exact v2 `.cvnn` bytes (779,952 B) in RAM."""
    m = model
    while hasattr(m, "_orig_mod") or hasattr(m, "module"):
        m = m._orig_mod if hasattr(m, "_orig_mod") else m.module
    header = HEADER_STRUCT_V2.pack(
        CVNN_MAGIC,
        CVNN_VERSION,
        m.num_hooks,
        m.num_civs,
        m.d_civ,
        m.d_z,
        m.d_m,
        m.d_s,
        m.d_c,
        m.d_h,
        m.d_p,
        m.attn_heads,
        m.attn_dim,
    )

    arrays: List[np.ndarray] = []

    def push(t: torch.Tensor, expected_shape: Tuple[int, ...]) -> None:
        arr = t.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
        if arr.shape != expected_shape:
            raise ValueError(f"Expected tensor shape {expected_shape}, got {arr.shape}")
        arrays.append(arr.reshape(-1))

    d_in_m = D_S_EMPIRE + m.d_z + m.d_civ + m.d_m
    d_in_s = m.d_s + m.d_m + m.d_civ

    push(m.beta, (m.num_hooks,))
    push(m.civ_emb.weight, (m.num_civs, m.d_civ))
    push(m.plan_gru.gate_proj.weight, (m.d_m, d_in_m))
    push(m.plan_gru.gate_proj.bias, (m.d_m,))
    push(m.plan_gru.cand_proj.weight, (m.d_m, d_in_m))
    push(m.plan_gru.cand_proj.bias, (m.d_m,))
    push(m.state_proj1.weight, (m.d_h, d_in_s))
    push(m.state_proj1.bias, (m.d_h,))
    push(m.film_proj1.weight, (2 * m.d_h, m.d_z))
    push(m.film_proj1.bias, (2 * m.d_h,))
    push(m.state_proj2.weight, (m.d_h, m.d_h))
    push(m.state_proj2.bias, (m.d_h,))
    push(m.film_proj2.weight, (2 * m.d_h, m.d_z))
    push(m.film_proj2.bias, (2 * m.d_h,))
    push(m.cand_attn.attn_rms, (m.d_h,))
    push(m.cand_attn.q_proj.weight, (m.attn_dim, m.d_h))
    push(m.cand_attn.k_proj.weight, (m.attn_dim, m.d_h))
    push(m.cand_attn.v_proj.weight, (m.attn_dim, m.d_h))
    push(m.cand_attn.o_proj.weight, (m.d_h, m.attn_dim))
    push(m.cand_attn.gamma_attn, (1,))
    for h in range(m.num_hooks):
        head = m.hooks[h]
        push(head.cand_proj.weight, (m.d_h, m.d_c))
        push(head.cand_proj.bias, (m.d_h,))
        push(head.pair_proj.weight, (m.d_p, 3 * m.d_h))
        push(head.pair_proj.bias, (m.d_p,))
        push(head.out_proj.weight.reshape(m.d_p), (m.d_p,))
        push(head.out_proj.bias.reshape(1), (1,))

    flat = np.concatenate(arrays).astype("<f4", copy=False)
    payload = header + flat.tobytes()
    if len(payload) != EXPECTED_CVNN_BYTES:
        raise ValueError(f"CVNN v2 byte mismatch: {len(payload)} != {EXPECTED_CVNN_BYTES}")
    return payload


# ---------------------------------------------------------------------------
# Parsed Game & Lightweight Rolling 10D ASI Telemetry
# ---------------------------------------------------------------------------
@dataclass
class ParsedGame:
    """One parsed Civ V v2 game ready for ring-buffer batching."""

    traj: TrajBatchV2
    r_win: np.ndarray
    r_shape: np.ndarray
    player_stats: List[Tuple[Optional[str], Dict[str, float]]]
    received_at: float
    true_victory: bool = False
    alive_at_end: Optional[Dict[int, bool]] = None
    max_turn: int = 0
    terminal_r_win: Optional[np.ndarray] = None
    bucket: str = "latest_coev"


def _nearest_archetype_10d(z_vec: np.ndarray) -> Optional[str]:
    z = np.asarray(z_vec, dtype=np.float32).reshape(D_Z)
    s = float(z.sum())
    if s > 1e-6:
        z = z / s
    dists = np.abs(_ARCH10_MAT - z[None, :]).sum(axis=1)
    if float(dists.min()) > 0.35:
        return None
    return _ARCH10_NAMES[int(np.argmin(dists))]


def _parse_job_archetypes_raw(raw_text: str) -> Dict[int, str]:
    try:
        job = json.loads(raw_text)
    except Exception:
        return {}
    env = job.get("env") or {}
    out: Dict[int, str] = {}
    for k, v in env.items():
        if k.startswith("CIV5_NN_Z_") and k[len("CIV5_NN_Z_") :].isdigit():
            pid = int(k[len("CIV5_NN_Z_") :])
            parts = [_safe_float(x) for x in str(v).split(",")]
            if len(parts) == D_Z:
                arch = _nearest_archetype_10d(np.array(parts, dtype=np.float32))
                if arch is not None:
                    out[pid] = arch
    if out:
        return out
    combined = env.get("CIV5_NN_Z", "")
    if combined:
        for chunk in str(combined).split(";"):
            chunk = chunk.strip()
            if ":" not in chunk:
                continue
            pid_s, vec_s = chunk.split(":", 1)
            if not pid_s.strip().isdigit():
                continue
            parts = [_safe_float(x) for x in vec_s.split(",")]
            if len(parts) == D_Z:
                arch = _nearest_archetype_10d(np.array(parts, dtype=np.float32))
                if arch is not None:
                    out[int(pid_s.strip())] = arch
    return out


def _parse_job_archetypes(job_path: Path) -> Dict[int, str]:
    if not job_path.exists():
        return {}
    try:
        return _parse_job_archetypes_raw(job_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


@contextlib.contextmanager
def _open_asi_csv(src: Any):
    if isinstance(src, (bytes, bytearray, memoryview)):
        yield io.StringIO(bytes(src).decode("utf-8", errors="replace"))
    elif isinstance(src, io.BytesIO):
        yield io.StringIO(src.getvalue().decode("utf-8", errors="replace"))
    elif isinstance(src, io.StringIO):
        src.seek(0)
        yield src
    else:
        with open(src, "r", newline="", encoding="utf-8") as f:
            yield f


def _extract_game_asi_stats(
    gdir: Optional[Path],
    summary_path: Any,
    wars_path: Any,
    events_path: Any,
    target_turn: Optional[int] = None,
    major_mask: int = -1,
    job_bytes: Optional[bytes] = None,
) -> List[Tuple[Optional[str], Dict[str, float]]]:
    """Extract per-player terminal/snapshot metrics for rolling 10D ASI computation."""
    rows_by_turn: Dict[int, List[Dict[str, str]]] = {}
    try:
        with _open_asi_csv(summary_path) as f:
            for row in csv.DictReader(f):
                t = _safe_int(row.get("turn"))
                rows_by_turn.setdefault(t, []).append(row)
    except Exception:
        return []
    if not rows_by_turn:
        return []

    max_turn = max(rows_by_turn.keys())
    eff_target = min(max_turn, int(target_turn)) if target_turn is not None else max_turn
    turns_le = [t for t in rows_by_turn if t <= eff_target]
    snap_turn = max(turns_le) if turns_le else max_turn
    snap_rows = rows_by_turn[snap_turn]

    civ_war_partners: Dict[int, set] = {}
    if wars_path is not None and (
        isinstance(wars_path, (bytes, bytearray, memoryview, io.BytesIO, io.StringIO))
        or Path(wars_path).exists()
    ):
        try:
            with _open_asi_csv(wars_path) as f:
                for row in csv.DictReader(f):
                    pa = _safe_int(row.get("a"), -1)
                    pb = _safe_int(row.get("b"), -1)
                    if pa >= 0 and pb >= 0 and pa != pb:
                        civ_war_partners.setdefault(pa, set()).add(pb)
                        civ_war_partners.setdefault(pb, set()).add(pa)
        except Exception:
            pass

    civ_caps: Dict[int, int] = {}
    if events_path is not None and (
        isinstance(events_path, (bytes, bytearray, memoryview, io.BytesIO, io.StringIO))
        or Path(events_path).exists()
    ):
        try:
            with _open_asi_csv(events_path) as f:
                for row in csv.DictReader(f):
                    if (row.get("type") or "").strip().lower() == "capture":
                        pa = _safe_int(row.get("a"), -1)
                        if pa >= 0:
                            civ_caps[pa] = civ_caps.get(pa, 0) + 1
        except Exception:
            pass

    if job_bytes is not None:
        p_arch = _parse_job_archetypes_raw(job_bytes.decode("utf-8", errors="replace"))
    elif gdir is not None:
        p_arch = _parse_job_archetypes(gdir / "job.json")
    else:
        p_arch = {}
    raw_by_pid: List[Tuple[int, Dict[str, float]]] = []
    for r in snap_rows:
        pid = _safe_int(r.get("player"), -1)
        if pid < 0:
            continue
        c_cities = _safe_float(r.get("cities"))
        c_pop = _safe_float(r.get("population"))
        vals = {
            "cities": c_cities,
            "sci": _safe_float(r.get("science")),
            "pop": c_pop,
            "mil": _safe_float(r.get("military_might")),
            "naval": _safe_float(r.get("rec_naval_units")),
            "techs": _safe_float(r.get("techs")),
            "wars": float(len(civ_war_partners.get(pid, set()))),
            "gold": _safe_float(r.get("gold_per_turn")) + 0.1 * _safe_float(r.get("gold")),
            "wonders": _safe_float(r.get("wonders")),
            "policies": _safe_float(r.get("policies")),
            "tall": c_pop / max(c_cities, 1.0),
            "faith": _safe_float(r.get("faith")) + 5.0 * _safe_float(r.get("faith_per_turn")),
            "cs": 2.0 * _safe_float(r.get("cs_allies")) + _safe_float(r.get("cs_friends")),
            "caps": float(civ_caps.get(pid, 0)),
        }
        raw_by_pid.append((pid, vals))

    if not raw_by_pid:
        return []

    game_means: Dict[str, float] = {
        k: float(np.mean([v[k] for _, v in raw_by_pid]))
        for k in _ASI_METRIC_KEYS
    }

    stats: List[Tuple[Optional[str], Dict[str, float]]] = []
    for pid, vals in raw_by_pid:
        if major_mask >= 0 and not ((major_mask >> pid) & 1):
            continue
        norm_vals: Dict[str, float] = {}
        for k, v in vals.items():
            gm = game_means[k]
            if gm > 1e-6:
                norm_vals[k] = float(v / max(gm, 1e-6) - 1.0)
        stats.append((p_arch.get(pid), norm_vals))
    return stats


def compute_rolling_asi(games: Sequence[ParsedGame]) -> float:
    """Compute 10D Archetype Separation Index (ASI) over recent games in the ring buffer.

    Uses within-game normalized lifts (`val / max(game_mean, 1e-6) - 1.0`) emitted by
    `_extract_game_asi_stats`, preventing cross-map / cross-era / cross-rung scale noise.
    """
    arch_metrics: Dict[str, Dict[str, List[float]]] = {
        name: {k: [] for k in _ASI_METRIC_KEYS} for name in _ARCH10_NAMES
    }
    for g in games:
        for arch, vals in g.player_stats:
            if arch in arch_metrics:
                for k, v in vals.items():
                    if k in arch_metrics[arch]:
                        arch_metrics[arch][k].append(float(v))

    components: List[float] = []
    for arch_name, axes in _ASI_SIGNATURE_AXES.items():
        lifts: List[float] = []
        for k in axes:
            sub = arch_metrics[arch_name][k]
            if sub:
                lifts.append(float(np.mean(sub)))
        if lifts:
            components.append(float(np.mean(lifts)))
    return round(float(np.mean(components)), 4) if components else 0.0


def parse_game_tar_bytes(raw_bytes: bytes, gamma: float = 0.995) -> Optional[ParsedGame]:
    """Parse a gzipped or raw tar archive of one finished v2 game into a `ParsedGame`."""
    wanted = {"traj_v2.cvtraj", "traj.cvtraj", "summary.csv", "wars.csv", "events.csv", "job.json"}
    with tempfile.TemporaryDirectory(prefix="impala_parse_") as td:
        tdir = Path(td)
        # Support both raw tar, tar.gz, and Content-Encoding: gzip wrapped tar
        bio = io.BytesIO(raw_bytes)
        try:
            with tarfile.open(fileobj=bio, mode="r:*") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    base = Path(member.name).name
                    if base not in wanted:
                        continue
                    src = tf.extractfile(member)
                    if src is None:
                        continue
                    (tdir / base).write_bytes(src.read())
        except tarfile.ReadError:
            # Fallback: try explicit gzip decompression then tar
            decompressed = gzip.decompress(raw_bytes)
            with tarfile.open(fileobj=io.BytesIO(decompressed), mode="r:*") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    base = Path(member.name).name
                    if base not in wanted:
                        continue
                    src = tf.extractfile(member)
                    if src is None:
                        continue
                    (tdir / base).write_bytes(src.read())

        traj_path = tdir / "traj_v2.cvtraj"
        if not traj_path.exists():
            traj_path = tdir / "traj.cvtraj"
        summary_path = tdir / "summary.csv"
        if not traj_path.exists() or not summary_path.exists():
            return None

        traj = read_cvtraj_v2(traj_path)
        if len(traj) == 0:
            return None

        wars_path = tdir / "wars.csv" if (tdir / "wars.csv").exists() else None
        events_path = tdir / "events.csv" if (tdir / "events.csv").exists() else None

        outcomes = parse_game_outcomes_v2(
            summary_path,
            wars_csv=wars_path,
            events_csv=events_path,
        )
        r_win, r_shape = compute_decomposed_returns_v2(traj, outcomes, gamma=gamma)
        term_r_win = np.array(
            [float(outcomes.terminal_r_win.get(int(pid), 0.0)) for pid in traj.player_id],
            dtype=np.float32,
        )
        player_stats = _extract_game_asi_stats(
            tdir, summary_path, wars_path, events_path, target_turn=outcomes.max_turn
        )
        return ParsedGame(
            traj=traj,
            r_win=r_win,
            r_shape=r_shape,
            player_stats=player_stats,
            received_at=time.time(),
            true_victory=outcomes.true_victory,
            alive_at_end=outcomes.alive_at_end,
            max_turn=outcomes.max_turn,
            terminal_r_win=term_r_win,
        )


# ---------------------------------------------------------------------------
# Async IMPALA Learner Server
# ---------------------------------------------------------------------------
class _ImpalaHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: Tuple[str, int], handler_cls, learner: "AsyncImpalaLearnerServer"):
        self.learner = learner
        super().__init__(server_address, handler_cls)


class _ImpalaRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy per-request stderr logs; learner logs structured updates instead
        return

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        learner: AsyncImpalaLearnerServer = self.server.learner  # type: ignore[attr-defined]
        path = self.path.split("?", 1)[0]

        if path == "/weights.cvnn":
            have_ver_hdr = self.headers.get("X-Have-Version")
            data, ver = learner.get_latest_weights()
            if have_ver_hdr is not None:
                try:
                    if int(have_ver_hdr.strip()) == ver:
                        self.send_response(HTTPStatus.NOT_MODIFIED)
                        self.send_header("X-Policy-Version", str(ver))
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                except ValueError:
                    pass
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Policy-Version", str(ver))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/status":
            self._send_json(HTTPStatus.OK, learner.get_status())
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})

    def do_POST(self) -> None:
        learner: AsyncImpalaLearnerServer = self.server.learner  # type: ignore[attr-defined]
        path = self.path.split("?", 1)[0]

        if path != "/game":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})
            return

        content_len_hdr = self.headers.get("Content-Length")
        if content_len_hdr is None:
            self._send_json(HTTPStatus.LENGTH_REQUIRED, {"error": "Missing Content-Length"})
            return
        try:
            content_len = int(content_len_hdr)
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
            return

        if content_len <= 0 or content_len > 256 * 1024 * 1024:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid payload size: {content_len}"})
            return

        raw = self.rfile.read(content_len)
        if len(raw) != content_len:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Incomplete request body"})
            return

        if learner.is_target_reached():
            st = learner.get_status()
            self._send_json(
                HTTPStatus.GONE,
                {
                    "status": "done",
                    "games_received": st["games_received"],
                    "target_games": st["target_games"],
                    "policy_version": st["policy_version"],
                },
            )
            return

        accepted, info = learner.submit_game_payload(raw)
        if not accepted:
            self._send_json(HTTPStatus.GONE, info)
            return
        self._send_json(HTTPStatus.ACCEPTED, info)


def _select_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" or (device_arg == "auto" and torch.cuda.is_available()):
        return torch.device("cuda:0")
    if device_arg == "mps" or (device_arg == "auto" and torch.backends.mps.is_available()):
        return torch.device("mps")
    return torch.device("cpu")


class AsyncImpalaLearnerServer:
    """Continuous Async IMPALA Actor-Learner with embedded ThreadingHTTPServer."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.device = _select_device(args.device)
        self.work_dir = Path(args.work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.curriculum = parse_games_curriculum(args.curriculum)
        self.fallback_turns = int(args.fallback_turns)

        torch.manual_seed(int(args.seed))

        # Model + optional frozen BC anchor
        self.model = CivNeuralPolicyNetV2(init_beta=float(args.init_beta)).to(self.device)
        if args.init_weights:
            load_weights_into_v2(self.model, args.init_weights, self.device)

        self.anchor_model: Optional[CivNeuralPolicyNetV2] = None
        if float(args.kl_coef) > 0.0:
            anchor_path = args.bc_anchor or args.init_weights
            if anchor_path:
                self.anchor_model = CivNeuralPolicyNetV2(init_beta=float(args.init_beta)).to(self.device)
                load_weights_into_v2(self.anchor_model, anchor_path, self.device)
                self.anchor_model.eval()
                for p in self.anchor_model.parameters():
                    p.requires_grad_(False)

        # Separate optimizer param groups: 1x actor trunk, 2x actor fast, 3x decoupled critic
        self.actor_trunk_params = self.model.actor_trunk_parameters()
        self.actor_fast_params = self.model.actor_fast_parameters()
        self.actor_params = self.actor_trunk_params + self.actor_fast_params
        self.critic_params = self.model.critic_parameters()

        actor_lr = float(args.lr)
        self.optimizer = torch.optim.AdamW(
            [
                {"params": self.actor_trunk_params, "lr": actor_lr},
                {"params": self.actor_fast_params, "lr": 2.0 * actor_lr},
                {"params": self.critic_params, "lr": 3.0 * actor_lr},
            ],
            weight_decay=float(args.weight_decay),
        )

        # AMP (BF16 on CUDA / CPU)
        self.use_amp = bool(args.amp) and self.device.type in ("cuda", "cpu")
        if self.use_amp and self.device.type == "cuda":
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            self.scaler: Optional[torch.amp.GradScaler] = torch.amp.GradScaler(
                "cuda", enabled=(self.amp_dtype == torch.float16)
            )
        elif self.use_amp and self.device.type == "cpu":
            self.amp_dtype = torch.bfloat16
            self.scaler = None
        else:
            self.amp_dtype = torch.float32
            self.scaler = None

        # Atomic in-memory weight buffer + initial disk export
        self._weights_lock = threading.Lock()
        self._policy_version = 0
        self._weights_bytes = serialize_cvnn_v2_bytes(self.model)
        export_cvnn_v2(self.model, self.work_dir / "latest.cvnn")

        # Thread-safe ring buffer & condition variable for learner wakeup
        self._buf_lock = threading.Lock()
        self._buf_cond = threading.Condition(self._buf_lock)
        self._ring: Deque[ParsedGame] = collections.deque(maxlen=max(int(args.max_buffer_games), int(args.min_batch_games)))
        self._fresh_games = 0
        self._games_received = 0
        self._games_accepted = 0
        self._parse_errors = 0
        self._pending_parses = 0
        self._arrival_times: Deque[float] = collections.deque(maxlen=512)

        # Metrics state
        self._metrics_lock = threading.Lock()
        self._start_time = time.time()
        self._steps_trained = 0
        self._updates_done = 0
        self._ev_win = 0.0
        self._ev_shp = 0.0
        self._bckl = 0.0
        self._clip_frac = 0.0
        self._asi = 0.0
        self._approx_kl = 0.0
        self._pi_loss = 0.0
        self._v_loss = 0.0
        self._entropy = 0.0

        # Lifecycle
        self._stop_event = threading.Event()
        self._shutdown_lock = threading.Lock()
        self._stopped = False
        self._parse_pool = concurrent.futures.ProcessPoolExecutor(
            max_workers=max(1, int(args.parse_workers)),
            mp_context=multiprocessing.get_context("spawn"),
        )
        self._httpd = _ImpalaHTTPServer((args.host, int(args.port)), _ImpalaRequestHandler, self)
        self.host, self.port = self._httpd.server_address[0], int(self._httpd.server_address[1])
        self._http_thread: Optional[threading.Thread] = None
        self._learner_thread: Optional[threading.Thread] = None

    # -- Atomic Weight Access -----------------------------------------------
    def get_latest_weights(self) -> Tuple[bytes, int]:
        with self._weights_lock:
            return self._weights_bytes, self._policy_version

    def _publish_weights(self) -> int:
        raw = serialize_cvnn_v2_bytes(self.model)
        with self._weights_lock:
            self._policy_version += 1
            ver = self._policy_version
            self._weights_bytes = raw
        export_cvnn_v2(self.model, self.work_dir / "latest.cvnn")
        return ver

    # -- Status & Target Tracking -------------------------------------------
    def is_target_reached(self) -> bool:
        if self._stop_event.is_set():
            return True
        target = int(self.args.target_games)
        if target <= 0:
            return False
        with self._buf_lock:
            return self._games_accepted >= target

    def get_status(self) -> Dict[str, Any]:
        now = time.time()
        with self._weights_lock:
            ver = self._policy_version
        with self._buf_lock:
            games_recv = self._games_received
            games_acc = self._games_accepted
            buf_len = len(self._ring)
            fresh = self._fresh_games
            pending = self._pending_parses
            parse_errs = self._parse_errors
            # Rolling games/min over last 60s (or total elapsed if < 60s)
            cutoff = now - 60.0
            recent = sum(1 for ts in self._arrival_times if ts >= cutoff)
            window_s = max(min(now - self._start_time, 60.0), 1e-3)
            gpm = recent * (60.0 / window_s) if recent > 0 else (games_recv * 60.0 / max(now - self._start_time, 1e-3))

        with self._metrics_lock:
            steps_trained = self._steps_trained
            updates_done = self._updates_done
            ev_win = self._ev_win
            ev_shp = self._ev_shp
            bckl = self._bckl
            clip_frac = self._clip_frac
            asi = self._asi
            approx_kl = self._approx_kl

        target = int(self.args.target_games)
        done = bool(self._stop_event.is_set() or (target > 0 and games_acc >= target))
        turns = turns_for_games(games_recv, self.curriculum, self.fallback_turns)

        return {
            "policy_version": ver,
            "games_received": games_recv,
            "steps_trained": steps_trained,
            "updates_done": updates_done,
            "games_per_min": round(gpm, 2),
            "ev_win": round(ev_win, 5),
            "ev_shp": round(ev_shp, 5),
            "bckl": round(bckl, 5),
            "clip_frac": round(clip_frac, 5),
            "asi": round(asi, 4),
            "approx_kl": round(approx_kl, 5),
            "turns": turns,
            "target_games": target,
            "done": done,
            "buffer_games": buf_len,
            "fresh_games": fresh,
            "pending_parses": pending,
            "parse_errors": parse_errs,
            "uptime_s": round(now - self._start_time, 1),
        }

    # -- Game Ingestion (Async Parser Pool -> Ring Buffer) ------------------
    def submit_game_payload(self, raw_bytes: bytes) -> Tuple[bool, Dict[str, Any]]:
        target = int(self.args.target_games)
        with self._buf_lock:
            if self._stop_event.is_set() or (target > 0 and self._games_accepted >= target):
                return False, {
                    "status": "done",
                    "games_received": self._games_received,
                    "target_games": target,
                }
            self._games_accepted += 1
            self._pending_parses += 1
            turns = turns_for_games(self._games_received, self.curriculum, self.fallback_turns)

        _, ver = self.get_latest_weights()
        fut = self._parse_pool.submit(parse_game_tar_bytes, raw_bytes, float(self.args.gamma))
        fut.add_done_callback(self._on_parse_done)
        return True, {
            "accepted": True,
            "policy_version": ver,
            "turns": turns,
        }

    def _on_parse_done(self, fut: concurrent.futures.Future) -> None:
        parsed: Optional[ParsedGame] = None
        try:
            parsed = fut.result()
        except Exception as exc:
            _log(f"parse error: {exc}")
        finally:
            with self._buf_cond:
                self._pending_parses = max(0, self._pending_parses - 1)
                if parsed is not None:
                    self._ring.append(parsed)
                    self._fresh_games += 1
                    self._games_received += 1
                    self._arrival_times.append(parsed.received_at)
                else:
                    self._parse_errors += 1
                self._buf_cond.notify_all()

    # -- Continuous Learner Loop (Off-Policy PPO + V-trace + MoDA + BC KL) --
    def _assemble_batch_tensors(
        self, games: Sequence[ParsedGame]
    ) -> Dict[str, torch.Tensor]:
        batches = [g.traj for g in games]
        hook_np = np.concatenate([b.hook_id for b in batches])
        civ_np = np.concatenate([b.civ_id for b in batches])
        chosen_np = np.concatenate([b.chosen_idx for b in batches])
        temp_np = np.maximum(np.concatenate([b.temp for b in batches]), 1e-4)
        behav_lp_np = np.concatenate([b.log_prob for b in batches])
        z_np = np.concatenate([b.z for b in batches], axis=0)
        m_np = np.concatenate([b.m for b in batches], axis=0)
        s_np = np.concatenate([b.s for b in batches], axis=0)
        base_np = np.concatenate([b.base_scores for b in batches], axis=0)
        cands_np = np.concatenate([b.cands for b in batches], axis=0)
        mask_np = np.concatenate([b.cand_mask for b in batches], axis=0)
        r_win_np = np.concatenate([g.r_win for g in games])
        r_shape_np = np.concatenate([g.r_shape for g in games])
        term_r_win_np = np.concatenate(
            [g.terminal_r_win if g.terminal_r_win is not None else g.r_win for g in games]
        )

        # Balance ultra-high-frequency H6 (TACTICAL_TEMPO) just like CivTrajectoryDatasetV2
        n_total = int(hook_np.shape[0])
        if n_total > 4096:
            other_mask = hook_np != 6
            n_other = int(other_mask.sum())
            h6_idx = np.flatnonzero(hook_np == 6)
            max_h6 = max(n_other, 2048)
            if h6_idx.shape[0] > max_h6:
                stride = np.linspace(0, h6_idx.shape[0] - 1, num=max_h6, dtype=np.int64)
                keep = np.sort(np.concatenate([np.flatnonzero(other_mask), h6_idx[stride]]))
                hook_np = hook_np[keep]
                civ_np = civ_np[keep]
                chosen_np = chosen_np[keep]
                temp_np = temp_np[keep]
                behav_lp_np = behav_lp_np[keep]
                z_np = z_np[keep]
                m_np = m_np[keep]
                s_np = s_np[keep]
                base_np = base_np[keep]
                cands_np = cands_np[keep]
                mask_np = mask_np[keep]
                r_win_np = r_win_np[keep]
                r_shape_np = r_shape_np[keep]
                term_r_win_np = term_r_win_np[keep]

        dev = self.device
        return {
            "hook_id": torch.from_numpy(hook_np).to(dev, non_blocking=True),
            "civ_id": torch.from_numpy(civ_np).to(dev, non_blocking=True),
            "chosen_idx": torch.from_numpy(chosen_np).to(dev, non_blocking=True),
            "temp": torch.from_numpy(temp_np).to(dev, non_blocking=True),
            "behav_log_prob": torch.from_numpy(behav_lp_np).to(dev, non_blocking=True),
            "z": torch.from_numpy(z_np).to(dev, non_blocking=True),
            "m": torch.from_numpy(m_np).to(dev, non_blocking=True),
            "s": torch.from_numpy(s_np).to(dev, non_blocking=True),
            "base_scores": torch.from_numpy(base_np).to(dev, non_blocking=True),
            "cands": torch.from_numpy(cands_np).to(dev, non_blocking=True),
            "cand_mask": torch.from_numpy(mask_np).to(dev, non_blocking=True),
            "r_win": torch.from_numpy(r_win_np).to(dev, non_blocking=True),
            "r_shape": torch.from_numpy(r_shape_np).to(dev, non_blocking=True),
            "terminal_r_win": torch.from_numpy(term_r_win_np).to(dev, non_blocking=True),
        }

    def _run_learner_update(
        self, batch_games: Sequence[ParsedGame], all_ring_games: Sequence[ParsedGame]
    ) -> None:
        t0 = time.time()
        data = self._assemble_batch_tensors(batch_games)
        n = int(data["hook_id"].shape[0])
        if n == 0:
            return

        dev = self.device
        bs = max(1, int(self.args.batch_size))
        eval_bs = max(bs * 2, 2048)
        clip_rho = float(self.args.clip_rho)
        clip_eps = float(self.args.clip_eps)
        vf_coef = float(self.args.vf_coef)
        vf_clip = float(self.args.vf_clip)
        ent_coef = float(self.args.ent_coef)
        kl_coef = float(self.args.kl_coef)
        target_kl = float(self.args.target_kl)

        upd_idx = self._updates_done
        total_upds = max(int(self.args.total_updates), 1)
        alpha = anneal_alpha(upd_idx, total_upds, float(self.args.alpha_start), float(self.args.alpha_end))
        moda_q = anneal_moda_quantile(
            upd_idx, total_upds, float(self.args.moda_quantile_start), float(self.args.moda_quantile_end)
        )

        # 1. Frozen pre-update pass: current learner log-probs + value estimates -> V-trace rho + MoDA adv
        self.model.eval()
        old_v_win = torch.empty(n, dtype=torch.float32, device=dev)
        old_v_shape = torch.empty(n, dtype=torch.float32, device=dev)
        start_log_prob = torch.empty(n, dtype=torch.float32, device=dev)
        with torch.no_grad():
            for st in range(0, n, eval_bs):
                en = min(st + eval_bs, n)
                logits, vw, vs = self.model(
                    data["hook_id"][st:en],
                    data["civ_id"][st:en],
                    data["z"][st:en],
                    data["m"][st:en],
                    data["s"][st:en],
                    data["base_scores"][st:en],
                    data["cands"][st:en],
                    data["cand_mask"][st:en],
                )
                scaled = logits / data["temp"][st:en].unsqueeze(-1)
                lp, _, _ = masked_log_probs_and_entropy(scaled, data["cand_mask"][st:en])
                start_log_prob[st:en] = lp.gather(1, data["chosen_idx"][st:en].unsqueeze(1)).squeeze(1)
                old_v_win[st:en] = vw.float()
                old_v_shape[st:en] = vs.float()

            # V-trace-style clipped off-policy importance ratio: rho = min(clip_rho, pi / mu)
            behav_lp = data["behav_log_prob"].float()
            rho_raw = torch.exp(torch.clamp(start_log_prob - behav_lp, -10.0, 10.0))
            rho = torch.clamp(rho_raw, max=clip_rho)

            r_win_f = data["r_win"].float()
            r_shape_f = data["r_shape"].float()

            # V-trace truncated importance-weighted value targets & advantages
            td_win = rho * (r_win_f - old_v_win)
            td_shp = rho * (r_shape_f - old_v_shape)
            v_win_target = old_v_win + td_win
            v_shape_target = old_v_shape + td_shp

            adv_win_n = _standardize_per_hook(td_win, data["hook_id"], None, dev, False)
            adv_shp_n = _standardize_per_hook(td_shp, data["hook_id"], None, dev, False)

            # MoDA quality-gated style rewards on undiscounted terminal_r_win with hard no-flip guard
            if bool(self.args.moda_gate):
                term_rw_f = data["terminal_r_win"].float()
                q = min(max(moda_q, 0.0), 1.0)
                tau = _safe_quantile(term_rw_f, q)
                r_win_std = float(torch.std(term_rw_f, unbiased=False).item()) if n > 1 else 0.0
                kappa = max(0.25 * r_win_std, 0.05)
                gate = torch.sigmoid((term_rw_f - tau) / kappa)
                gated_shp = torch.where(
                    adv_shp_n >= 0.0,
                    gate * adv_shp_n,
                    torch.clamp(gate, min=0.25) * adv_shp_n,
                )
                adv_combined_raw = adv_win_n + float(alpha) * gated_shp
                neg_win_mask = adv_win_n < -0.25
                adv_combined = torch.where(
                    neg_win_mask,
                    torch.clamp(adv_combined_raw, max=-0.05),
                    adv_combined_raw,
                )
            else:
                adv_combined = adv_win_n + float(alpha) * adv_shp_n

            adv_norm = _standardize_per_hook(adv_combined, data["hook_id"], None, dev, False)

        # 2. Direct GPU tensor-sliced PPO epochs
        ep_pi = 0.0
        ep_v = 0.0
        ep_bckl = 0.0
        ep_akl = 0.0
        ep_clip = 0.0
        ep_ent = 0.0
        n_batches = 0
        early_stopped = False

        for _epoch in range(max(1, int(self.args.epochs))):
            self.model.train()
            perm = torch.randperm(n, device=dev)
            ep_akl_sum = 0.0
            ep_nb = 0

            for st in range(0, n, bs):
                idx = perm[st : st + bs]
                hook_id = data["hook_id"][idx]
                civ_id = data["civ_id"][idx]
                z = data["z"][idx]
                m = data["m"][idx]
                s = data["s"][idx]
                base_scores = data["base_scores"][idx]
                cands = data["cands"][idx]
                cand_mask = data["cand_mask"][idx]
                chosen_idx = data["chosen_idx"][idx]
                temp = data["temp"][idx]
                slp = start_log_prob[idx]
                ovw = old_v_win[idx]
                ovs = old_v_shape[idx]
                vwt = v_win_target[idx]
                vst = v_shape_target[idx]
                adv = adv_norm[idx]

                self.optimizer.zero_grad(set_to_none=True)
                amp_ctx = (
                    torch.amp.autocast(device_type=dev.type, dtype=self.amp_dtype)
                    if self.use_amp
                    else contextlib.nullcontext()
                )
                with amp_ctx:
                    logits, v_win, v_shape = self.model(
                        hook_id, civ_id, z, m, s, base_scores, cands, cand_mask
                    )
                    scaled_logits = logits / temp.unsqueeze(-1)
                    log_p, probs, entropy = masked_log_probs_and_entropy(scaled_logits, cand_mask)
                    new_log_prob = log_p.gather(1, chosen_idx.unsqueeze(1)).squeeze(1)

                    if vf_clip > 0.0:
                        vw_c = ovw + torch.clamp(v_win - ovw, -vf_clip, vf_clip)
                        loss_vw = 0.5 * torch.max((v_win - vwt) ** 2, (vw_c - vwt) ** 2).mean()
                        vs_c = ovs + torch.clamp(v_shape - ovs, -vf_clip, vf_clip)
                        loss_vs = 0.5 * torch.max((v_shape - vst) ** 2, (vs_c - vst) ** 2).mean()
                    else:
                        loss_vw = F.mse_loss(v_win, vwt)
                        loss_vs = F.mse_loss(v_shape, vst)
                    value_loss = 0.5 * (loss_vw + loss_vs)

                    log_ratio = new_log_prob - slp
                    ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))
                    # V-trace + PPO clipped surrogate
                    surr1 = torch.clamp(ratio, max=clip_rho) * adv
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
                    pi_loss = -torch.min(surr1, surr2).mean()

                    with torch.no_grad():
                        approx_kl_b = ((ratio - 1.0) - log_ratio).mean()
                        clip_frac_b = ((ratio - 1.0).abs() > clip_eps).float().mean()

                    kl_val = torch.tensor(0.0, device=dev)
                    if self.anchor_model is not None and kl_coef > 0.0:
                        with torch.no_grad():
                            anc_logits, _, _ = self.anchor_model(
                                hook_id, civ_id, z, m, s, base_scores, cands, cand_mask
                            )
                            anc_scaled = anc_logits / temp.unsqueeze(-1)
                            anc_log_p, _, _ = masked_log_probs_and_entropy(anc_scaled, cand_mask)
                        kl_val = masked_kl_div(log_p, probs, anc_log_p, cand_mask).mean()

                    loss = (
                        pi_loss
                        + vf_coef * value_loss
                        - ent_coef * entropy.mean()
                        + kl_coef * kl_val
                    )

                if not torch.isfinite(loss):
                    continue

                if self.scaler is not None and self.scaler.is_enabled():
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    gn_a = float(
                        torch.nn.utils.clip_grad_norm_(self.actor_params, float(self.args.max_grad_norm)).item()
                    )
                    gn_c = float(
                        torch.nn.utils.clip_grad_norm_(
                            self.critic_params, float(self.args.max_critic_grad_norm)
                        ).item()
                    )
                    if not (math.isfinite(gn_a) and math.isfinite(gn_c)):
                        self.optimizer.zero_grad(set_to_none=True)
                        self.scaler.update()
                        continue
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    loss.backward()
                    gn_a = float(
                        torch.nn.utils.clip_grad_norm_(self.actor_params, float(self.args.max_grad_norm)).item()
                    )
                    gn_c = float(
                        torch.nn.utils.clip_grad_norm_(
                            self.critic_params, float(self.args.max_critic_grad_norm)
                        ).item()
                    )
                    if not (math.isfinite(gn_a) and math.isfinite(gn_c)):
                        self.optimizer.zero_grad(set_to_none=True)
                        continue
                    self.optimizer.step()

                ep_pi += float(pi_loss.item())
                ep_v += float(value_loss.item())
                ep_bckl += float(kl_val.item())
                akl_f = float(approx_kl_b.item())
                ep_akl += akl_f
                ep_akl_sum += akl_f
                ep_clip += float(clip_frac_b.item())
                ep_ent += float(entropy.mean().item())
                n_batches += 1
                ep_nb += 1

                if target_kl > 0.0 and (ep_akl_sum / max(ep_nb, 1)) > 1.5 * target_kl:
                    early_stopped = True
                    break

            if early_stopped:
                break

        # 3. Post-update explained variance + atomic weight publication
        self.model.eval()
        post_vw = torch.empty(n, dtype=torch.float32, device=dev)
        post_vs = torch.empty(n, dtype=torch.float32, device=dev)
        with torch.no_grad():
            for st in range(0, n, eval_bs):
                en = min(st + eval_bs, n)
                e_civ = self.model.lookup_civ_emb(data["civ_id"][st:en]).detach()
                vw, vs = self.model.value_head(
                    data["s"][st:en],
                    data["m"][st:en],
                    data["z"][st:en],
                    e_civ,
                    data["hook_id"][st:en],
                )
                post_vw[st:en] = vw.float()
                post_vs[st:en] = vs.float()

        ev_win = explained_variance(post_vw, data["r_win"])
        ev_shp = explained_variance(post_vs, data["r_shape"])
        asi = compute_rolling_asi(all_ring_games)

        ver = self._publish_weights()
        denom = max(n_batches, 1)
        bckl_m = ep_bckl / denom
        clip_m = ep_clip / denom
        akl_m = ep_akl / denom
        pi_m = ep_pi / denom
        v_m = ep_v / denom
        ent_m = ep_ent / denom

        with self._metrics_lock:
            self._updates_done += 1
            self._steps_trained += n
            self._ev_win = ev_win
            self._ev_shp = ev_shp
            self._bckl = bckl_m
            self._clip_frac = clip_m
            self._asi = asi
            self._approx_kl = akl_m
            self._pi_loss = pi_m
            self._v_loss = v_m
            self._entropy = ent_m
            upd_num = self._updates_done

        dt = time.time() - t0
        status = self.get_status()
        rec = {
            **status,
            "update_s": round(dt, 3),
            "batch_games": len(batch_games),
            "batch_steps": n,
            "pi_loss": round(pi_m, 5),
            "v_loss": round(v_m, 5),
            "entropy": round(ent_m, 5),
            "alpha": round(alpha, 4),
            "early_stopped": early_stopped,
            "ts": time.time(),
        }
        with open(self.work_dir / "metrics.jsonl", "a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec) + "\n")

        _log(
            f"v{ver} upd={upd_num} games={status['games_received']} ({status['games_per_min']:.1f}/m) "
            f"steps={n} dt={dt:.2f}s ev_w={ev_win:.3f} ev_s={ev_shp:.3f} "
            f"bckl={bckl_m:.4f} clip={clip_m:.3f} asi={asi:+.3f}"
        )

        save_every = int(self.args.save_every)
        if save_every > 0 and (upd_num % save_every == 0):
            self.save_checkpoint(f"ckpt_v{ver}")

    def save_checkpoint(self, tag: str = "latest") -> Tuple[Path, Path]:
        ckpt_dir = self.work_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"{tag}.pt"
        tmp = ckpt_path.with_suffix(f".pt.{os.getpid()}.tmp")
        payload = {
            "version": 2,
            "policy_version": self._policy_version,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "status": self.get_status(),
            "args": vars(self.args),
        }
        torch.save(payload, tmp)
        os.replace(tmp, ckpt_path)
        cvnn_path = ckpt_dir / f"{tag}.cvnn"
        export_cvnn_v2(self.model, cvnn_path)
        return ckpt_path, cvnn_path

    def _learner_loop(self) -> None:
        min_batch = max(1, int(self.args.min_batch_games))
        _log(
            f"learner loop ready: device={self.device} amp={self.use_amp} "
            f"min_batch_games={min_batch} epochs={self.args.epochs} bs={self.args.batch_size} "
            f"clip_rho={self.args.clip_rho}"
        )
        while not self._stop_event.is_set():
            batch_games: List[ParsedGame] = []
            ring_snapshot: List[ParsedGame] = []
            with self._buf_cond:
                while (
                    not self._stop_event.is_set()
                    and self._fresh_games < min_batch
                ):
                    self._buf_cond.wait(timeout=0.25)
                if self._stop_event.is_set():
                    break
                if self._fresh_games >= min_batch:
                    take_n = min(len(self._ring), min_batch * 2)
                    ring_snapshot = list(self._ring)
                    batch_games = ring_snapshot[-take_n:]
                    self._fresh_games = max(0, self._fresh_games - take_n)

            if batch_games:
                try:
                    self._run_learner_update(batch_games, ring_snapshot)
                except Exception as exc:
                    _log(f"ERROR during learner update: {exc}")

    # -- Start / Stop -------------------------------------------------------
    def start(self) -> None:
        self._http_thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.2},
            name="impala_http",
            daemon=True,
        )
        self._learner_thread = threading.Thread(
            target=self._learner_loop,
            name="impala_learner",
            daemon=True,
        )
        self._http_thread.start()
        self._learner_thread.start()
        _log(
            f"serving http://{self.host}:{self.port} "
            f"(cvnn={EXPECTED_CVNN_BYTES} B, work_dir={self.work_dir})"
        )

    def stop(self) -> None:
        with self._shutdown_lock:
            if self._stopped:
                return
            self._stopped = True
        self._stop_event.set()
        with self._buf_cond:
            self._buf_cond.notify_all()
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._http_thread is not None:
            self._http_thread.join(timeout=5.0)
        if self._learner_thread is not None:
            self._learner_thread.join(timeout=15.0)
        self._parse_pool.shutdown(wait=True, cancel_futures=True)
        try:
            self.save_checkpoint("final")
        except Exception as exc:
            _log(f"warning: failed to save final checkpoint: {exc}")
        _log("clean shutdown complete.")

    def serve_until_stopped(self) -> None:
        """Block main thread until SIGTERM/SIGINT or target games drained."""
        def _sig_handler(signum: int, _frame: Any) -> None:
            _log(f"received signal {signum}, shutting down...")
            self._stop_event.set()
            with self._buf_cond:
                self._buf_cond.notify_all()

        signal.signal(signal.SIGTERM, _sig_handler)
        signal.signal(signal.SIGINT, _sig_handler)

        self.start()
        try:
            while not self._stop_event.is_set():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Async IMPALA Learner Server for Civ V Neural Policy v2"
    )
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--work-dir", default="./impala_work")
    ap.add_argument("--init-weights", default=None, help="Initial v2 .cvnn or .pt weights")
    ap.add_argument("--bc-anchor", default=None, help="Frozen BC anchor .cvnn or .pt for KL penalty")
    ap.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    ap.add_argument("--amp", action="store_true", help="Enable BF16 autocast on CUDA/CPU")

    ap.add_argument("--min-batch-games", type=int, default=32)
    ap.add_argument("--max-buffer-games", type=int, default=256)
    ap.add_argument("--target-games", type=int, default=0, help="0 = unlimited; else return 410 Gone after N games")
    ap.add_argument("--parse-workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--save-every", type=int, default=10, help="Save periodic checkpoint every N updates")

    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--init-beta", type=float, default=1.0)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--clip-rho", type=float, default=1.5, help="V-trace-style importance ratio clip")
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--vf-clip", type=float, default=0.2)
    ap.add_argument("--ent-coef", type=float, default=0.003)
    ap.add_argument("--kl-coef", type=float, default=0.003)
    ap.add_argument("--target-kl", type=float, default=0.03)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--max-critic-grad-norm", type=float, default=1.0)

    ap.add_argument(
        "--moda-gate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable MoDA quality-gated style rewards with hard no-flip guard",
    )
    ap.add_argument("--moda-quantile-start", type=float, default=0.40)
    ap.add_argument("--moda-quantile-end", type=float, default=0.50)
    ap.add_argument("--alpha-start", type=float, default=0.60)
    ap.add_argument("--alpha-end", type=float, default=0.30)
    ap.add_argument("--total-updates", type=int, default=100)
    ap.add_argument("--curriculum", default="0:150,1000:200,2000:250")
    ap.add_argument("--fallback-turns", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    server = AsyncImpalaLearnerServer(args)
    server.serve_until_stopped()


if __name__ == "__main__":
    main()
