#!/usr/bin/env python3
"""Unified Canonical Full-Control Evaluator, Failure-Mode Clusterer & Promotion Gate.

Replaces legacy overlapping scripts (`eval_fc_checkpoint.py`, `eval_genuine_endings.py`,
`fc_eval_360t_rigor.py`, `run_p5_arm_eval.py`, `fc_fishtest_gate.py`) with a single
zero-drift evaluation engine supporting three modes:

  1. `sealed`:
     360-turn genuine-ending evaluation across configurable difficulties
     (`prince`, `king`, `emperor`, `immortal`, `deity`, optional `vs_m13`), maps
     (Pangaea/Continents/Archipelago), and mirrored seats. Enforces `cp_leak == 0`
     and pins binary/DB/Lua SHA256 hashes in every game row and manifest.

  2. `fishtest`:
     Paired Champion-vs-Challenger head-to-head (`CIV5_FC_OPP_WEIGHTS` swapped Seat-0
     mirrors on identical seeds) plus optional CP grounding anchors, using exact
     `stats_ci.paired_delta_bootstrap_ci`, `stats_ci.exact_mcnemar_pvalue`, Wilson CI,
     and Elo delta.

  3. `gpu_transfer`:
     Accepts a `.pt` or `.cvfc` checkpoint (including checkpoints trained in
     `NativeCivRLGPUEnv`), exports `.cvfc v1` automatically if needed, evaluates in
     real `civ5-headless`, and logs the GPU-vs-Real-BNW transfer gap.

Outputs:
  - `<out_dir>/eval_games.jsonl`: Per-game structured telemetry rows with T50/T100/T150/
    T200/terminal snapshots, bankruptcy/happiness metrics, Space-closing funnel, and
    deterministic `loss_cause`.
  - `<out_dir>/eval_summary.json`: Run manifest (pinned SHA256 hashes), per-difficulty
    metrics + 95% Wilson & clustered CIs, failure-mode histograms + top failing seeds,
    and automatic Council Promotion Gate verdict (`PROMOTE` / `NO-PROMOTE` +
    `DEITY_CERTIFIED` tag).
  - Optional append to `experiments/results.jsonl` when `--record-result` is passed.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

try:
    from civ_ai.civ5.eval import stats_ci  # noqa: E402
    from civ_ai.civ5.eval.stats_ci import (  # noqa: E402
        clustered_bootstrap_ci,
        exact_mcnemar_pvalue,
        format_metric_ci,
        paired_delta_bootstrap_ci,
        summarize_suite_rows,
    )
except ImportError:
    stats_ci = None  # type: ignore[assignment]
    clustered_bootstrap_ci = None  # type: ignore[assignment]
    exact_mcnemar_pvalue = None  # type: ignore[assignment]
    format_metric_ci = None  # type: ignore[assignment]
    paired_delta_bootstrap_ci = None  # type: ignore[assignment]
    summarize_suite_rows = None  # type: ignore[assignment]

MAPS_DEFAULT: Tuple[str, ...] = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")

DIFFICULTY_SPECS: Dict[str, Tuple[str, int, bool]] = {
    # canonical_name -> (civ5_handicap_enum, opp_handicap_pct, vs_m13)
    "prince": ("HANDICAP_PRINCE", 100, False),
    "king": ("HANDICAP_KING", 100, False),
    "emperor": ("HANDICAP_EMPEROR", 100, False),
    "immortal": ("HANDICAP_IMMORTAL", 100, False),
    "deity": ("HANDICAP_DEITY", 100, False),
    "vs_m13": ("HANDICAP_PRINCE", 100, True),
}

DIFFICULTY_ALIASES: Dict[str, str] = {
    "fp": "prince",
    "fair_prince": "prince",
    "prince": "prince",
    "king": "king",
    "king_100": "king",
    "emp": "emperor",
    "emperor": "emperor",
    "emperor_100": "emperor",
    "imm": "immortal",
    "immortal": "immortal",
    "immortal_100": "immortal",
    "deity": "deity",
    "deity_100": "deity",
    "vs_m13": "vs_m13",
    "m13": "vs_m13",
}

# Longest-Processing-Time (LPT) scheduling priorities matching measured BNW wall times
# (Deity Pangaea up to 724s max vs Prince Archipelago ~130s).
LPT_DIFFICULTY_ORDER: Dict[str, int] = {
    "deity": 0,
    "immortal": 1,
    "emperor": 2,
    "king": 3,
    "h2h": 4,
    "vs_m13": 5,
    "prince": 6,
}

LPT_MAP_ORDER: Dict[str, int] = {
    "pangaea.lua": 0,
    "pangaea": 0,
    "continents.lua": 1,
    "continents": 1,
    "archipelago.lua": 2,
    "archipelago": 2,
}


def _lpt_difficulty_rank(diff: Any) -> int:
    raw = str(diff or "").strip().lower()
    canon = DIFFICULTY_ALIASES.get(raw, raw)
    return LPT_DIFFICULTY_ORDER.get(canon, 99)


def _lpt_map_rank(map_name: Any) -> int:
    raw = Path(str(map_name or "")).name.strip().lower()
    if raw in LPT_MAP_ORDER:
        return LPT_MAP_ORDER[raw]
    stem = raw[:-4] if raw.endswith(".lua") else raw
    return LPT_MAP_ORDER.get(stem, 99)


def sort_difficulties_lpt(difficulties: Sequence[str]) -> List[str]:
    """Sort canonical difficulty names in LPT order: deity -> immortal -> emperor -> king -> prince."""
    return sorted(
        list(difficulties),
        key=lambda d: (_lpt_difficulty_rank(d), str(d).strip().lower()),
    )


def sort_jobs_lpt(jobs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Sort evaluation jobs in true Longest-Processing-Time (LPT) order.

    Slowest / hardest games always launch first to eliminate tail stragglers:
      difficulty: deity -> immortal -> emperor -> king -> (h2h/vs_m13) -> prince
      map:        Pangaea.lua -> Continents.lua -> Archipelago.lua
    Deterministic tie-break by (seed, seat, arm) without mutating the input list.
    """
    return sorted(
        jobs,
        key=lambda j: (
            _lpt_difficulty_rank(j.get("difficulty")),
            _lpt_map_rank(j.get("map")),
            int(j.get("seed", 0) or 0),
            int(j.get("seat", 0) or 0),
            str(j.get("arm", "")),
        ),
    )

VICTORY_ID_TO_NAME: Dict[int, str] = {
    0: "TIME",
    1: "SPACE",
    2: "DOM",
    3: "CULT",
    4: "DIPLO",
}

LOSS_CAUSES: Tuple[str, ...] = (
    "win",
    "early_unhappiness_trap",
    "early_cap_fall",
    "military_collapse",
    "space_stall",
    "rival_victory",
    "economy_bankruptcy",
    "tech_lag",
    "time_loss",
    "infra_error",
)

LOSS_CAUSE_CONFIDENCE_HYPOTHESIS: str = "hypothesis"
LOSS_CAUSE_CONFIDENCE_VERIFIED: str = "counterfactual_verified"
LOSS_CAUSE_CONFIDENCE_REFUTED: str = "refuted"

DEITY_MILESTONES: Tuple[str, ...] = (
    "NONE",
    "INITIAL_BREAKTHROUGH",
    "EARLY_COMPETENCE",
    "COMPETITIVE",
    "STRONG",
    "EXCEPTIONAL",
    "DEITY_CERTIFIED",
)

DEFAULT_MIN_PAIRED_GAMES: int = 18
DEFAULT_MIN_NET_WINS: int = 2
DEITY_CERT_MIN_GAMES: int = 36

SNAPSHOT_TURNS: Tuple[int, ...] = (50, 100, 150, 200)

_GAME_OVER_RE = re.compile(
    r"game over on turn\s+(\d+):\s+winning team\s+(-?\d+),\s+victory type\s+(-?\d+)",
    re.I,
)
_OWNERSHIP_RE = re.compile(
    r"\[FC-OWNERSHIP-SUMMARY\].*seat=(\d+).*neural_ownership_pct=([0-9.]+)%.*cp_leak=(\d+).*unhandled=(\d+)"
)
_OWNERSHIP_FALLBACK_RE = re.compile(
    r"neural_ownership_pct=([0-9.]+)%.*cp_leak=(\d+)(?:.*unhandled=(\d+))?"
)
_SPACE_SEAT_RE = re.compile(r"\bseat=(-?\d+)\b")
_SPACE_KV_RE = re.compile(
    r"\b(rocketry_turn|apollo_offered|apollo_picked|apollo_done_turn|apollo_turn|"
    r"ss_parts_offered|ss_parts_picked|ss_parts_added|ss_parts)=(-?\d+)\b"
)
_SPACE_SUMMARY_MARKER_RE = re.compile(
    r"\[(?:FC-)?SPACE-(?:SUMMARY|FUNNEL)\]|"
    r"\b(?:rocketry_turn|apollo_done_turn|ss_parts_added|apollo_offered|ss_parts_offered)=",
    re.I,
)

# Compact `.fct1` binary record headers (matching cpp/policy/CivFullControlNet.h & fct1_stream_reader.py)
_FCT1_HDR = struct.Struct("<6I")
_FCT1_FTYPE = struct.Struct("<I")
_FCT1_WMETA = struct.Struct("<Iii2h4B")
_FCT1_DMETA = struct.Struct("<2i4BI4h2f")

_CVFC_MAGIC = 0x43465643
_CVFC_VERSION = 1


# ============================================================================
# Statistical Wrappers (delegating paired/clustered/McNemar directly to stats_ci)
# ============================================================================
def wilson_ci_95(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Exact 95% Wilson score confidence interval for binomial proportion `k / n`."""
    fn = getattr(stats_ci, "wilson_ci_95", None) or getattr(stats_ci, "wilson_ci", None)
    if callable(fn):
        lo, hi = fn(k, n)
        return (float(lo), float(hi))
    if n <= 0:
        return (0.0, 0.0)
    p = max(0.0, min(1.0, float(k) / float(n)))
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n))
    return (max(0.0, center - half), min(1.0, center + half))


def elo_from_winrate(p: float, eps: float = 1e-6) -> float:
    """Logistic Elo delta corresponding to win-rate `p` in `(0, 1)`."""
    fn = getattr(stats_ci, "elo_from_winrate", None)
    if callable(fn):
        return float(fn(p))
    p_c = max(eps, min(1.0 - eps, float(p)))
    return 400.0 * math.log10(p_c / (1.0 - p_c))


# ============================================================================
# Hashing & Artifact Pinning
# ============================================================================
def check_fleet_engine_fow(engine_sha256: str) -> None:
    """Block known information leaks even if the binary is renamed."""
    if engine_sha256 in {
        "7572583055a31b8f3557cef4e84a4a9c8351876cf6cf2fb101af0e0173e90049",
        "cbad3204d7184a8fde60f42c179ad732fb853e59a21069ad87a5963b595a8bc2",
    }:
        raise ValueError("FoW quarantine: rebuild and recertify foreign trade destination visibility before fleet use")
    # RunProactiveDiplomacy consulted the rival's answer before offering friendship.
    if engine_sha256 in {
        "4c8f5892f0d261653e2a598cfeb5889bd3f43d8c7b889ab2b554689b7b6f80f9",  # v17-arb1281-trade-avx2
        "d1b8160da1bcc70993476eda18fafb61ed4e18bd25f1b6608df1cd87089317b1",  # v17-arb1284-move-avx2
        "15134fcfdf5178f13fa4ef0a46d640d920104c83a7b17cb20c29e8d68ea568f5",  # v17-bm1-warswitch-avx2
        "a51ffde0183bd4cf8b8c706fcc6946daccac15eb48459a90da9b07427e5ed040",  # v17-gate0-rebuild
        "5e6b6bad1e4c2a44ccecf3a028e23870454ca5d52f7e9e4780245bfe0232f9e8",  # v18-multi-victory-avx2
        "f05de66011f503114197289ef03b1a191637cd7ca5d4d35a012e88d3e1d7331c",  # v18b-22623a1-avx2
        "fe4fde6142d13122af108f1d7d355756481c1ec5e8c5c90f5c0de8d4fbf1339a",  # v18b-565f474-avx2
        "8dc3eed2f7093b2baac5322213db952b927102131fd8bc5fd7063d769b04cf40",  # v18b-arb1281-trade-avx2
        "97d771ed621af314b6f1c8808b697d11cfd2579b365c5eab7cfdd6e4cbe2a954",  # v18b-arb1288-move-avx2
    }:
        raise ValueError("FoW quarantine: rebuild and recertify friendship proposal visibility before fleet use")


def sha256_file(path: Path) -> str:
    if not path.is_file():
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tree(root: Path) -> str:
    if root.is_file():
        return sha256_file(root)
    if not root.is_dir():
        return ""
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            h.update(rel.encode("utf-8"))
            h.update(b"\x00")
            h.update(sha256_file(p).encode("ascii"))
            h.update(b"\n")
    return h.hexdigest()


def normalize_difficulty(name: str) -> str:
    key = name.strip().lower()
    if key in DIFFICULTY_ALIASES:
        return DIFFICULTY_ALIASES[key]
    raise ValueError(f"Unknown difficulty '{name}'. Supported: {sorted(DIFFICULTY_SPECS.keys())}")


def _discover_lua_flags(lua_root: Path) -> List[str]:
    flags: List[str] = []
    for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
        sd = lua_root / sub
        if sd.is_dir():
            flags.extend(["--scripts", str(sd)])
    if not flags and lua_root.exists():
        flags.extend(["--scripts", str(lua_root)])
    return flags


def _discover_m13_env(m13_dir: Optional[Path]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if m13_dir is None or not m13_dir.is_dir():
        return out
    specs = (
        ("CIV5_NN_WEIGHTS", "CIV5_NN_MODE", ("policy_major_ema.cvnn", "policy_v3.cvnn", "policy.cvnn")),
        ("CIV5_TACTICAL_NN_WEIGHTS", "CIV5_TACTICAL_NN_MODE", ("policy_tactical_ema.cvnn", "policy_tactical.cvnn")),
        ("CIV5_DIPLO_NN_WEIGHTS", "CIV5_DIPLO_NN_MODE", ("policy_diplo_ema.cvnn", "policy_diplo.cvnn")),
        ("CIV5_CIVICS_NN_WEIGHTS", "CIV5_CIVICS_NN_MODE", ("policy_civics_ema.cvnn", "policy_civics.cvnn")),
    )
    for w_env, m_env, cands in specs:
        for fn in cands:
            p = m13_dir / fn
            if p.is_file():
                out[w_env] = str(p.resolve())
                out[m_env] = "greedy"
                break
    return out


# ============================================================================
# .pt -> .cvfc v1 Checkpoint Normalization (supports NativeCivRLGPUEnv exports)
# ============================================================================
def validate_cvfc_v1(path: Path) -> Dict[str, int]:
    """Validate `.cvfc v1` magic, version, and header integrity."""
    raw = path.read_bytes()
    if len(raw) < 64:
        raise ValueError(f"Truncated .cvfc file ({len(raw)} bytes): {path}")
    vals = struct.unpack("<16I", raw[:64])
    magic, version, arch_type, d_model, n_heads, w_layers, a_layers = vals[:7]
    total_floats = vals[15]
    if magic != _CVFC_MAGIC:
        raise ValueError(f"Invalid .cvfc magic 0x{magic:08X} in {path}")
    if version != _CVFC_VERSION:
        raise ValueError(f"Unsupported .cvfc version {version} in {path} (expected v{_CVFC_VERSION})")
    expected_bytes = 64 + 4 * total_floats
    if len(raw) != expected_bytes:
        raise ValueError(f"Size mismatch in {path}: got {len(raw)} bytes, expected {expected_bytes}")
    return {
        "version": int(version),
        "arch_type": int(arch_type),
        "d_model": int(d_model),
        "n_heads": int(n_heads),
        "world_layers": int(w_layers),
        "action_layers": int(a_layers),
        "total_floats": int(total_floats),
    }


def ensure_cvfc_v1(ckpt_path: Path, export_dir: Path) -> Tuple[Path, Dict[str, Any]]:
    """Accept a `.cvfc` or `.pt`/`.pth` checkpoint and guarantee a verified `.cvfc v1` file."""
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    if ckpt_path.suffix.lower() == ".cvfc":
        hdr = validate_cvfc_v1(ckpt_path)
        return ckpt_path, {"exported_from_pt": False, "cvfc_path": str(ckpt_path), "header": hdr}

    import torch
    from civ_ai.civ5.models.pure_civformer import DeepSetsPoolNet, PureCivFormer, export_cvfc_binary

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = "pure_civformer"
    arch_kwargs: Dict[str, Any] = {
        "d_model": 128,
        "n_heads": 4,
        "world_layers": 6,
        "action_layers": 2,
        "d_ffn": 384,
        "d_mem": 64,
    }
    state_dict: Mapping[str, Any]
    if isinstance(ckpt, dict):
        if "arch" in ckpt and isinstance(ckpt["arch"], str):
            arch = ckpt["arch"]
        if isinstance(ckpt.get("arch_kwargs"), dict):
            ak = ckpt["arch_kwargs"]
            arch = str(ak.get("arch", arch))
            for k in ("d_model", "n_heads", "world_layers", "action_layers", "d_ffn", "d_ffn_world", "d_ffn_action", "d_mem"):
                if k in ak:
                    arch_kwargs[k] = ak[k]
        if "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        elif "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        elif "policy_state_dict" in ckpt:
            state_dict = ckpt["policy_state_dict"]
        else:
            state_dict = ckpt
    else:
        raise ValueError(f"Unsupported .pt checkpoint format in {ckpt_path}")

    # Infer d_model / layers directly from weights if arch_kwargs was omitted (e.g. raw GPU RL save)
    if "world_in.weight" in state_dict:
        arch_kwargs["d_model"] = int(state_dict["world_in.weight"].shape[0])
    if "mem_gru.weight_hh" in state_dict:
        arch_kwargs["d_mem"] = int(state_dict["mem_gru.weight_hh"].shape[1])
    w_indices = [
        int(k.split(".")[1])
        for k in state_dict.keys()
        if k.startswith("world_blocks.") and len(k.split(".")) > 2 and k.split(".")[1].isdigit()
    ]
    a_indices = [
        int(k.split(".")[1])
        for k in state_dict.keys()
        if k.startswith("action_blocks.") and len(k.split(".")) > 2 and k.split(".")[1].isdigit()
    ]
    if w_indices:
        arch_kwargs["world_layers"] = max(w_indices) + 1
    if a_indices:
        arch_kwargs["action_layers"] = max(a_indices) + 1
    if "world_blocks.0.ffn1.weight" in state_dict:
        arch_kwargs["d_ffn_world"] = int(state_dict["world_blocks.0.ffn1.weight"].shape[0])
    if "action_blocks.0.ffn1.weight" in state_dict:
        arch_kwargs["d_ffn_action"] = int(state_dict["action_blocks.0.ffn1.weight"].shape[0])

    d_ffn_w = int(arch_kwargs.get("d_ffn_world", arch_kwargs.get("d_ffn", 384)))
    d_ffn_a = int(arch_kwargs.get("d_ffn_action", arch_kwargs.get("d_ffn", 384)))
    if arch == "deepsets":
        model = DeepSetsPoolNet(
            d_model=int(arch_kwargs["d_model"]),
            world_layers=int(arch_kwargs["world_layers"]),
            action_layers=int(arch_kwargs["action_layers"]),
            d_ffn_world=d_ffn_w,
            d_ffn_action=d_ffn_a,
            d_mem=int(arch_kwargs["d_mem"]),
        )
    else:
        model = PureCivFormer(
            d_model=int(arch_kwargs["d_model"]),
            n_heads=int(arch_kwargs["n_heads"]),
            world_layers=int(arch_kwargs["world_layers"]),
            action_layers=int(arch_kwargs["action_layers"]),
            d_ffn_world=d_ffn_w,
            d_ffn_action=d_ffn_a,
            d_mem=int(arch_kwargs["d_mem"]),
        )
    model.load_state_dict(state_dict, strict=True)
    export_dir.mkdir(parents=True, exist_ok=True)
    out_cvfc = export_dir / f"{ckpt_path.stem}.cvfc"
    export_meta = export_cvfc_binary(model, out_cvfc)
    hdr = validate_cvfc_v1(out_cvfc)
    return out_cvfc, {
        "exported_from_pt": True,
        "source_pt": str(ckpt_path),
        "cvfc_path": str(out_cvfc),
        "export_meta": export_meta,
        "header": hdr,
    }


# ============================================================================
# Zero-Wonder VTS & Telemetry Parsers (summary.csv, events.csv, audit.json, .fct1)
# ============================================================================
def _fv(row: Mapping[str, Any], *keys: str, default: float = 0.0) -> float:
    for k in keys:
        if k in row and row[k] not in (None, ""):
            try:
                return float(row[k])
            except (TypeError, ValueError):
                continue
    return default


def _has_any_key(row: Mapping[str, Any], *keys: str) -> bool:
    return any(k in row and row[k] not in (None, "") for k in keys)


def _opt_nonneg_int(val: Any) -> Optional[int]:
    """Parse an optional non-negative integer (treats None/empty/bool/negative/-1 as None)."""
    if val is None or val == "" or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(fv) or math.isinf(fv) or fv < 0.0:
        return None
    return int(fv)


def is_bankrupt_turn(gpt: float, treasury: Optional[float]) -> bool:
    """Canonical bankruptcy detector (matches CivFullControlTeacher & v21/v22 telemetry)."""
    if treasury is None:
        return gpt <= -5.0
    return (treasury <= 0.0 and gpt < 0.0) or (gpt <= -5.0 and treasury < 50.0)


def compute_zero_wonder_vts(rows: Sequence[Mapping[str, Any]]) -> Tuple[Dict[int, float], Dict[int, int]]:
    """Unified Zero-Wonder Real-Empire VTS shares and 1-based ranks (identical to Training VTS)."""
    if not rows:
        return {}, {}
    tot_sci = max(1e-6, sum(max(0.0, _fv(r, "science")) for r in rows))
    tot_cit = max(1e-6, sum(max(0.0, _fv(r, "cities")) for r in rows))
    tot_mil = max(1e-6, sum(max(0.0, _fv(r, "military_might", "might")) for r in rows))
    tot_prd = max(1e-6, sum(max(0.0, _fv(r, "production", "prod")) for r in rows))
    tot_pop = max(1e-6, sum(max(0.0, _fv(r, "population", "pop")) for r in rows))
    tot_tec = max(1e-6, sum(max(0.0, _fv(r, "techs")) for r in rows))

    scored: List[Tuple[float, int]] = []
    for r in rows:
        pid = int(_fv(r, "player", "seat", default=-1))
        if pid < 0:
            continue
        c_i = max(0.0, _fv(r, "cities"))
        al_raw = r.get("alive", None)
        is_alive = (c_i > 0.0) and (al_raw in (None, "") or int(float(al_raw)) == 1)
        if not is_alive:
            vv = -1.0
        else:
            vv = (
                0.24 * (max(0.0, _fv(r, "science")) / tot_sci)
                + 0.18 * (c_i / tot_cit)
                + 0.18 * (max(0.0, _fv(r, "military_might", "might")) / tot_mil)
                + 0.15 * (max(0.0, _fv(r, "production", "prod")) / tot_prd)
                + 0.15 * (max(0.0, _fv(r, "population", "pop")) / tot_pop)
                + 0.10 * (max(0.0, _fv(r, "techs")) / tot_tec)
            )
        scored.append((vv, pid))
    scored.sort(reverse=True)
    vts_vals: Dict[int, float] = {}
    vts_ranks: Dict[int, int] = {}
    n_players = max(6, len(scored))
    for rk, (vv, pid) in enumerate(scored, start=1):
        vts_vals[pid] = round(max(0.0, vv), 4)
        vts_ranks[pid] = n_players if vv < 0.0 else rk
    return vts_vals, vts_ranks


def _row_to_snapshot(row: Optional[Mapping[str, Any]], turn_fallback: int = 0) -> Dict[str, Any]:
    if not row:
        return {
            "turn": turn_fallback,
            "alive": False,
            "cities": 0,
            "pop": 0,
            "sci": 0,
            "prod": 0,
            "gpt": 0.0,
            "treasury": 0,
            "happiness": 0,
            "techs": 0,
            "military": 0,
            "military_units": 0,
            "workers": 0,
            "improved_plots": None,
            "wonders": 0,
            "score": 0,
        }
    cities = int(_fv(row, "cities"))
    al_raw = row.get("alive", None)
    alive = (cities > 0) and (al_raw in (None, "") or int(float(al_raw)) == 1)
    return {
        "turn": int(_fv(row, "turn", default=float(turn_fallback))),
        "alive": alive,
        "cities": cities,
        "pop": int(_fv(row, "population", "pop")),
        "sci": int(_fv(row, "science")),
        "prod": int(_fv(row, "production", "prod")),
        "gpt": round(_fv(row, "gold_per_turn", "gpt", "net_gpt"), 2),
        "treasury": int(_fv(row, "gold", "treasury")),
        "happiness": int(_fv(row, "happiness")),
        "techs": int(_fv(row, "techs")),
        "military": int(_fv(row, "military_might", "might")),
        "military_units": int(_fv(row, "military_units", "units")),
        "workers": int(_fv(row, "workers")),
        "improved_plots": _opt_nonneg_int(row.get("improved_plots")),
        "wonders": int(_fv(row, "wonders")),
        "score": int(_fv(row, "score")),
    }


def parse_summary_csv(summary_csv: Path, seat: int = 0) -> Dict[str, Any]:
    """Parse `summary.csv` into T50/T100/T150/T200/terminal snapshots + bankruptcy/VTS telemetry."""
    out: Dict[str, Any] = {
        "summary_valid": False,
        "end_turn": 0,
        "snapshots": {
            "t50": _row_to_snapshot(None, 50),
            "t100": _row_to_snapshot(None, 100),
            "t150": _row_to_snapshot(None, 150),
            "t200": _row_to_snapshot(None, 200),
            "terminal": _row_to_snapshot(None, 0),
        },
        "bankrupt_turns": 0,
        "first_bankrupt_turn": None,
        "min_gpt": 0.0,
        "unhappy_turns": 0,
        "score": 0,
        "score_rank": 6,
        "zero_wonder_vts": 0.0,
        "zero_wonder_vts_rank": 6,
        "summary_winner": -1,
        "space": {
            "rocketry_turn": None,
            "apollo_offered": None,
            "apollo_picked": None,
            "apollo_done_turn": None,
            "ss_parts_offered": None,
            "ss_parts_picked": None,
            "ss_parts_added": None,
            "present": False,
        },
    }
    if not summary_csv.is_file():
        return out

    rows_by_turn: Dict[int, List[Dict[str, str]]] = {}
    seat_by_turn: Dict[int, Dict[str, str]] = {}
    with open(summary_csv, "r", encoding="utf-8", errors="replace") as fp:
        for row in csv.DictReader(fp):
            t = int(_fv(row, "turn", default=-1))
            if t < 0:
                continue
            rows_by_turn.setdefault(t, []).append(row)
            pid = int(_fv(row, "player", "seat", default=-1))
            if pid == seat:
                seat_by_turn[t] = row

    if not rows_by_turn or not seat_by_turn:
        return out

    turns_sorted = sorted(rows_by_turn.keys())
    end_turn = turns_sorted[-1]
    out["end_turn"] = end_turn
    out["summary_valid"] = True

    # Bankruptcy, unhappiness & optional Space columns scan across all turns for Seat
    bankrupt_turns = 0
    first_bankrupt_turn: Optional[int] = None
    unhappy_turns = 0
    min_gpt: Optional[float] = None
    space_info = out["space"]

    for t in sorted(seat_by_turn.keys()):
        r = seat_by_turn[t]
        # Optional Space columns (only populated if emitted by summary.csv)
        if _has_any_key(r, "rocketry_turn"):
            space_info["present"] = True
            rt_v = _opt_nonneg_int(r.get("rocketry_turn"))
            if rt_v is not None and (space_info["rocketry_turn"] is None or rt_v < space_info["rocketry_turn"]):
                space_info["rocketry_turn"] = rt_v
        if _has_any_key(r, "has_rocketry", "rocketry"):
            space_info["present"] = True
            if _fv(r, "has_rocketry", "rocketry") >= 1.0 and space_info["rocketry_turn"] is None:
                space_info["rocketry_turn"] = t
        if _has_any_key(r, "apollo_done_turn"):
            space_info["present"] = True
            ad_v = _opt_nonneg_int(r.get("apollo_done_turn"))
            if ad_v is not None and (space_info["apollo_done_turn"] is None or ad_v < space_info["apollo_done_turn"]):
                space_info["apollo_done_turn"] = ad_v
        if _has_any_key(r, "apollo_done", "has_apollo"):
            space_info["present"] = True
            if _fv(r, "apollo_done", "has_apollo") >= 1.0 and space_info["apollo_done_turn"] is None:
                space_info["apollo_done_turn"] = t
        if _has_any_key(r, "ss_parts_added", "ss_parts", "spaceship_parts"):
            space_info["present"] = True
            for _sk in ("ss_parts_added", "ss_parts", "spaceship_parts"):
                if _sk in r and r[_sk] not in (None, ""):
                    sv = _opt_nonneg_int(r[_sk])
                    if sv is not None:
                        sv = min(6, sv)
                        space_info["ss_parts_added"] = (
                            sv if space_info["ss_parts_added"] is None else max(space_info["ss_parts_added"], sv)
                        )
                    break
        for _ck in ("apollo_offered", "apollo_picked", "ss_parts_offered", "ss_parts_picked"):
            if _has_any_key(r, _ck):
                space_info["present"] = True
                cv = _opt_nonneg_int(r.get(_ck))
                if cv is not None:
                    space_info[_ck] = cv if space_info[_ck] is None else max(space_info[_ck], cv)

        cities = int(_fv(r, "cities"))
        al_raw = r.get("alive", None)
        alive = (cities > 0) and (al_raw in (None, "") or int(float(al_raw)) == 1)
        if not alive:
            continue
        has_gpt = _has_any_key(r, "gold_per_turn", "gpt", "net_gpt")
        has_tr = _has_any_key(r, "gold", "treasury")
        if has_gpt:
            gpt = _fv(r, "gold_per_turn", "gpt", "net_gpt")
            min_gpt = gpt if min_gpt is None else min(min_gpt, gpt)
            treas = _fv(r, "gold", "treasury") if has_tr else None
            if is_bankrupt_turn(gpt, treas):
                bankrupt_turns += 1
                if first_bankrupt_turn is None:
                    first_bankrupt_turn = t
        if _has_any_key(r, "happiness") and _fv(r, "happiness") < 0.0:
            unhappy_turns += 1

    out["bankrupt_turns"] = bankrupt_turns
    out["first_bankrupt_turn"] = first_bankrupt_turn
    out["min_gpt"] = round(min_gpt, 2) if min_gpt is not None else 0.0
    out["unhappy_turns"] = unhappy_turns

    # Snapshots at T50 / T100 / T150 / T200 / terminal
    seat_turns = sorted(seat_by_turn.keys())
    for snap_t in SNAPSHOT_TURNS:
        key = f"t{snap_t}"
        if snap_t in seat_by_turn:
            out["snapshots"][key] = _row_to_snapshot(seat_by_turn[snap_t], snap_t)
        else:
            prev_t = max((tt for tt in seat_turns if tt <= snap_t), default=None)
            if prev_t is not None:
                out["snapshots"][key] = _row_to_snapshot(seat_by_turn[prev_t], prev_t)
    term_row = seat_by_turn.get(end_turn) or seat_by_turn[seat_turns[-1]]
    out["snapshots"]["terminal"] = _row_to_snapshot(term_row, end_turn)
    out["score"] = out["snapshots"]["terminal"]["score"]

    # Score rank & Zero-Wonder VTS at end_turn
    last_rows = rows_by_turn[end_turn]
    sc_sorted = sorted(
        [
            (
                1 if (_fv(r, "cities") > 0 and (r.get("alive") in (None, "") or int(float(r["alive"])) == 1)) else 0,
                int(_fv(r, "score")),
                int(_fv(r, "player", "seat", default=-1)),
            )
            for r in last_rows
        ],
        reverse=True,
    )
    for rk, (al_i, _sc, pid) in enumerate(sc_sorted, start=1):
        if pid == seat:
            out["score_rank"] = max(6, len(sc_sorted)) if al_i == 0 else rk
            break

    for r in last_rows:
        vflag = str(r.get("winner", r.get("won", ""))).strip().lower()
        if vflag in ("1", "true", "yes"):
            out["summary_winner"] = int(_fv(r, "player", "seat", default=-1))
            break

    vts_vals, vts_ranks = compute_zero_wonder_vts(last_rows)
    out["zero_wonder_vts"] = vts_vals.get(seat, 0.0)
    out["zero_wonder_vts_rank"] = vts_ranks.get(seat, 6)
    return out


XRAY_EVENT_TYPES = frozenset({
    "dow",
    "tech",
    "tech_acquired",
    "building",
    "project",
    "ss_part_added",
    "city_found",
    "gp_born",
    "unit_killed",
})

SPACE_TECH_KEY_MAP: Tuple[Tuple[str, str], ...] = (
    ("TECH_ROCKETRY", "rocketry_turn"),
    ("TECH_ADVANCED_BALLISTICS", "advanced_ballistics_turn"),
    ("TECH_SATELLITES", "satellites_turn"),
    ("TECH_PARTICLE_PHYSICS", "particle_physics_turn"),
    ("TECH_NANOTECHNOLOGY", "nanotechnology_turn"),
    ("TECH_ECOLOGY", "ecology_turn"),
)

NON_COMBAT_UNIT_CLASSES: frozenset[str] = frozenset({
    "SETTLER",
    "WORKER",
    "WORKBOAT",
    "WORK_BOAT",
    "CARAVAN",
    "CARGO_SHIP",
    "MISSIONARY",
    "INQUISITOR",
    "ARCHAEOLOGIST",
    "SCIENTIST",
    "ENGINEER",
    "MERCHANT",
    "ARTIST",
    "WRITER",
    "MUSICIAN",
    "PROPHET",
    "GREAT_SCIENTIST",
    "GREAT_ENGINEER",
    "GREAT_MERCHANT",
    "GREAT_ARTIST",
    "GREAT_WRITER",
    "GREAT_MUSICIAN",
    "GREAT_PROPHET",
    "GREAT_GENERAL",
    "GREAT_ADMIRAL",
    "GREAT_PERSON",
    "SS_BOOSTER",
    "SS_COCKPIT",
    "SS_ENGINE",
    "SS_STASIS_CHAMBER",
})


def is_non_combat_unit_class(unit_class: str) -> bool:
    """Return True if `unit_class` is a civilian, Great Person, trade unit, Work Boat, SS part, or unknown."""
    raw = str(unit_class or "").strip().upper()
    if not raw:
        return True
    norm = raw[len("UNITCLASS_"):] if raw.startswith("UNITCLASS_") else raw
    if norm.startswith("UNIT_"):
        norm = norm[len("UNIT_"):]
    if not norm or norm == "UNKNOWN":
        return True
    if norm in NON_COMBAT_UNIT_CLASSES:
        return True
    if norm.startswith("SS_"):
        return True
    return False


def classify_major_civ_combat_kill_delta(
    a_id: int,
    b_id: int,
    a_civ: str,
    b_civ: str,
    detail: str,
    *,
    seat: int = 0,
    max_major_civs: int = 22,
) -> int:
    """Classify one `events.csv` `unit_killed` row for causal major-civ combat K/D shaping.

    Returns:
      +1 if `seat` killed an enemy major-civ non-civilian combat unit,
      -1 if `seat` lost an own non-civilian combat unit to an enemy major civ,
       0 otherwise (Barbarians, City-States, civilians, Great People, trade units,
         Missionaries, Work Boats, SS parts, self-kills, or unrelated civs).
    """
    if a_id != seat and b_id != seat:
        return 0
    if a_id == b_id:
        return 0
    if not (0 <= a_id < max_major_civs and 0 <= b_id < max_major_civs):
        return 0
    a_civ_lo = str(a_civ or "").strip().lower()
    b_civ_lo = str(b_civ or "").strip().lower()
    if "barbarian" in a_civ_lo or "barbarian" in b_civ_lo:
        return 0
    parts = [tok.strip() for tok in str(detail or "").split("|")]
    parts_lo = [tok.lower() for tok in parts]
    for tok in parts_lo:
        if tok in (
            "barbarian=1",
            "barbarian=true",
            "is_barbarian=1",
            "is_barbarian=true",
            "civilian=1",
            "civilian=true",
            "is_civilian=1",
            "is_civilian=true",
            "combat=0",
            "combat=false",
            "is_combat=0",
            "is_combat=false",
        ):
            return 0
    unit_cls = parts[1] if len(parts) >= 2 else ""
    if is_non_combat_unit_class(unit_cls):
        return 0
    if a_id == seat:
        return 1
    if b_id == seat:
        return -1
    return 0


def parse_xray_events_csv(events_path: Union[Path, str], seat: int = 0) -> Dict[str, Any]:
    """Parse authoritative sparse `v25_3` X-Ray telemetry from `events.csv`.

    Extracts:
      - True DoW initiator vs receiver (`seat_dows_initiated`, `seat_dows_received`), using
        authoritative `dow` events whenever present and falling back cleanly to legacy `war`
        rows ONLY on pre-`v25_3` logs.
      - Exact milestone turns (`nc_turn`, `edu_turn`, `sci_theory_turn`, `plastics_turn`,
        `rocketry_turn`, `advanced_ballistics_turn`, `satellites_turn`,
        `particle_physics_turn`, `nanotechnology_turn`, `ecology_turn`,
        `apollo_done_turn`, `ss_parts_added_events`, `first_expand_turn`,
        `gs_born_count`) — all `None` when not achieved (NEVER fabricated).
      - Combat K/D (`units_killed_land`, `units_killed_naval`, `units_killed_embarked`,
        `units_lost_land`, `units_lost_naval`, `units_lost_embarked`, `combat_kd_ratio`)
        plus strictly filtered major-civ non-civilian per-turn K/D deltas
        (`major_combat_kd_by_turn`, `major_combat_kills`, `major_combat_losses`).
    """
    p = Path(events_path)
    out: Dict[str, Any] = {
        "xray_events_present": False,
        "has_dow_events": False,
        "seat_dows_source": "none",
        "seat_dows_initiated": 0,
        "seat_dows_received": None,
        "nc_turn": None,
        "edu_turn": None,
        "sci_theory_turn": None,
        "plastics_turn": None,
        "rocketry_turn": None,
        "advanced_ballistics_turn": None,
        "satellites_turn": None,
        "particle_physics_turn": None,
        "nanotechnology_turn": None,
        "ecology_turn": None,
        "apollo_done_turn": None,
        "ss_parts_added_events": None,
        "first_expand_turn": None,
        "gs_born_count": None,
        "units_killed_land": None,
        "units_killed_naval": None,
        "units_killed_embarked": None,
        "units_lost_land": None,
        "units_lost_naval": None,
        "units_lost_embarked": None,
        "combat_kd_ratio": None,
        "major_combat_kills": 0,
        "major_combat_losses": 0,
        "major_combat_kd_by_turn": {},
    }
    if not p.is_file():
        return out

    xray_present = False
    has_dow = False
    dow_init = 0
    dow_recv = 0
    legacy_war_init = 0
    seat_cities_founded = 0
    gs_born = 0
    k_land = k_naval = k_emb = k_total = 0
    l_land = l_naval = l_emb = l_total = 0
    major_kills = 0
    major_losses = 0
    major_kd_by_turn: Dict[int, int] = {}

    def _min_turn(key: str, t_val: int) -> None:
        cur = out[key]
        if cur is None or t_val < cur:
            out[key] = t_val

    with open(p, "r", encoding="utf-8", errors="replace") as fp:
        for row in csv.DictReader(fp):
            etype = str(row.get("type", "")).strip().lower()
            det = str(row.get("detail", ""))
            det_lo = det.lower()
            a_id = int(_fv(row, "a", default=-1))
            b_id = int(_fv(row, "b", default=-1))
            a_civ = str(row.get("a_civ", ""))
            b_civ = str(row.get("b_civ", ""))
            t = int(_fv(row, "turn", default=0))

            if etype in XRAY_EVENT_TYPES:
                xray_present = True

            if etype == "dow":
                has_dow = True
                if a_id == seat and 0 <= b_id < 22 and b_id != seat:
                    dow_init += 1
                elif b_id == seat and 0 <= a_id < 22 and a_id != seat:
                    dow_recv += 1
            elif etype == "war":
                if a_id == seat and 0 <= b_id < 22 and b_id != seat and "declared" in det_lo:
                    legacy_war_init += 1
            elif etype == "unit_killed":
                parts = [tok.strip().lower() for tok in det.split("|")]
                dom = parts[0] if parts else ""
                emb = any(tok in ("embarked=1", "embarked=true", "embarked", "1", "true") for tok in parts[2:])
                if a_id == seat:
                    k_total += 1
                    if emb:
                        k_emb += 1
                    elif dom in ("naval", "sea"):
                        k_naval += 1
                    elif dom == "land":
                        k_land += 1
                if b_id == seat:
                    l_total += 1
                    if emb:
                        l_emb += 1
                    elif dom in ("naval", "sea"):
                        l_naval += 1
                    elif dom == "land":
                        l_land += 1
                kd_delta = classify_major_civ_combat_kill_delta(
                    a_id, b_id, a_civ, b_civ, det, seat=seat
                )
                if kd_delta > 0:
                    major_kills += 1
                    major_kd_by_turn[t] = major_kd_by_turn.get(t, 0) + 1
                elif kd_delta < 0:
                    major_losses += 1
                    major_kd_by_turn[t] = major_kd_by_turn.get(t, 0) - 1
            elif a_id == seat:
                if etype in ("tech", "tech_acquired", "rocketry", "tech_rocketry"):
                    if "tech_education" in det_lo or det_lo == "education":
                        _min_turn("edu_turn", t)
                    if "tech_scientific_theory" in det_lo or det_lo == "scientific_theory":
                        _min_turn("sci_theory_turn", t)
                    if "tech_plastic" in det_lo or det_lo in ("plastic", "plastics"):
                        _min_turn("plastics_turn", t)
                    if etype in ("rocketry", "tech_rocketry") or "tech_rocketry" in det_lo or det_lo == "rocketry":
                        _min_turn("rocketry_turn", t)
                    if "tech_advanced_ballistics" in det_lo or det_lo == "advanced_ballistics":
                        _min_turn("advanced_ballistics_turn", t)
                    if "tech_satellites" in det_lo or det_lo == "satellites":
                        _min_turn("satellites_turn", t)
                    if "tech_particle_physics" in det_lo or det_lo == "particle_physics":
                        _min_turn("particle_physics_turn", t)
                    if "tech_nanotechnology" in det_lo or det_lo == "nanotechnology":
                        _min_turn("nanotechnology_turn", t)
                    if "tech_ecology" in det_lo or det_lo == "ecology":
                        _min_turn("ecology_turn", t)
                elif etype == "building":
                    if "national_college" in det_lo:
                        _min_turn("nc_turn", t)
                elif etype in ("apollo", "apollo_done", "project_apollo") or (
                    etype in ("project", "project_complete", "wonder") and "apollo" in det_lo
                ):
                    _min_turn("apollo_done_turn", t)
                elif etype in ("ss_part", "ss_part_added", "spaceship_part", "spaceship_part_added"):
                    m_parts = re.search(r"(?:ss_parts_added|ss_parts|parts|total)\s*=\s*(\d+)", det_lo)
                    if m_parts:
                        pv = min(6, int(m_parts.group(1)))
                        cur_ss = out["ss_parts_added_events"]
                        out["ss_parts_added_events"] = pv if cur_ss is None else max(cur_ss, pv)
                    else:
                        out["ss_parts_added_events"] = min(6, int(out["ss_parts_added_events"] or 0) + 1)
                elif etype == "city_found":
                    seat_cities_founded += 1
                    is_cap = "capital=1" in det_lo
                    m_nc = re.search(r"num_cities\s*=\s*(\d+)", det_lo)
                    nc_val = int(m_nc.group(1)) if m_nc else seat_cities_founded
                    if (not is_cap and "capital=0" in det_lo) or nc_val >= 2 or seat_cities_founded >= 2:
                        _min_turn("first_expand_turn", t)
                elif etype == "gp_born":
                    if "scientist" in det_lo:
                        gs_born += 1

    out["xray_events_present"] = xray_present
    out["has_dow_events"] = has_dow
    if has_dow:
        out["seat_dows_source"] = "dow"
        out["seat_dows_initiated"] = dow_init
        out["seat_dows_received"] = dow_recv
    elif xray_present:
        out["seat_dows_source"] = "dow"
        out["seat_dows_initiated"] = 0
        out["seat_dows_received"] = 0
    else:
        out["seat_dows_source"] = "legacy_war"
        out["seat_dows_initiated"] = legacy_war_init
        out["seat_dows_received"] = None

    if xray_present:
        out["gs_born_count"] = gs_born
        out["units_killed_land"] = k_land
        out["units_killed_naval"] = k_naval
        out["units_killed_embarked"] = k_emb
        out["units_lost_land"] = l_land
        out["units_lost_naval"] = l_naval
        out["units_lost_embarked"] = l_emb
        if k_total > 0 or l_total > 0:
            out["combat_kd_ratio"] = round(float(k_total) / float(l_total), 3) if l_total > 0 else round(float(k_total), 3)
        out["major_combat_kills"] = major_kills
        out["major_combat_losses"] = major_losses
        out["major_combat_kd_by_turn"] = {t_k: v for t_k, v in sorted(major_kd_by_turn.items()) if v != 0}

    return out


def capital_event_direction(row: Mapping[str, Any], seat: int) -> int:
    """Return -1 for losing our original capital, +1 for regaining it, else 0."""
    event = str(row.get("type", row.get("event", ""))).strip().lower()
    if event not in ("capture", "city_capture", "city_captured", "city_lost"):
        return 0
    detail = str(row.get("detail", row.get("extra", ""))).lower()
    tokens = set(re.split(r"[|,;\s]+", detail))
    fields = dict(t.split("=", 1) for t in tokens if "=" in t)
    if "orig_owner" in fields and fields["orig_owner"] != str(seat):
        return 0
    # Accept legacy bare markers and tagged rows, including orig_cap-only recaptures.
    if not tokens.intersection({"capital", "own_capital", "cap=1", "capital=1", "orig_cap=1"}):
        return 0
    a = int(_fv(row, "a", "player", "winner", default=-1))
    b = int(_fv(row, "b", "from_player", "old_owner", "loser", default=-1))
    if b == seat or (b < 0 and (
        any(fields.get(k) == str(seat) for k in ("from", "old_owner", "loser"))
        or (event == "city_lost" and a == seat)
    )):
        return -1
    if a == seat and ("orig_owner" in fields or tokens.intersection(
        {"own_capital", "recapture", "recapture=1", "liberated", "liberated=1"}
    )):
        return 1
    return 0


def is_enemy_capital_capture(row: Mapping[str, Any], seat: int) -> bool:
    """Return True when `seat` captures a capital whose original owner is not `seat`."""
    event = str(row.get("type", row.get("event", ""))).strip().lower()
    if event not in ("capture", "city_capture", "city_captured"):
        return False
    a = int(_fv(row, "a", "player", "winner", default=-1))
    b = int(_fv(row, "b", "from_player", "old_owner", "loser", default=-1))
    if a != seat or b == seat:
        return False
    detail = str(row.get("detail", row.get("extra", ""))).lower()
    tokens = set(re.split(r"[|,;\s]+", detail))
    fields = dict(t.split("=", 1) for t in tokens if "=" in t)
    if not tokens.intersection({"capital", "cap=1", "capital=1", "orig_cap=1", "is_capital=1"}):
        return False
    orig_owner = fields.get("orig_owner", fields.get("original_owner"))
    if orig_owner is not None:
        return orig_owner != str(seat)
    if tokens.intersection({"own_capital", "recapture", "recapture=1", "liberated", "liberated=1"}):
        return False
    return True


def parse_war_trace(summary_csv: Union[Path, str], events_csv: Union[Path, str], step: int = 10) -> Dict[str, Any]:
    """Compact all-major war trace for offline declaration-hazard audits (post-game analytics only).

    Records, on a `step`-turn grid, each major's alive flag, military might, cities and land, plus every
    major-vs-major declaration and peace event with its turn. Never fed to a policy or a live decision.
    """
    out: Dict[str, Any] = {"step": int(step), "grid": {}, "dows": [], "peaces": [], "grand": {}}
    sp, ep = Path(summary_csv), Path(events_csv)
    if not sp.is_file() or not ep.is_file():
        return out
    with open(sp, "r", encoding="utf-8", errors="replace") as fp:
        for row in csv.DictReader(fp):
            t = int(_fv(row, "turn", default=-1))
            pid = int(_fv(row, "player", "seat", default=-1))
            if t < 0 or pid < 0 or pid >= 8 or t % step != 0:
                continue
            out["grid"].setdefault(str(t), {})[str(pid)] = [
                int(_fv(row, "alive")), int(_fv(row, "military_might")), int(_fv(row, "cities")), int(_fv(row, "land")),
                int(_fv(row, "military_units")),
            ]
            gs = str(row.get("grand_strategy", "") or "").replace("AIGRANDSTRATEGY_", "")
            if gs and gs != "-":
                out["grand"].setdefault(str(pid), {})[str(t)] = gs
    with open(ep, "r", encoding="utf-8", errors="replace") as fp:
        for row in csv.DictReader(fp):
            etype = str(row.get("type", "")).strip().lower()
            if etype not in ("dow", "peace"):
                continue
            a_id = int(_fv(row, "a", default=-1))
            b_id = int(_fv(row, "b", default=-1))
            if not (0 <= a_id < 8 and 0 <= b_id < 8):
                continue
            t = int(_fv(row, "turn", default=-1))
            if etype == "dow":
                out["dows"].append([t, a_id, b_id, str(row.get("detail", ""))[:24]])
            else:
                out["peaces"].append([t, a_id, b_id])
    return out


def parse_events_csv(events_csv: Path, seat: int = 0) -> Dict[str, Any]:
    """Parse `events.csv` for official victory, DoWs, captures, capital loss, and `v25_3` X-Ray telemetry."""
    xray = parse_xray_events_csv(events_csv, seat=seat)
    out: Dict[str, Any] = {
        "official_ended": False,
        "winner": -1,
        "victory_id": -1,
        "victory_type": "CUTOFF",
        "victory_turn": None,
        "seat_dows": int(xray["seat_dows_initiated"]),
        "cities_lost": 0,
        "cities_captured": 0,
        "enemy_capitals_captured": 0,
        "cap_lost": False,
        "space": {
            "rocketry_turn": xray["rocketry_turn"],
            "advanced_ballistics_turn": xray["advanced_ballistics_turn"],
            "satellites_turn": xray["satellites_turn"],
            "particle_physics_turn": xray["particle_physics_turn"],
            "nanotechnology_turn": xray["nanotechnology_turn"],
            "ecology_turn": xray["ecology_turn"],
            "apollo_done_turn": xray["apollo_done_turn"],
            "ss_parts_added": xray["ss_parts_added_events"],
            "present": bool(
                xray["rocketry_turn"] is not None
                or xray["advanced_ballistics_turn"] is not None
                or xray["satellites_turn"] is not None
                or xray["particle_physics_turn"] is not None
                or xray["nanotechnology_turn"] is not None
                or xray["ecology_turn"] is not None
                or xray["apollo_done_turn"] is not None
                or xray["ss_parts_added_events"] is not None
            ),
        },
        "major_combat_kd_by_turn": dict(xray.get("major_combat_kd_by_turn") or {}),
        "xray": xray,
    }
    if not events_csv.is_file():
        return out
    with open(events_csv, "r", encoding="utf-8", errors="replace") as fp:
        for row in csv.DictReader(fp):
            etype = str(row.get("type", "")).strip().lower()
            det = str(row.get("detail", ""))
            a_id = int(_fv(row, "a", default=-1))
            b_id = int(_fv(row, "b", default=-1))
            t = int(_fv(row, "turn", default=0))
            if etype == "victory":
                out["official_ended"] = True
                out["winner"] = a_id
                out["victory_turn"] = t
                m = re.search(r"victory_id=(-?\d+)", det)
                if m:
                    vid = int(m.group(1))
                    out["victory_id"] = vid
                    out["victory_type"] = VICTORY_ID_TO_NAME.get(vid, f"VT_{vid}")
                elif det.strip():
                    out["victory_type"] = det.strip().upper()
            elif etype in ("capture", "city_capture", "city_captured"):
                if a_id == seat:
                    out["cities_captured"] += 1
                    if is_enemy_capital_capture(row, seat):
                        out["enemy_capitals_captured"] += 1
                if b_id == seat:
                    out["cities_lost"] += 1
                    if capital_event_direction(row, seat) == -1:
                        out["cap_lost"] = True
                        out["first_capital_loss_turn"] = min(t, out.get("first_capital_loss_turn", t))
    return out


def resolve_game_result(
    s_info: Mapping[str, Any], e_info: Mapping[str, Any], out_txt: str,
) -> Tuple[bool, int, str, int]:
    """Use the same official result and terminal turn for eval and teacher collection."""
    official_ended = bool(e_info["official_ended"])
    winner = int(e_info["winner"])
    victory_type = str(e_info["victory_type"])
    end_turn = int(s_info["end_turn"])

    m_go = _GAME_OVER_RE.search(out_txt)
    if m_go:
        official_ended = True
        end_turn = max(end_turn, int(m_go.group(1)))
        winner = int(m_go.group(2))
        vid = int(m_go.group(3))
        victory_type = VICTORY_ID_TO_NAME.get(vid, f"VT_{vid}")
    elif not official_ended and s_info["summary_winner"] >= 0:
        official_ended = True
        winner = int(s_info["summary_winner"])
        victory_type = "TIME" if end_turn >= 330 else "OFFICIAL"
    return official_ended, winner, victory_type, end_turn


def seat_lost_capital(s_info: Mapping[str, Any], e_info: Mapping[str, Any]) -> bool:
    """An eliminated seat lost its capital even without a tagged capture event."""
    return bool(e_info["cap_lost"] or (s_info["summary_valid"] and not s_info["snapshots"]["terminal"]["alive"]))


def parse_audit_json(audit_path: Path, stdout_text: str = "", seat: int = 0) -> Dict[str, Any]:
    """Extract strict ownership metrics (`cp_leak`, `unhandled`, `neural_ownership_pct`) and optional telemetry."""
    out: Dict[str, Any] = {
        "cp_leak": -1,
        "unhandled": -1,
        "neural_ownership_pct": 0.0,
        "trade_telemetry": None,
    }
    if audit_path.is_file():
        try:
            data = json.loads(audit_path.read_text(encoding="utf-8", errors="replace"))
            totals = data.get("totals") if isinstance(data.get("totals"), dict) else {}
            cp_leak = totals.get("orders_cp_leak", data.get("cp_leak", data.get("cp_leaks")))
            unhandled = totals.get("unhandled_events", data.get("unhandled"))
            own_pct = data.get("neural_ownership_pct", totals.get("neural_ownership_pct"))
            if cp_leak is not None:
                out["cp_leak"] = int(cp_leak)
            if unhandled is not None:
                out["unhandled"] = int(unhandled)
            if own_pct is not None:
                out["neural_ownership_pct"] = round(float(own_pct), 4)
            tr = data.get("trade_telemetry")
            # Keep absent legacy measurements distinct from zero offers.
            if isinstance(data.get("negotiations"), list) and data.get("seat") == seat:
                out["negotiations"] = data["negotiations"]
            if isinstance(tr, dict):
                out["trade_telemetry"] = {
                    "routes_int_food": int(tr.get("routes_int_food", 0)),
                    "routes_int_prod": int(tr.get("routes_int_prod", 0)),
                    "routes_external": int(tr.get("routes_external", 0)),
                    "relocates": int(tr.get("relocates", 0)),
                }
            return out
        except Exception:
            pass

    if stdout_text:
        for m in _OWNERSHIP_RE.finditer(stdout_text):
            if int(m.group(1)) == seat:
                out["neural_ownership_pct"] = float(m.group(2))
                out["cp_leak"] = int(m.group(3))
                out["unhandled"] = int(m.group(4))
                return out
        m2 = _OWNERSHIP_FALLBACK_RE.search(stdout_text)
        if m2:
            out["neural_ownership_pct"] = float(m2.group(1))
            out["cp_leak"] = int(m2.group(2))
            if m2.group(3) is not None:
                out["unhandled"] = int(m2.group(3))
    return out


_FCT1_FLAG_VARLEN_WORLD = 1
_FCT1_VALID_WORLD_BUCKETS = (64, 96, 128, 192)


def parse_fct1_space_funnel(fct1_path: Path, seat: int = 0) -> Dict[str, Any]:
    """Fast streaming binary parser for exact Rocketry/Apollo/SS-part Space funnel from legacy & varlen `.fct1(.gz)`."""
    res: Dict[str, Any] = {
        "rocketry_turn": None,
        "apollo_offered": 0,
        "apollo_picked": 0,
        "apollo_done_turn": None,
        "ss_parts_offered": 0,
        "ss_parts_picked": 0,
        "ss_parts_added": 0,
        "ss_add_offered": 0,
    }
    if not fct1_path.is_file() or fct1_path.stat().st_size < 24:
        return res

    if str(fct1_path).endswith(".gz"):
        import gzip

        raw = gzip.open(fct1_path, "rb").read()
    else:
        raw = fct1_path.read_bytes()
    if len(raw) < 24:
        return res
    _magic, _ver, dw, dc, fdtype, flags = _FCT1_HDR.unpack_from(raw, 0)
    is_varlen = (int(flags) & _FCT1_FLAG_VARLEN_WORLD) != 0
    ptr_sz = 2 if is_varlen else 1
    ffmt = "e" if fdtype == 1 else "f"
    fsz = 2 if fdtype == 1 else 4
    pos = 24
    n_bytes = len(raw)

    while pos + 4 <= n_bytes:
        (ft,) = _FCT1_FTYPE.unpack_from(raw, pos)
        pos += 4
        if ft == 1:
            if pos + 20 > n_bytes:
                break
            _weid, _turn, _s, _mw, _mh, _wx, _n_act, has_mp, l_world_byte = _FCT1_WMETA.unpack_from(raw, pos)
            l_w = int(l_world_byte) if (is_varlen and int(l_world_byte) in _FCT1_VALID_WORLD_BUCKETS) else 64
            rel_packed_bytes = (l_w * l_w + 3) // 4
            world_fixed_tail = l_w + l_w + (l_w * 4) + rel_packed_bytes
            if pos + 20 + world_fixed_tail > n_bytes:
                break
            mask_start = pos + 20 + l_w
            mask_bytes = raw[mask_start : mask_start + l_w]
            n_act = l_w - mask_bytes.count(0)
            pos += 20 + world_fixed_tail + (n_act * dw * fsz)
            if has_mp:
                pos += (64 + 10) * fsz
        elif ft == 2:
            if pos + 32 > n_bytes:
                break
            turn, s_id, sub_id, _ist, _orig, k_cands, _weid, _q0, _r0, ch, _pad, _lp, _val = _FCT1_DMETA.unpack_from(
                raw, pos
            )
            pos += 32 + 16 * fsz
            if pos + k_cands * (1 + ptr_sz + 4 + dc * fsz) > n_bytes:
                break
            c_verb = raw[pos : pos + k_cands]
            pos += k_cands * (1 + ptr_sz + 4)
            c_feat = struct.unpack_from(f"<{k_cands * dc}{ffmt}", raw, pos)
            pos += k_cands * dc * fsz

            if s_id != seat:
                continue
            if sub_id == 1:
                has_apollo = False
                has_ss = False
                for k in range(k_cands):
                    v = c_verb[k]
                    f12 = c_feat[k * dc + 12]
                    if v == 6 and f12 > 0.75:
                        has_apollo = True
                    elif v == 4 and f12 > 0.75:
                        has_ss = True
                if has_apollo:
                    res["apollo_offered"] += 1
                    if res["rocketry_turn"] is None:
                        res["rocketry_turn"] = int(turn)
                    if 0 <= ch < k_cands and c_verb[ch] == 6 and c_feat[ch * dc + 12] > 0.75:
                        res["apollo_picked"] += 1
                if has_ss:
                    res["ss_parts_offered"] += 1
                    if res["apollo_done_turn"] is None:
                        res["apollo_done_turn"] = int(turn)
                    if 0 <= ch < k_cands and c_verb[ch] == 4 and c_feat[ch * dc + 12] > 0.75:
                        res["ss_parts_picked"] += 1
            elif sub_id == 14:
                has_add = False
                for k in range(k_cands):
                    base_k = k * dc
                    if (
                        c_verb[k] == 59
                        and float(c_feat[base_k + 12]) > 0.75
                        and 3.9 <= float(c_feat[base_k + 0]) <= 4.15
                        and 2.9 <= float(c_feat[base_k + 2]) <= 3.15
                    ):
                        has_add = True
                        break
                if has_add:
                    res["ss_add_offered"] += 1
                if 0 <= ch < k_cands:
                    base = ch * dc
                    f0 = float(c_feat[base + 0])
                    f2 = float(c_feat[base + 2])
                    f12 = float(c_feat[base + 12])
                    # Only true GP_SPACESHIP (verb 59: feat[0]=4.0, feat[2]=3.0, feat[12]=1.0);
                    # excludes GP_HURRY on World Wonders (feat[0]=9.8, feat[2]=4.0) and
                    # GP_SPACESHIP_TO_CAPITAL move steps (verb 57: feat[0]=3.8, feat[2]=2.8).
                    if c_verb[ch] == 59 and f12 > 0.75 and 3.9 <= f0 <= 4.15 and 2.9 <= f2 <= 3.15:
                        res["ss_parts_added"] = min(6, res["ss_parts_added"] + 1)
        elif ft == 3:
            pos += 16
        else:
            break
    return res


def _merge_space_mapping(
    dst: Dict[str, Any],
    src: Mapping[str, Any],
    *,
    prefer_confirmed: bool = False,
) -> bool:
    """Merge space telemetry fields into `dst` from a dict/JSON mapping.

    When `prefer_confirmed=True` (authoritative `events.csv` X-Ray milestones), non-None
    confirmed completion/delivery/tech-acquisition values override inferred `.fct1` values
    (e.g. Apollo completed with 0 Aluminum, exact tech turns, confirmed `ss_parts_added`).
    Returns True if `src` explicitly carried any recognized space telemetry key
    (including `-1` turn sentinels or `0` counts).
    """
    key_map: Tuple[Tuple[str, Tuple[str, ...], bool, bool], ...] = (
        ("rocketry_turn", ("rocketry_turn",), False, True),
        ("advanced_ballistics_turn", ("advanced_ballistics_turn",), False, True),
        ("satellites_turn", ("satellites_turn",), False, True),
        ("particle_physics_turn", ("particle_physics_turn",), False, True),
        ("nanotechnology_turn", ("nanotechnology_turn",), False, True),
        ("ecology_turn", ("ecology_turn",), False, True),
        ("apollo_offered", ("apollo_offered",), False, False),
        ("apollo_picked", ("apollo_picked",), False, False),
        ("apollo_done_turn", ("apollo_done_turn", "apollo_turn"), False, True),
        ("ss_parts_offered", ("ss_parts_offered",), False, False),
        ("ss_parts_picked", ("ss_parts_picked",), False, False),
        ("ss_parts_added", ("ss_parts_added", "ss_parts"), True, True),
    )
    saw_any = False
    for canon_key, aliases, clamp6, is_confirmed_milestone in key_map:
        for alias in aliases:
            if alias not in src:
                continue
            saw_any = True
            val = _opt_nonneg_int(src.get(alias))
            if val is not None:
                norm_val = min(6, val) if clamp6 else val
                if dst.get(canon_key) is None or (prefer_confirmed and is_confirmed_milestone):
                    dst[canon_key] = norm_val
            break
    return saw_any


def parse_space_telemetry(
    *,
    fct1_path: Optional[Path] = None,
    record_fct1: bool = True,
    summary_info: Optional[Mapping[str, Any]] = None,
    events_info: Optional[Mapping[str, Any]] = None,
    summary_csv: Optional[Path] = None,
    events_csv: Optional[Path] = None,
    audit_path: Optional[Path] = None,
    stdout_text: str = "",
    seat: int = 0,
    ss_launched: bool = False,
) -> Dict[str, Any]:
    """Resolve Space funnel telemetry across `.fct1`, `audit.json`, C++ stdout/JSONL, CSVs, and victory status.

    Prefers confirmed X-Ray `events.csv` milestones (`apollo_done_turn`, `ss_parts_added`,
    and exact tech acquisition turns) over inferred `.fct1` picks/offers while preserving
    `.fct1` offer/pick counts and distinguishing unobserved (`None`) from observed zero (`0`).
    """
    out: Dict[str, Any] = {
        "rocketry_turn": None,
        "advanced_ballistics_turn": None,
        "satellites_turn": None,
        "particle_physics_turn": None,
        "nanotechnology_turn": None,
        "ecology_turn": None,
        "apollo_offered": None,
        "apollo_picked": None,
        "apollo_done_turn": None,
        "ss_parts_offered": None,
        "ss_parts_picked": None,
        "ss_parts_added": None,
        "space_tech_turns": {},
        "fct1_recorded": False,
        "space_telemetry_available": False,
        "space_telemetry_source": "none",
    }
    sources: List[str] = []

    # 1. Exact binary `.fct1` trace (when recording enabled and file was written)
    if record_fct1 and fct1_path is not None and fct1_path.is_file() and fct1_path.stat().st_size >= 24:
        f_info = parse_fct1_space_funnel(fct1_path, seat=seat)
        out["fct1_recorded"] = True
        out["rocketry_turn"] = f_info["rocketry_turn"]
        out["apollo_offered"] = int(f_info["apollo_offered"])
        out["apollo_picked"] = int(f_info["apollo_picked"])
        out["apollo_done_turn"] = f_info["apollo_done_turn"]
        out["ss_parts_offered"] = int(f_info["ss_parts_offered"])
        out["ss_parts_picked"] = int(f_info["ss_parts_picked"])
        out["ss_parts_added"] = int(f_info["ss_parts_added"])
        sources.append("fct1")

    # 2. Optional `audit.json` space section (or top-level space keys)
    if audit_path is not None and audit_path.is_file():
        try:
            adata = json.loads(audit_path.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            adata = None
        if isinstance(adata, Mapping):
            aseat = adata.get("seat")
            if aseat is None or int(aseat) == seat:
                audit_saw = False
                for sub_key in ("space_funnel", "space_chain", "space"):
                    sub_obj = adata.get(sub_key)
                    if isinstance(sub_obj, Mapping):
                        audit_saw = _merge_space_mapping(out, sub_obj) or audit_saw
                audit_saw = _merge_space_mapping(out, adata) or audit_saw
                if audit_saw:
                    sources.append("audit_json")

    # 3. Optional C++ stdout/stderr summary lines (`[FC-SPACE-SUMMARY] ...`) or JSON lines
    if stdout_text:
        stdout_saw = False
        for raw_line in stdout_text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("{") and line.endswith("}") and (
                "rocketry_turn" in line or "apollo_done_turn" in line or "ss_parts" in line or "apollo_offered" in line
            ):
                try:
                    jobj = json.loads(line)
                except Exception:
                    jobj = None
                if isinstance(jobj, Mapping):
                    jseat = jobj.get("seat")
                    if jseat is None or int(jseat) == seat:
                        stdout_saw = _merge_space_mapping(out, jobj) or stdout_saw
                continue
            if not _SPACE_SUMMARY_MARKER_RE.search(line):
                continue
            m_seat = _SPACE_SEAT_RE.search(line)
            if m_seat is not None and int(m_seat.group(1)) != seat:
                continue
            kvs: Dict[str, int] = {}
            for km in _SPACE_KV_RE.finditer(line):
                kvs[km.group(1)] = int(km.group(2))
            if kvs:
                stdout_saw = _merge_space_mapping(out, kvs) or stdout_saw
        if stdout_saw:
            sources.append("stdout")

    # 4. Authoritative `events.csv` X-Ray space milestones (preferred over inferred `.fct1` picks/offers)
    e_src = events_info if events_info is not None else (
        parse_events_csv(events_csv, seat=seat) if events_csv is not None else None
    )
    if isinstance(e_src, Mapping) and isinstance(e_src.get("space"), Mapping) and bool(e_src["space"].get("present")):
        _merge_space_mapping(out, e_src["space"], prefer_confirmed=True)
        sources.append("events_csv")

    # 5. Optional `summary.csv` space columns
    s_src = summary_info if summary_info is not None else (
        parse_summary_csv(summary_csv, seat=seat) if summary_csv is not None else None
    )
    if isinstance(s_src, Mapping) and isinstance(s_src.get("space"), Mapping) and bool(s_src["space"].get("present")):
        _merge_space_mapping(out, s_src["space"])
        sources.append("summary_csv")

    # 6. Confirmed Space victory always guarantees 6/6 spaceship parts added
    if ss_launched:
        if out["ss_parts_added"] is None and not sources:
            sources.append("victory")
        out["ss_parts_added"] = 6

    out["space_tech_turns"] = {
        tech_tag: int(out[field_key])
        for tech_tag, field_key in SPACE_TECH_KEY_MAP
        if out.get(field_key) is not None
    }
    out["space_telemetry_available"] = bool(
        out["fct1_recorded"]
        or any(src in ("audit_json", "stdout", "summary_csv", "events_csv") for src in sources)
    )
    out["space_telemetry_source"] = "+".join(sources) if sources else "none"
    return out


# ============================================================================
# Deterministic Loss-Cause Classification & Failure-Mode Clustering
# ============================================================================
def _extract_t50_happiness(row: Mapping[str, Any], snaps: Mapping[str, Any]) -> Optional[float]:
    t50 = snaps.get("t50") if isinstance(snaps.get("t50"), Mapping) else {}
    for container, keys in ((t50, ("happiness", "hap")), (row, ("t50_hap", "t50_happiness"))):
        for k in keys:
            val = container.get(k)
            if val is not None:
                try:
                    return float(val)
                except (TypeError, ValueError):
                    continue
    return None


def classify_loss_cause(row: Mapping[str, Any]) -> str:
    """Classify one evaluated game into one of 10 deterministic canonical outcomes.

    Binary/process crashes (`rc != 0`) or missing ownership audits (`missing_audit` / `cp_leak < 0`)
    are strictly labeled `"infra_error"` — never mislabeled as `"early_cap_fall"`.
    Checks `space_stall` and `rival_victory` BEFORE `economy_bankruptcy` so bankruptcy
    never masks late-game space conversion failures or rival victories, and distinguishes
    `early_unhappiness_trap` when `t50_hap < 0` precedes early collapse.
    """
    rc_raw = row.get("rc", 0)
    try:
        rc = int(rc_raw) if rc_raw is not None else 0
    except (TypeError, ValueError):
        rc = -1
    if rc != 0:
        return "infra_error"

    cp_leak_raw = row.get("cp_leak")
    cp_leak_missing = False
    if cp_leak_raw is not None:
        try:
            cp_leak_missing = int(cp_leak_raw) < 0
        except (TypeError, ValueError):
            cp_leak_missing = True
    if bool(row.get("missing_audit", False)) or cp_leak_missing:
        return "infra_error"
    if row.get("summary_valid") is False and not bool(row.get("official_win", False)):
        return "infra_error"

    if bool(row.get("official_win", False)):
        return "win"

    snaps = row.get("snapshots") if isinstance(row.get("snapshots"), Mapping) else {}
    t150 = snaps.get("t150") if isinstance(snaps.get("t150"), Mapping) else {}
    t200 = snaps.get("t200") if isinstance(snaps.get("t200"), Mapping) else {}
    term = snaps.get("terminal") if isinstance(snaps.get("terminal"), Mapping) else {}

    end_turn = int(row.get("end_turn", 0) or 0)
    term_alive = bool(term.get("alive", row.get("alive_end", True)))
    term_cities = int(term.get("cities", row.get("final_cities", 1 if term_alive else 0)) or 0)
    t150_alive = bool(t150.get("alive", True)) if t150 else (end_turn > 150 or term_alive)
    cap_lost = bool(row.get("cap_lost", False))
    t50_hap = _extract_t50_happiness(row, snaps)

    # 1. Early capital fall / elimination <= T150 (tag early_unhappiness_trap if T50 happiness < 0)
    if (not term_alive or term_cities <= 0 or cap_lost) and (end_turn <= 150 or not t150_alive):
        if t50_hap is not None and t50_hap < 0.0:
            return "early_unhappiness_trap"
        return "early_cap_fall"

    # 2. Mid/late military collapse (eliminated or lost capital after T150)
    if (not term_alive) or term_cities <= 0 or cap_lost:
        return "military_collapse"

    # 3. Space-closing stall (checked BEFORE economy_bankruptcy so bankruptcy never masks space_stall)
    ss_launched = bool(row.get("ss_launched", False))
    rocketry_turn = row.get("rocketry_turn")
    apollo_done_turn = row.get("apollo_done_turn")
    ss_offered = int(row.get("ss_parts_offered", 0) or 0)
    term_techs = int(term.get("techs", row.get("final_techs", 0)) or 0)
    if (not ss_launched) and (
        rocketry_turn is not None
        or apollo_done_turn is not None
        or ss_offered > 0
        or term_techs >= 65
    ):
        return "space_stall"

    # 4. Rival official non-Time victory (checked BEFORE economy_bankruptcy)
    vtype = str(row.get("victory_type", "CUTOFF")).upper()
    rival_win = bool(row.get("rival_win", False))
    if rival_win and vtype not in ("TIME", "CUTOFF", "HARNESS_CUTOFF"):
        return "rival_victory"

    # 5. Severe economic bankruptcy spiral
    bankrupt_turns = int(row.get("bankrupt_turns", 0) or 0)
    min_gpt = float(row.get("min_gpt", 0.0) or 0.0)
    if bankrupt_turns >= 25 or (min_gpt <= -20.0 and bankrupt_turns >= 15):
        return "economy_bankruptcy"

    # 6. Tech lag (alive past T150, never reached Space window, trailing in science/techs)
    t200_sci = int(t200.get("sci", row.get("t200_sci", 0)) or 0)
    vts_rank = int(row.get("zero_wonder_vts_rank", row.get("seat0_rank", 6)) or 6)
    if (t200_sci > 0 and t200_sci < 120) or (term_techs > 0 and term_techs < 50) or (
        t200_sci == 0 and term_techs == 0 and vts_rank >= 4
    ):
        return "tech_lag"

    # 7. Time loss / cutoff fallback
    return "time_loss"


def classify_loss_cause_with_confidence(row: Mapping[str, Any]) -> Dict[str, str]:
    """Classify one game's `loss_cause` and explicitly tag it as a `"hypothesis"`.

    Heuristic failure-mode labels are NEVER treated as proven causal root causes
    until verified via paired counterfactual intervention (`verify_loss_cause_counterfactual`).
    """
    return {
        "loss_cause": classify_loss_cause(row),
        "loss_cause_confidence": LOSS_CAUSE_CONFIDENCE_HYPOTHESIS,
    }


def annotate_loss_cause(row: Dict[str, Any]) -> Dict[str, Any]:
    """Populate `loss_cause` and default `loss_cause_confidence = "hypothesis"` on a game row."""
    row["loss_cause"] = classify_loss_cause(row)
    row["loss_cause_confidence"] = str(row.get("loss_cause_confidence") or LOSS_CAUSE_CONFIDENCE_HYPOTHESIS)
    return row


def _canonical_pair_key(row: Mapping[str, Any]) -> Tuple[str, int, int]:
    return (
        str(row.get("difficulty", "")).strip().lower(),
        int(row.get("seed", 0)),
        int(row.get("seat", 0)),
    )


def verify_loss_cause_counterfactual(
    baseline_games: Sequence[Mapping[str, Any]],
    counterfactual_games: Sequence[Mapping[str, Any]],
    target_cause: str,
    *,
    metric: str = "official_win",
    min_flip_rate: float = 0.25,
    alpha: float = 0.05,
    n_boot: int = 3000,
    rng_seed: int = 42,
) -> Dict[str, Any]:
    """Verify a `loss_cause` hypothesis via paired counterfactual replay comparison.

    Compares identical `(difficulty, seed, seat)` games before vs after a targeted
    intervention (e.g., fixing bankruptcy or Space-part selection):
      - Isolates paired games where the baseline outcome had `loss_cause == target_cause`.
      - Computes exact paired win-rate delta & 95% bootstrap CI (`stats_ci.paired_delta_bootstrap_ci`),
        outcome flip rate (`loss -> win`), cause resolution rate, and exact two-sided
        McNemar p-value (`stats_ci.exact_mcnemar_pvalue`).
      - Upgrades diagnosis status from `"hypothesis"` to `"counterfactual_verified"` ONLY
        when the intervention flips targeted losses to wins with `n01 > n10`,
        `outcome_flip_rate >= min_flip_rate`, `mcnemar_p < alpha`, and `paired_ci_lo > 0`.
      - Otherwise marks the hypothesis `"refuted"` (fixing the suspected weakness did NOT
        statistically flip losses).
    """
    cause_norm = str(target_cause).strip().lower()
    if not cause_norm:
        raise ValueError("target_cause must be a non-empty loss_cause string")

    base_by_key: Dict[Tuple[str, int, int], Mapping[str, Any]] = {}
    intv_by_key: Dict[Tuple[str, int, int], Mapping[str, Any]] = {}
    integrity_errors: List[str] = []

    def _index_arm(rows: Sequence[Mapping[str, Any]], label: str, out: Dict[Tuple[str, int, int], Mapping[str, Any]]) -> None:
        for r in rows:
            if r.get("rc", 0) != 0:
                continue
            if int(r.get("cp_leak", 0) or 0) != 0:
                integrity_errors.append(f"{label}:cp_leak")
            if r.get("missing_audit") is True:
                integrity_errors.append(f"{label}:missing_audit")
            if r.get("summary_valid") is False:
                integrity_errors.append(f"{label}:summary_valid_false")
            if int(r.get("unhandled", 0) or 0) != 0:
                integrity_errors.append(f"{label}:unhandled")
            if r.get("neural_ownership_pct") is not None and r.get("neural_ownership_pct") != 100:
                integrity_errors.append(f"{label}:neural_ownership_pct")
            k = _canonical_pair_key(r)
            if k in out:
                integrity_errors.append(f"{label}:duplicate_key")
            out[k] = r

    _index_arm(baseline_games, "baseline", base_by_key)
    _index_arm(counterfactual_games, "counterfactual", intv_by_key)

    # Opening/map context fields that must match across paired counterfactual games
    # (intentionally excludes engine_hash so legitimate engine/policy code counterfactuals remain valid).
    _CF_OPENING_FIELDS = ("map", "db_hash", "lua_hash", "major_civs", "major_leaders", "seat_civ", "seat_leader")
    shared_keys = sorted(set(base_by_key.keys()) & set(intv_by_key.keys()))
    for k in shared_keys:
        br = base_by_key[k]
        ir = intv_by_key[k]
        for field in _CF_OPENING_FIELDS:
            if field in br or field in ir:
                if br.get(field) != ir.get(field):
                    integrity_errors.append(f"opening_context_mismatch:{field}")
                    break
    seed_base_all: Dict[str, List[float]] = collections.defaultdict(list)
    seed_intv_all: Dict[str, List[float]] = collections.defaultdict(list)
    seed_base_target: Dict[str, List[float]] = collections.defaultdict(list)
    seed_intv_target: Dict[str, List[float]] = collections.defaultdict(list)

    n_target_pairs = 0
    n01 = 0
    n10 = 0
    overall_n01 = 0
    overall_n10 = 0
    n_cause_resolved = 0
    post_causes: Dict[str, int] = collections.Counter()
    per_seed_diffs: List[Dict[str, Any]] = []

    for k in shared_keys:
        br = base_by_key[k]
        ir = intv_by_key[k]
        diff_k, seed_k, seat_k = k
        # Cluster bootstrap resampling by map seed (s<seed>), preserving 1-to-1 aligned pairs inside each cluster
        sk = f"s{seed_k}"
        b_win = 1.0 if bool(br.get(metric, False)) else 0.0
        i_win = 1.0 if bool(ir.get(metric, False)) else 0.0
        seed_base_all[sk].append(b_win)
        seed_intv_all[sk].append(i_win)
        if b_win == 0.0 and i_win == 1.0:
            overall_n01 += 1
        elif b_win == 1.0 and i_win == 0.0:
            overall_n10 += 1

        b_cause = str(br.get("loss_cause") or classify_loss_cause(br)).strip().lower()
        i_cause = str(ir.get("loss_cause") or classify_loss_cause(ir)).strip().lower()
        if b_cause != cause_norm:
            continue

        n_target_pairs += 1
        seed_base_target[sk].append(b_win)
        seed_intv_target[sk].append(i_win)
        post_causes[i_cause] += 1
        if i_cause != cause_norm:
            n_cause_resolved += 1
        if b_win == 0.0 and i_win == 1.0:
            n01 += 1
        elif b_win == 1.0 and i_win == 0.0:
            n10 += 1

        per_seed_diffs.append(
            {
                "difficulty": diff_k,
                "seed": seed_k,
                "seat": seat_k,
                "baseline_cause": b_cause,
                "intervention_cause": i_cause,
                "baseline_win": bool(b_win),
                "intervention_win": bool(i_win),
                "flipped_to_win": bool(b_win == 0.0 and i_win == 1.0),
            }
        )

    overall_paired_ci = paired_delta_bootstrap_ci(
        seed_base_all, seed_intv_all, n_boot=n_boot, alpha=alpha, rng_seed=rng_seed
    )
    target_paired_ci = paired_delta_bootstrap_ci(
        seed_base_target, seed_intv_target, n_boot=n_boot, alpha=alpha, rng_seed=rng_seed
    )
    mcnemar_p = exact_mcnemar_pvalue(n01, n10)
    overall_mcnemar_p = exact_mcnemar_pvalue(overall_n01, overall_n10)
    flip_rate = (float(n01) / float(n_target_pairs)) if n_target_pairs > 0 else 0.0
    cause_resolved_rate = (float(n_cause_resolved) / float(n_target_pairs)) if n_target_pairs > 0 else 0.0

    delta = float(target_paired_ci.get("delta", float("nan")))
    ci_lo = float(target_paired_ci.get("ci_lo", float("nan")))
    overall_delta = float(overall_paired_ci.get("delta", float("nan")))
    overall_ci_lo = float(overall_paired_ci.get("ci_lo", float("nan")))

    # Bug #208: conditioning solely on baseline losses forces n10 == 0 inside the filtered subset,
    # allowing two equal-strength policies with complementary outcomes to mutually "verify" each
    # other. Require BOTH target-cause flip evidence AND unconditioned overall paired improvement.
    if integrity_errors:
        status = LOSS_CAUSE_CONFIDENCE_REFUTED
        uniq_errs = sorted(set(integrity_errors))
        reason = f"INTEGRITY_FAIL({','.join(uniq_errs[:6])})"
    elif n_target_pairs == 0:
        status = LOSS_CAUSE_CONFIDENCE_HYPOTHESIS
        reason = f"NO_PAIRED_GAMES_WITH_CAUSE({cause_norm})"
    elif (
        n01 > n10
        and mcnemar_p < float(alpha)
        and flip_rate >= float(min_flip_rate)
        and math.isfinite(delta)
        and delta > 0.0
        and math.isfinite(ci_lo)
        and ci_lo > 0.0
        and overall_n01 > overall_n10
        and overall_mcnemar_p < float(alpha)
        and math.isfinite(overall_delta)
        and overall_delta > 0.0
        and math.isfinite(overall_ci_lo)
        and overall_ci_lo > 0.0
    ):
        status = LOSS_CAUSE_CONFIDENCE_VERIFIED
        reason = (
            f"VERIFIED(flipped={n01}/{n_target_pairs}={flip_rate*100:.1f}%, "
            f"overall={overall_n01:+d}/-{overall_n10}, overall_mcnemar_p={overall_mcnemar_p:.4g}, "
            f"overall_ci_lo={overall_ci_lo:+.4f})"
        )
    else:
        status = LOSS_CAUSE_CONFIDENCE_REFUTED
        reason = (
            f"REFUTED(flipped={n01}/{n_target_pairs}={flip_rate*100:.1f}%, "
            f"cause_resolved={n_cause_resolved}/{n_target_pairs}, "
            f"overall={overall_n01:+d}/-{overall_n10}, overall_mcnemar_p={overall_mcnemar_p:.4g}, "
            f"overall_ci_lo={overall_ci_lo})"
        )

    return {
        "target_cause": cause_norm,
        "metric": metric,
        "status": status,
        "loss_cause_confidence": status,
        "reason": reason,
        "n_shared_pairs": len(shared_keys),
        "n_target_pairs": n_target_pairs,
        "n_flipped_to_win": n01,
        "n_regressed_to_loss": n10,
        "overall_n_flipped_to_win": overall_n01,
        "overall_n_regressed_to_loss": overall_n10,
        "outcome_flip_rate": round(flip_rate, 4),
        "outcome_flip_rate_pct": round(100.0 * flip_rate, 2),
        "cause_resolved_count": n_cause_resolved,
        "cause_resolved_rate": round(cause_resolved_rate, 4),
        "mcnemar_p": round(float(mcnemar_p), 6),
        "overall_mcnemar_p": round(float(overall_mcnemar_p), 6),
        "alpha": float(alpha),
        "min_flip_rate": float(min_flip_rate),
        "paired_win_rate_ci": target_paired_ci,
        "overall_paired_win_rate_ci": overall_paired_ci,
        "post_intervention_causes": dict(sorted(post_causes.items())),
        "per_seed_diffs": per_seed_diffs,
    }


def classify_deity_milestone(
    deity_wins: int,
    deity_n: int,
    *,
    cp_leak: int = 0,
    missing_audit: int = 0,
) -> str:
    """Classify independent sealed Deity strength into one of 7 explicit milestones.

    All milestones require `cp_leak == 0` and `missing_audit == 0`:
      - `NONE`: `< 2` independent sealed Deity wins
      - `INITIAL_BREAKTHROUGH`: `>= 2` independent sealed Deity wins (`< 10%` or `N < 18`)
      - `EARLY_COMPETENCE`: `>= 10%` sealed Deity win rate (`N >= 18`)
      - `COMPETITIVE`: `>= 25%` sealed Deity win rate (`N >= 18`)
      - `STRONG`: `>= 50%` sealed Deity win rate (`N >= 18`)
      - `EXCEPTIONAL`: `>= 75%` sealed Deity win rate (`N >= 18`)
      - `DEITY_CERTIFIED`: independent sealed Deity 95% Wilson CI lower bound `> 50%`
        AND `cp_leak == 0` AND `N >= 36`
    """
    wins = int(deity_wins)
    n = int(deity_n)
    if int(cp_leak) != 0 or int(missing_audit) != 0 or n <= 0 or wins < 2:
        return "NONE"
    wr = float(wins) / float(n)
    w_lo, _w_hi = wilson_ci_95(wins, n)
    if n >= DEITY_CERT_MIN_GAMES and w_lo > 0.50:
        return "DEITY_CERTIFIED"
    if n >= 18:
        if wr >= 0.75:
            return "EXCEPTIONAL"
        if wr >= 0.50:
            return "STRONG"
        if wr >= 0.25:
            return "COMPETITIVE"
        if wr >= 0.10:
            return "EARLY_COMPETENCE"
    return "INITIAL_BREAKTHROUGH"


def cluster_failure_modes(
    rows: Sequence[Mapping[str, Any]],
    *,
    top_k_seeds: int = 5,
) -> Dict[str, Dict[str, Any]]:
    """Build per-difficulty `loss_cause` histograms (% + counts + top failing seeds)."""
    by_diff: Dict[str, List[Mapping[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        if r.get("rc", 0) != 0:
            continue
        by_diff[str(r.get("difficulty", "unknown"))].append(r)

    out: Dict[str, Dict[str, Any]] = {}
    for diff, group in sorted(by_diff.items()):
        n = len(group)
        counts: Dict[str, int] = {lc: 0 for lc in LOSS_CAUSES}
        failing_by_cause: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for r in group:
            lc = str(r.get("loss_cause") or classify_loss_cause(r))
            counts[lc] = counts.get(lc, 0) + 1
            if lc != "win":
                snaps = r.get("snapshots") if isinstance(r.get("snapshots"), Mapping) else {}
                t200 = snaps.get("t200") if isinstance(snaps.get("t200"), Mapping) else {}
                failing_by_cause[lc].append(
                    {
                        "seed": r.get("seed"),
                        "seat": r.get("seat", 0),
                        "map": r.get("map", ""),
                        "end_turn": r.get("end_turn", 0),
                        "victory_type": r.get("victory_type", ""),
                        "bankrupt_turns": r.get("bankrupt_turns", 0),
                        "t200_sci": t200.get("sci", r.get("t200_sci", 0)),
                        "ss_parts_added": r.get("ss_parts_added", 0),
                        "loss_cause_confidence": str(
                            r.get("loss_cause_confidence") or LOSS_CAUSE_CONFIDENCE_HYPOTHESIS
                        ),
                    }
                )

        pct = {lc: round(100.0 * cnt / max(1, n), 1) for lc, cnt in counts.items()}
        top_seeds: Dict[str, List[Dict[str, Any]]] = {}
        for lc, items in failing_by_cause.items():
            items.sort(key=lambda x: (-int(x.get("bankrupt_turns", 0)), int(x.get("end_turn", 999)), int(x.get("seed", 0))))
            top_seeds[lc] = items[:top_k_seeds]

        out[diff] = {
            "n_games": n,
            "diagnosis_confidence": LOSS_CAUSE_CONFIDENCE_HYPOTHESIS,
            "counts": counts,
            "pct": pct,
            "top_failing_seeds": top_seeds,
        }
    return out


# ============================================================================
# Automatic Council Promotion Gate
# ============================================================================
SEALED_DEITY_SEEDS = frozenset(range(900001, 900037))


def compute_progress_index(row: Mapping[str, Any]) -> float:
    """Continuous [0, 1] per-game strength index for stepping-stone dev promotion when non_time_win < 10%."""
    if bool(row.get("non_time_win", False)):
        return 1.0
    if bool(row.get("official_win", False)):
        return 0.75
    vts_rank = int(row.get("zero_wonder_vts_rank", row.get("vts_rank", 6)) or 6)
    rank_score = max(0.0, min(1.0, (6.0 - float(vts_rank)) / 5.0))
    cap_alive = 0.0 if (bool(row.get("cap_lost", False)) or bool(row.get("capital_lost", False))) else 1.0
    ss_frac = max(0.0, min(1.0, float(row.get("ss_parts_added", 0.0) or 0.0) / 6.0))
    return round(0.45 * rank_score + 0.15 * cap_alive + 0.10 * ss_frac, 4)


def _pair_outcomes_by_seed(rows: Sequence[Mapping[str, Any]], metric_key: str) -> Dict[str, List[float]]:
    """Group outcomes by map `seed` (36 clusters on 36 seeds x 4 diffs, NOT 144 diff:seed:seat clusters).

    Rows are sorted deterministically by `(seed, difficulty, seat)` so paired arrays for
    challenger and champion align 1-to-1 inside every map-seed cluster for exact McNemar counts.
    """
    valid = [r for r in rows if r.get("rc", 0) == 0]
    valid.sort(
        key=lambda r: (
            str(r.get("seed", "")),
            str(r.get("difficulty", "")).strip().lower(),
            int(r.get("seat", 0) or 0),
        )
    )
    grouped: Dict[str, List[float]] = collections.defaultdict(list)
    for r in valid:
        k = f"s{r.get('seed')}"
        if metric_key == "progress_index":
            val = compute_progress_index(r)
        else:
            val = 1.0 if bool(r.get(metric_key, False)) else 0.0
        grouped[k].append(val)
    return dict(grouped)


def _exact_mcnemar_one_sided_worse(n01: int, n10: int) -> float:
    """Exact one-sided McNemar p-value testing whether challenger is strictly WORSE (`n10 > n01`)."""
    n_disc = int(n01) + int(n10)
    if n_disc <= 0 or int(n10) <= int(n01):
        return 1.0
    denom = float(2 ** n_disc)
    tail = sum(math.comb(n_disc, k) for k in range(int(n10), n_disc + 1))
    return min(1.0, float(tail) / denom)


def _row_cap_survived(row: Mapping[str, Any]) -> bool:
    if bool(row.get("cap_lost", False)) or bool(row.get("capital_lost", False)):
        return False
    snaps = row.get("snapshots") if isinstance(row.get("snapshots"), Mapping) else {}
    term = snaps.get("terminal") if isinstance(snaps.get("terminal"), Mapping) else {}
    if not bool(term.get("alive", row.get("alive_end", True))):
        return False
    cities = term.get("cities", row.get("final_cities"))
    if cities is not None:
        try:
            if int(cities) <= 0:
                return False
        except (TypeError, ValueError):
            pass
    return True


def _row_t200_survived(row: Mapping[str, Any]) -> bool:
    snaps = row.get("snapshots") if isinstance(row.get("snapshots"), Mapping) else {}
    t200 = snaps.get("t200") if isinstance(snaps.get("t200"), Mapping) else {}
    end_turn = int(row.get("end_turn", 0) or 0)
    if t200 and "alive" in t200:
        snap_turn = int(t200.get("turn", end_turn) or 0)
        if snap_turn >= 200 or end_turn >= 200:
            return bool(t200.get("alive"))
        return bool(row.get("official_win", False)) and end_turn > 0
    if end_turn >= 200:
        return True
    return bool(row.get("official_win", False)) and end_turn > 0


def _row_is_space_win(row: Mapping[str, Any]) -> bool:
    if bool(row.get("ss_launched", False)):
        return True
    vtype = str(row.get("victory_type", "")).strip().upper()
    return bool(row.get("official_win", False)) and vtype in ("SPACE", "SCIENCE")


def _compute_king_pangaea_slice(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    kp = [
        r for r in rows
        if r.get("rc", 0) == 0
        and str(r.get("difficulty", "")).strip().lower() == "king"
        and "pangaea" in str(r.get("map", "")).strip().lower()
    ]
    n = len(kp)
    if n == 0:
        return {
            "n": 0,
            "cap_survival_pct": None,
            "wins": 0,
            "non_time_wins": 0,
            "win_pct": None,
            "non_time_win_pct": None,
        }
    surv = sum(1 for r in kp if _row_cap_survived(r))
    wins = sum(1 for r in kp if bool(r.get("official_win", False)))
    nt_wins = sum(1 for r in kp if bool(r.get("non_time_win", False)))
    return {
        "n": n,
        "cap_survival_pct": round(100.0 * surv / n, 1),
        "wins": wins,
        "non_time_wins": nt_wins,
        "win_pct": round(100.0 * wins / n, 1),
        "non_time_win_pct": round(100.0 * nt_wins / n, 1),
    }


def summarize_active_signal_and_slices(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Compute active-signal `Prince+King` summary, `King_Pangaea` slice, and conversion rates."""
    valid = [r for r in rows if r.get("rc", 0) == 0]

    def _agg(group: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        n = len(group)
        if n == 0:
            return {
                "n": 0,
                "official_wins": 0,
                "official_win_pct": None,
                "non_time_wins": 0,
                "non_time_win_pct": None,
                "cap_survival_pct": None,
                "space_wins": 0,
                "apollo_built": 0,
                "space_conversion": None,
                "t200_survivors": 0,
                "non_time_per_t200_survivor": None,
                "mean_bankrupt_turns": None,
                "total_cp_leak": 0,
            }
        off_w = sum(1 for r in group if bool(r.get("official_win", False)))
        nt_w = sum(1 for r in group if bool(r.get("non_time_win", False)))
        surv = sum(1 for r in group if _row_cap_survived(r))
        t200_surv = sum(1 for r in group if _row_t200_survived(r))
        space_w = sum(1 for r in group if _row_is_space_win(r))
        apollo_b = sum(1 for r in group if r.get("apollo_done_turn") is not None or _row_is_space_win(r))
        return {
            "n": n,
            "official_wins": off_w,
            "official_win_pct": round(100.0 * off_w / n, 1),
            "non_time_wins": nt_w,
            "non_time_win_pct": round(100.0 * nt_w / n, 1),
            "cap_survival_pct": round(100.0 * surv / n, 1),
            "space_wins": space_w,
            "apollo_built": apollo_b,
            "space_conversion": round(space_w / float(apollo_b), 4) if apollo_b > 0 else None,
            "t200_survivors": t200_surv,
            "non_time_per_t200_survivor": round(nt_w / float(t200_surv), 4) if t200_surv > 0 else None,
            "mean_bankrupt_turns": round(statistics.mean(float(r.get("bankrupt_turns", 0) or 0) for r in group), 2),
            "total_cp_leak": sum(max(0, audit_leak_count(r)) for r in group),
        }

    pk_rows = [r for r in valid if str(r.get("difficulty", "")).strip().lower() in ("prince", "king")]
    return {
        "active_signal_prince_king": _agg(pk_rows),
        "king_pangaea": _compute_king_pangaea_slice(valid),
        "all_diffs": _agg(valid),
    }


def audit_leak_count(row: Mapping[str, Any]) -> int:
    """A missing or unreadable audit counter is unknown, never zero."""
    value = row.get("cp_leak")
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return -1
    if isinstance(value, float) and not value.is_integer():
        return -1
    try:
        return int(value)
    except ValueError:
        return -1


def invalid_eval_row(row: Mapping[str, Any]) -> bool:
    return (row.get("rc", 0) != 0 or row.get("summary_valid") is False
            or bool(row.get("missing_audit")) or audit_leak_count(row) < 0)


def evaluate_promotion_gate(
    challenger_rows: Sequence[Mapping[str, Any]],
    champion_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    *,
    gate_metric: str = "non_time_win",
    target_difficulty: Optional[str] = None,
    fair_difficulty: str = "prince",
    max_fair_drop_pp: Optional[float] = None,
    max_bankrupt_delta_turns: float = 15.0,
    min_paired_games: int = DEFAULT_MIN_PAIRED_GAMES,
    min_net_wins: int = DEFAULT_MIN_NET_WINS,
    max_mcnemar_p: float = 0.05,
    enforce_mcnemar_p: bool = True,
    n_boot: int = 5000,
    rng_seed: int = 42,
    dev_ladder: bool = False,
    require_sealed_seeds_for_cert: bool = True,
    treatment_env_keys: Sequence[str] = (),
) -> Dict[str, Any]:
    """Evaluate the hardened Council-approved automatic `PROMOTE` / `NO-PROMOTE` gate.

    By default each pair must have identical runtime flags. For an intentional
    policy intervention, declare its environment keys before comparing arms.

    Rules:
      1. `cp_leak == 0` mandatory across ALL attempted games in both arms (fail on any leak or missing audit).
      2. Predetermined minimum paired sample size (`n_pairs >= min_paired_games`, default 18 for dev/unit panels;
         canonical fleet promotion passes `>= 100` paired games on unseen maps/civs) AND
         paired `gate_metric` (`non_time_win` by default) improvement `delta > 0` AND
         paired 95% CI lower bound (`stats_ci.paired_delta_bootstrap_ci`) `ci_lo > 0` AND
         exact two-sided McNemar `mcnemar_p < max_mcnemar_p` (default `0.05`, enforced when `enforce_mcnemar_p=True`) AND
         `net_additional_wins (n01 - n10) >= min_net_wins` (default 2; never promote on a single-win fluke!).
      3. Fair Prince noninferiority guard: Fair Prince win-rate drop vs champion <= `max_fair_drop_pp` (5.0pp).
      4. Bankruptcy spiral guard: challenger mean `bankrupt_turns` <= champion mean + `max_bankrupt_delta_turns` (15.0T).
      5. Explicit 7-tier Deity Milestone classification (`classify_deity_milestone`):
         `NONE` -> `INITIAL_BREAKTHROUGH` -> `EARLY_COMPETENCE` -> `COMPETITIVE` -> `STRONG`
         -> `EXCEPTIONAL` -> `DEITY_CERTIFIED` (Wilson 95% CI lower bound > 50% AND `cp_leak == 0` AND `N >= 36`).
    """
    c_valid = [r for r in challenger_rows if r.get("rc", 0) == 0]
    h_valid = [r for r in (champion_rows or []) if r.get("rc", 0) == 0]

    reasons: List[str] = []
    checks: Dict[str, Any] = {}

    # Audit before filtering for comparable outcomes. A crash can omit the audit.
    attempts = [*challenger_rows, *(champion_rows or [])]
    missing_audit = sum(1 for r in attempts if r.get("missing_audit") or audit_leak_count(r) < 0)
    total_cp_leak = sum(max(0, audit_leak_count(r)) for r in attempts)
    invalid_games = sum(map(invalid_eval_row, attempts))
    cp_leak_pass = bool(c_valid) and total_cp_leak == 0 and invalid_games == 0
    checks["invalid_games"] = invalid_games
    checks["cp_leak_zero"] = cp_leak_pass
    checks["total_cp_leak"] = total_cp_leak
    checks["missing_audit_games"] = missing_audit
    if not cp_leak_pass:
        reasons.append(f"CP_LEAK_FAIL(total_cp_leak={total_cp_leak}, missing_audit={missing_audit}, invalid_games={invalid_games})")

    # Guard 5 (orthogonal milestone & certification): Sealed Deity 7-tier classification
    deity_rows = [r for r in c_valid if str(r.get("difficulty", "")).lower() == "deity"]
    deity_n = len(deity_rows)
    deity_wins = sum(1 for r in deity_rows if bool(r.get("official_win", False)))
    deity_nt_wins = sum(1 for r in deity_rows if bool(r.get("non_time_win", False)))
    deity_attempts = [r for r in challenger_rows if str(r.get("difficulty", "")).lower() == "deity"]
    deity_leaks = sum(max(0, audit_leak_count(r)) for r in deity_attempts)
    deity_missing = sum(map(invalid_eval_row, deity_attempts))
    deity_seeds = [r.get("seed") for r in deity_rows if type(r.get("seed")) is int]
    sealed_seeds_exact = (
        len(deity_attempts) == deity_n == len(deity_seeds) == len(SEALED_DEITY_SEEDS)
        and set(deity_seeds) == SEALED_DEITY_SEEDS
    )
    deity_lo, deity_hi = wilson_ci_95(deity_wins, deity_n)
    deity_milestone = classify_deity_milestone(
        deity_wins,
        deity_n,
        cp_leak=deity_leaks,
        missing_audit=deity_missing,
    )
    if deity_milestone == "DEITY_CERTIFIED" and (
        (require_sealed_seeds_for_cert and not sealed_seeds_exact)
        or not _complete_official_panel(deity_rows)
    ):
        # Never award DEITY_CERTIFIED on non-sealed dev seeds; cap milestone at EXCEPTIONAL until 900001..900036
        deity_milestone = "EXCEPTIONAL"
    deity_certified = (deity_milestone == "DEITY_CERTIFIED")
    checks["deity_n"] = deity_n
    checks["deity_wins"] = deity_wins
    checks["deity_non_time_wins"] = deity_nt_wins
    checks["deity_wilson_ci"] = [round(deity_lo, 4), round(deity_hi, 4)]
    checks["deity_milestone"] = deity_milestone
    checks["deity_min_games_for_cert"] = DEITY_CERT_MIN_GAMES
    checks["deity_sealed_seeds_exact"] = sealed_seeds_exact
    checks["deity_certified"] = deity_certified

    # If no champion baseline was provided, cannot certify paired improvement -> NO-PROMOTE (eval-only report)
    if not h_valid:
        checks["min_paired_games"] = int(min_paired_games)
        checks["n_paired_games"] = 0
        checks["min_paired_games_met"] = False
        checks["min_net_wins"] = int(min_net_wins)
        checks["net_additional_wins"] = 0
        checks["net_wins_met"] = False
        checks["max_mcnemar_p"] = float(max_mcnemar_p)
        checks["enforce_mcnemar_p"] = bool(enforce_mcnemar_p)
        checks["mcnemar_p"] = None
        checks["mcnemar_p_met"] = False
        checks["paired_ci_positive"] = False
        checks["fair_noninferior"] = None
        checks["bankrupt_guard"] = None
        reasons.append("NO_CHAMPION_BASELINE")
        return {
            "verdict": "NO-PROMOTE",
            "deity_milestone": deity_milestone,
            "deity_certified": deity_certified,
            "certification_tags": ["DEITY_CERTIFIED"] if deity_certified else [],
            "reasons": reasons,
            "checks": checks,
            "mcnemar_p": None,
            "paired_ci": None,
            "fair_delta_pp": None,
            "bankrupt_delta_turns": None,
        }

    # Guard 2: Hardened paired sample-size + net-wins + positive-CI gate on effective gate_metric
    if target_difficulty:
        td = normalize_difficulty(target_difficulty)
        c_gate = [r for r in c_valid if str(r.get("difficulty", "")).lower() == td]
        h_gate = [r for r in h_valid if str(r.get("difficulty", "")).lower() == td]
    else:
        c_gate = c_valid
        h_gate = h_valid

    effective_metric = gate_metric
    if dev_ladder and gate_metric == "non_time_win" and h_gate:
        champ_nt_rate = sum(1 for r in h_gate if bool(r.get("non_time_win", False))) / float(len(h_gate))
        if champ_nt_rate < 0.10:
            effective_metric = "official_win"

    # Validate both full arms before slicing. Prince and bankruptcy guards also use
    # outcomes outside the target difficulty.
    full_pairs = _pair_rows_by_key(c_valid, h_valid)
    allowed = set(treatment_env_keys)
    checks["treatment_env_keys"] = sorted(allowed)
    env_match = bool(full_pairs) and all(
        _paired_engine_env_matches(c, h, allowed) for c, h in full_pairs
    )
    checks["matched_engine_env"] = env_match
    if full_pairs and not env_match:
        reasons.append("UNMATCHED_ENGINE_ENV")
    complete = _complete_official_panel(c_valid) and _complete_official_panel(h_valid) and env_match
    checks["complete_matched_panel"] = complete
    if not complete:
        reasons.append("INVALID_OR_UNMATCHED_PANEL")
    matched_gate_pairs = _pair_rows_by_key(c_gate, h_gate) if complete else []
    if matched_gate_pairs:
        c_gate_aligned = [cr for cr, _ in matched_gate_pairs]
        h_gate_aligned = [hr for _, hr in matched_gate_pairs]
        seed_a = _pair_outcomes_by_seed(h_gate_aligned, effective_metric)
        seed_b = _pair_outcomes_by_seed(c_gate_aligned, effective_metric)
        paired_ci = paired_delta_bootstrap_ci(seed_a, seed_b, n_boot=n_boot, alpha=0.05, rng_seed=rng_seed)
        n_pairs = int(paired_ci.get("n_pairs", 0) or 0)
        n01 = int(paired_ci.get("n01", 0) or 0)
        n10 = int(paired_ci.get("n10", 0) or 0)
        net_additional_wins = n01 - n10
        delta = float(paired_ci.get("delta", float("nan")))
        ci_lo = float(paired_ci.get("ci_lo", float("nan")))

        min_paired_met = (n_pairs >= int(min_paired_games))
        net_wins_met = True if effective_metric == "progress_index" else (net_additional_wins >= int(min_net_wins))
        delta_pos = math.isfinite(delta) and (delta > 0.0)
        ci_lo_pos = math.isfinite(ci_lo) and (ci_lo > 0.0)
        if effective_metric == "progress_index":
            mcnemar_p: Optional[float] = None
            mcnemar_met = True
        else:
            raw_mcnemar_p = float(exact_mcnemar_pvalue(n01, n10))
            mcnemar_p = round(raw_mcnemar_p, 6)
            mcnemar_met = math.isfinite(raw_mcnemar_p) and (raw_mcnemar_p < float(max_mcnemar_p))
        mcnemar_ok = mcnemar_met if enforce_mcnemar_p else True
        paired_pass = (
            (paired_ci.get("n_seeds", 0) > 0)
            and min_paired_met
            and net_wins_met
            and delta_pos
            and ci_lo_pos
            and mcnemar_ok
        )
    else:
        paired_ci = {
            "n_seeds": 0,
            "n_pairs": 0,
            "n01": 0,
            "n10": 0,
            "delta": float("nan"),
            "ci_lo": float("nan"),
            "ci_hi": float("nan"),
        }
        n_pairs = 0
        n01 = 0
        n10 = 0
        net_additional_wins = 0
        delta = float("nan")
        ci_lo = float("nan")
        min_paired_met = False
        net_wins_met = False
        delta_pos = False
        ci_lo_pos = False
        mcnemar_p = None
        mcnemar_met = False
        paired_pass = False
        reasons.append("NO_MATCHED_PAIRS")

    checks["min_paired_games"] = int(min_paired_games)
    checks["n_paired_games"] = n_pairs
    checks["min_paired_games_met"] = min_paired_met
    checks["min_net_wins"] = int(min_net_wins)
    checks["net_additional_wins"] = net_additional_wins
    checks["net_wins_met"] = net_wins_met
    checks["max_mcnemar_p"] = float(max_mcnemar_p)
    checks["enforce_mcnemar_p"] = bool(enforce_mcnemar_p)
    checks["mcnemar_p"] = mcnemar_p
    checks["mcnemar_p_met"] = mcnemar_met
    checks["paired_delta_positive"] = delta_pos
    checks["paired_ci_lo_positive"] = ci_lo_pos
    checks["paired_ci_positive"] = paired_pass
    checks["gate_metric"] = effective_metric
    checks["dev_ladder_mode"] = bool(dev_ladder)
    checks["target_difficulty"] = target_difficulty or "all"
    if not min_paired_met:
        reasons.append(f"INSUFFICIENT_PAIRED_GAMES(n_pairs={n_pairs} < min={int(min_paired_games)})")
    if not net_wins_met:
        reasons.append(
            f"INSUFFICIENT_NET_WINS(net_wins={net_additional_wins} < min={int(min_net_wins)}, n01={n01}, n10={n10})"
        )
    if not (delta_pos and ci_lo_pos):
        reasons.append(
            f"PAIRED_CI_NOT_POSITIVE(metric={effective_metric}, delta={paired_ci.get('delta')}, "
            f"ci_lo={paired_ci.get('ci_lo')}, n_pairs={n_pairs})"
        )
    if matched_gate_pairs and enforce_mcnemar_p and not mcnemar_met:
        reasons.append(
            f"MCNEMAR_P_NOT_SIGNIFICANT(mcnemar_p={mcnemar_p}, max={float(max_mcnemar_p):.4f}, "
            f"n01={n01}, n10={n10})"
        )

    # Guard 3: Fair Prince noninferiority (avoid 1-game veto trap at N<=18 in dev_ladder mode;
    # fail closed when Prince is in scope and either arm has zero valid Prince rows!)
    fd = normalize_difficulty(fair_difficulty)
    c_fair = [r for r in c_valid if str(r.get("difficulty", "")).lower() == fd]
    h_fair = [r for r in h_valid if str(r.get("difficulty", "")).lower() == fd]
    if max_fair_drop_pp is None:
        eff_fair_drop_pp = 10.0 if (dev_ladder and len(c_fair) <= 18) else 5.0
    else:
        eff_fair_drop_pp = float(max_fair_drop_pp)
    any_fair_attempted = any(
        str(r.get("difficulty", "")).strip().lower() == fd
        for r in (*challenger_rows, *(champion_rows or ()))
    )
    fair_in_scope = (
        (target_difficulty is not None and normalize_difficulty(target_difficulty) == fd)
        or any_fair_attempted
        or (target_difficulty is None and (not c_valid or not h_valid))
    )
    if c_fair and h_fair:
        c_fair_wr = sum(1 for r in c_fair if bool(r.get("official_win", False))) / float(len(c_fair))
        h_fair_wr = sum(1 for r in h_fair if bool(r.get("official_win", False))) / float(len(h_fair))
        fair_delta_pp = round((c_fair_wr - h_fair_wr) * 100.0, 2)
        fair_pass = fair_delta_pp >= -eff_fair_drop_pp
    elif not fair_in_scope:
        fair_delta_pp = None
        fair_pass = True
    else:
        fair_delta_pp = None
        fair_pass = False
    checks["fair_noninferior"] = fair_pass
    checks["fair_in_scope"] = fair_in_scope
    checks["fair_delta_pp"] = fair_delta_pp
    checks["max_fair_drop_pp"] = eff_fair_drop_pp
    if not fair_pass:
        if fair_delta_pp is None:
            reasons.append(f"MISSING_FAIR_PRINCE_ROWS(challenger={len(c_fair)}, champion={len(h_fair)})")
        else:
            reasons.append(f"FAIR_PRINCE_DROP(delta={fair_delta_pp:+.2f}pp < -{eff_fair_drop_pp:.1f}pp)")

    # Guard 4: Mean bankrupt turns guard (not spiraling > +15T worse than champion)
    c_bankr_mean = statistics.mean(float(r.get("bankrupt_turns", 0)) for r in c_valid) if c_valid else 0.0
    h_bankr_mean = statistics.mean(float(r.get("bankrupt_turns", 0)) for r in h_valid) if h_valid else 0.0
    bankrupt_delta = round(c_bankr_mean - h_bankr_mean, 2)
    bankrupt_pass = bankrupt_delta <= float(max_bankrupt_delta_turns)
    checks["bankrupt_guard"] = bankrupt_pass
    checks["challenger_mean_bankrupt_turns"] = round(c_bankr_mean, 2)
    checks["champion_mean_bankrupt_turns"] = round(h_bankr_mean, 2)
    checks["bankrupt_delta_turns"] = bankrupt_delta
    if not bankrupt_pass:
        reasons.append(
            f"BANKRUPTCY_SPIRAL_GUARD(delta={bankrupt_delta:+.2f}T > +{max_bankrupt_delta_turns:.1f}T)"
        )

    promote = cp_leak_pass and paired_pass and fair_pass and bankrupt_pass

    # Active-signal Prince+King summary + King_Pangaea slice + Two-Tier DEV_ANCHOR verdict
    # (DEV_ANCHOR is strictly distinct from official PROMOTE champion — used to advance dev lineages
    # on strong active-signal Prince+King gains without diluting the official champion bar!)
    pk_diffs = {"prince", "king"}
    c_pk_rows = [r for r in c_valid if str(r.get("difficulty", "")).strip().lower() in pk_diffs]
    h_pk_rows = [r for r in h_valid if str(r.get("difficulty", "")).strip().lower() in pk_diffs]
    pk_pairs = _pair_rows_by_key(c_pk_rows, h_pk_rows)
    pk_n01 = sum(
        1 for cr, hr in pk_pairs
        if bool(cr.get("official_win", False)) and not bool(hr.get("official_win", False))
    )
    pk_n10 = sum(
        1 for cr, hr in pk_pairs
        if not bool(cr.get("official_win", False)) and bool(hr.get("official_win", False))
    )
    pk_net_wins = pk_n01 - pk_n10
    pk_paired_ci = None
    if pk_pairs:
        pk_seed_a = _pair_outcomes_by_seed([hr for _, hr in pk_pairs], "official_win")
        pk_seed_b = _pair_outcomes_by_seed([cr for cr, _ in pk_pairs], "official_win")
        pk_paired_ci = paired_delta_bootstrap_ci(pk_seed_a, pk_seed_b, n_boot=min(n_boot, 2000), alpha=0.05, rng_seed=rng_seed)

    cand_slices = summarize_active_signal_and_slices(c_valid)
    champ_slices = summarize_active_signal_and_slices(h_valid)
    c_kp = cand_slices["king_pangaea"]
    h_kp = champ_slices["king_pangaea"]
    kp_surv_ok = True
    if c_kp.get("cap_survival_pct") is not None and h_kp.get("cap_survival_pct") is not None:
        kp_surv_ok = float(c_kp["cap_survival_pct"]) >= float(h_kp["cap_survival_pct"]) - 10.0

    dev_anchor_reasons: List[str] = []
    if not cp_leak_pass:
        dev_anchor_reasons.append("CP_LEAK_FAIL")
    if not bankrupt_pass:
        dev_anchor_reasons.append("BANKRUPTCY_SPIRAL_GUARD")
    if not fair_pass:
        dev_anchor_reasons.append("FAIR_PRINCE_DROP")
    if len(pk_pairs) < 12:
        dev_anchor_reasons.append(f"INSUFFICIENT_PK_PAIRS(n={len(pk_pairs)}<12)")
    if pk_net_wins < 2:
        dev_anchor_reasons.append(f"PK_NET_WINS_LOW(pk_net={pk_net_wins}<2)")
    if net_additional_wins < 1:
        dev_anchor_reasons.append(f"OVERALL_NET_WINS_NONPOS(net={net_additional_wins}<1)")
    if not kp_surv_ok:
        dev_anchor_reasons.append(
            f"KING_PANGAEA_SURVIVAL_DROP(cand={c_kp.get('cap_survival_pct')}% vs champ={h_kp.get('cap_survival_pct')}%)"
        )

    dev_anchor_eligible = (not promote) and (len(dev_anchor_reasons) == 0)
    two_tier_verdict = "PROMOTE" if promote else ("DEV_ANCHOR" if dev_anchor_eligible else "NO-PROMOTE")
    checks["two_tier_verdict"] = two_tier_verdict
    checks["dev_anchor_eligible"] = dev_anchor_eligible
    checks["pk_n_pairs"] = len(pk_pairs)
    checks["pk_n01"] = pk_n01
    checks["pk_n10"] = pk_n10
    checks["pk_net_wins"] = pk_net_wins
    checks["king_pangaea_survival_ok"] = kp_surv_ok

    return {
        "verdict": "PROMOTE" if promote else "NO-PROMOTE",
        "two_tier_verdict": two_tier_verdict,
        "dev_anchor": dev_anchor_eligible,
        "dev_anchor_reasons": dev_anchor_reasons if dev_anchor_reasons else (["OFFICIAL_PROMOTE"] if promote else ["DEV_ANCHOR_PASSED"]),
        "deity_milestone": deity_milestone,
        "deity_certified": deity_certified,
        "certification_tags": ["DEITY_CERTIFIED"] if deity_certified else [],
        "reasons": reasons if reasons else ["ALL_COUNCIL_GUARDS_PASSED"],
        "checks": checks,
        "mcnemar_p": mcnemar_p,
        "paired_ci": paired_ci,
        "active_signal_prince_king": {
            "challenger": cand_slices["active_signal_prince_king"],
            "champion": champ_slices["active_signal_prince_king"],
            "n_pairs": len(pk_pairs),
            "n01": pk_n01,
            "n10": pk_n10,
            "net_wins": pk_net_wins,
            "paired_ci": pk_paired_ci,
        },
        "king_pangaea": {
            "challenger": c_kp,
            "champion": h_kp,
        },
        "fair_delta_pp": fair_delta_pp,
        "bankrupt_delta_turns": bankrupt_delta,
    }


_PAIR_CONTEXT = ("map", "engine_hash", "db_hash", "lua_hash", "major_civs",
                 "major_leaders", "seat_civ", "seat_leader")


def _paired_engine_env_matches(a: Mapping[str, Any], b: Mapping[str, Any], allowed: set[str]) -> bool:
    # Legacy panels may omit the field on both arms. A one-sided omission
    # cannot establish equivalence, even if the other environment is empty.
    if "engine_env" not in a or "engine_env" not in b:
        return "engine_env" not in a and "engine_env" not in b
    left, right = a["engine_env"], b["engine_env"]
    if not isinstance(left, Mapping) or not isinstance(right, Mapping):
        return False
    return ({k: v for k, v in left.items() if k not in allowed}
            == {k: v for k, v in right.items() if k not in allowed})


def _row_horizon_ended(row: Mapping[str, Any], allow_truncated_horizon_turns: Optional[int] = None) -> bool:
    """Return True if row ended officially, or cleanly reached an explicit short-horizon cap (<330T)."""
    if row.get("official_ended") is True:
        return True
    if allow_truncated_horizon_turns is not None and int(allow_truncated_horizon_turns) < 330:
        end_turn = row.get("end_turn")
        if type(end_turn) is int and end_turn >= int(allow_truncated_horizon_turns):
            return True
    return False


def _complete_official_panel(
    rows: Sequence[Mapping[str, Any]],
    *,
    allow_truncated_horizon_turns: Optional[int] = None,
) -> bool:
    """Require one pinned build and an auditable, completed outcome on every opening."""
    if not rows:
        return False
    for r in rows:
        if (any(not r.get(k) for k in _PAIR_CONTEXT)
                or any(r[k] != rows[0][k] for k in ("engine_hash", "db_hash", "lua_hash"))
                or type(r.get("seed")) is not int or type(r.get("seat")) is not int
                or not r.get("difficulty") or not _row_horizon_ended(r, allow_truncated_horizon_turns)
                or type(r.get("official_win")) is not bool or type(r.get("non_time_win")) is not bool
                or r.get("unhandled") != 0 or r.get("neural_ownership_pct") != 100
                or r.get("missing_audit") is not False or r.get("summary_valid") is not True):
            return False
    return True


def validate_matched_panel(
    arms: Mapping[str, Sequence[Mapping[str, Any]]], *, seeds: range, difficulty: str,
    engine_hash: str, seat: int = 0, allow_truncated_horizon_turns: Optional[int] = None,
) -> None:
    """Validate raw rows before indexing. Equal arm sizes alone cannot establish pairing."""
    if len(arms) < 2 or not seeds or not engine_hash:
        raise ValueError("missing contrast, openings or engine pin")
    reference = next(iter(arms.values()))
    for name, rows in arms.items():
        if (not _complete_official_panel(rows, allow_truncated_horizon_turns=allow_truncated_horizon_turns)
                or sorted(r["seed"] for r in rows) != list(seeds)
                or any(r["difficulty"] != difficulty or r["seat"] != seat
                       or r["engine_hash"] != engine_hash or r.get("rc") != 0
                       or r.get("cp_leak") != 0 or type(r.get("cap_lost")) is not bool
                       or r.get("engine_env") != reference[0].get("engine_env") for r in rows)
                or len(_pair_rows_by_key(rows, reference)) != len(seeds)):
            raise ValueError(f"{name}: incomplete, invalid or unmatched official panel")


def _pair_rows_by_key(
    challenger_rows: Sequence[Mapping[str, Any]],
    champion_rows: Sequence[Mapping[str, Any]],
) -> List[Tuple[Mapping[str, Any], Mapping[str, Any]]]:
    """Reject the whole comparison on missing, duplicate or mismatched openings."""
    if not challenger_rows or len(challenger_rows) != len(champion_rows):
        return []
    if any(type(r.get("seed")) is not int for arm in (challenger_rows, champion_rows) for r in arm):
        return []
    try:
        c = {_canonical_pair_key(r): r for r in challenger_rows}
        h = {_canonical_pair_key(r): r for r in champion_rows}
    except (TypeError, ValueError):
        return []
    if len(c) != len(challenger_rows) or c.keys() != h.keys():
        return []
    if any(c[k].get(field) != h[k].get(field) for k in c for field in _PAIR_CONTEXT):
        return []
    return [(c[k], h[k]) for k in sorted(c)]


def _compute_dow_rate(rows: Sequence[Mapping[str, Any]]) -> float:
    """Proportion of games in which the evaluated seat proactively declared war."""
    if not rows:
        return 0.0
    vals: List[float] = []
    for r in rows:
        if r.get("seat_dows") is not None:
            vals.append(1.0 if int(r["seat_dows"]) > 0 else 0.0)
        elif r.get("dow_rate") is not None:
            vals.append(float(r["dow_rate"]))
        else:
            vals.append(0.0)
    return sum(vals) / float(len(vals))


def evaluate_stage1_futility(
    stage1_games: Sequence[Mapping[str, Any]],
    champion_games: Optional[Sequence[Mapping[str, Any]]] = None,
    *,
    fair_difficulty: str = "prince",
    max_fair_drop_pp: float = 13.9,
    min_futility_prince_net: int = 5,
    futility_mcnemar_alpha: float = 0.05,
    max_dow_rate: float = 0.12,
    champion_dow_rate_cap: float = 0.06,
    max_bankrupt_delta_turns: float = 15.0,
    min_fair_pairs: int = 1,
) -> Dict[str, Any]:
    """Evaluate Stage-1 (Prince + King) strict futility early-stop conditions.

    Halts with `early_stop=True` (`NO-PROMOTE`) — skipping Emperor + Deity — ONLY on
    genuine statistical futility conditions that avoid the 33.6% null false-kill rate of -5.0pp:
      (a) any `cp_leak > 0` on challenger,
      (b) `FAIR_PRINCE_DROP`: genuine statistical futility on complete Prince paired set —
          `prince_net <= -min_futility_prince_net` (default `-5`, i.e. `-13.9pp` on N=36) OR
          one-sided McNemar `p_worse < futility_mcnemar_alpha` (default `0.05`),
      (c) `DOW_EXPLOSION`: `challenger_dow_rate > 0.12` when `champion_dow_rate <= 0.06`,
      (d) `BANKRUPTCY_EXPLOSION`: `bankrupt_delta_turns > +15.0` on Prince + King.

    Final promotion in `evaluate_promotion_gate` remains strictly gated (`max_fair_drop_pp=5.0`).
    """
    if champion_games is None:
        has_arm_labels = any(r.get("arm") in ("challenger", "champion", "h2h_challenger", "h2h_champion") for r in stage1_games)
        if has_arm_labels:
            c_all_valid = [
                r for r in stage1_games
                if r.get("rc", 0) == 0 and r.get("arm") in ("challenger", "h2h_challenger")
            ]
            c_valid = [r for r in stage1_games if r.get("rc", 0) == 0 and r.get("arm") == "challenger"]
            h_valid = [r for r in stage1_games if r.get("rc", 0) == 0 and r.get("arm") == "champion"]
        else:
            c_all_valid = [r for r in stage1_games if r.get("rc", 0) == 0]
            c_valid = c_all_valid
            h_valid = []
    else:
        c_all_valid = [r for r in stage1_games if r.get("rc", 0) == 0]
        c_valid = [r for r in stage1_games if r.get("rc", 0) == 0 and r.get("arm", "challenger") != "h2h_challenger"]
        h_valid = [r for r in champion_games if r.get("rc", 0) == 0 and r.get("arm", "champion") != "h2h_champion"]

    reasons: List[str] = []

    # (a) Any cp_leak > 0 on challenger
    total_cp_leak = sum(max(0, int(r.get("cp_leak", 0) or 0)) for r in c_all_valid)
    cp_leak_triggered = total_cp_leak > 0
    if cp_leak_triggered:
        reasons.append(f"CP_LEAK_FAIL(total_cp_leak={total_cp_leak})")

    # (b) FAIR_PRINCE_DROP: genuine statistical futility on complete Prince paired set
    #     (prince_net <= -5, i.e., -13.9pp on N=36, OR one-sided McNemar p_worse < 0.05)
    fd = normalize_difficulty(fair_difficulty)
    c_fair = [r for r in c_valid if str(r.get("difficulty", "")).strip().lower() == fd]
    h_fair = [r for r in h_valid if str(r.get("difficulty", "")).strip().lower() == fd]
    fair_pairs = _pair_rows_by_key(c_fair, h_fair)
    fair_complete_paired = (
        len(fair_pairs) >= int(min_fair_pairs)
        and len(fair_pairs) == len(c_fair)
        and len(fair_pairs) == len(h_fair)
    )
    fair_delta_pp: Optional[float] = None
    prince_n01 = 0
    prince_n10 = 0
    prince_net: Optional[int] = None
    fair_mcnemar_p_worse: Optional[float] = None
    fair_drop_triggered = False
    if fair_complete_paired:
        c_fair_wr = sum(1 for cr, _ in fair_pairs if bool(cr.get("official_win", False))) / float(len(fair_pairs))
        h_fair_wr = sum(1 for _, hr in fair_pairs if bool(hr.get("official_win", False))) / float(len(fair_pairs))
        fair_delta_pp = round((c_fair_wr - h_fair_wr) * 100.0, 2)
        prince_n01 = sum(
            1 for cr, hr in fair_pairs
            if bool(cr.get("official_win", False)) and not bool(hr.get("official_win", False))
        )
        prince_n10 = sum(
            1 for cr, hr in fair_pairs
            if not bool(cr.get("official_win", False)) and bool(hr.get("official_win", False))
        )
        prince_net = prince_n01 - prince_n10
        fair_mcnemar_p_worse = round(_exact_mcnemar_one_sided_worse(prince_n01, prince_n10), 6)
        fair_drop_triggered = (
            fair_delta_pp < -float(max_fair_drop_pp)
            or prince_net <= -int(min_futility_prince_net)
            or (prince_n10 > prince_n01 and fair_mcnemar_p_worse < float(futility_mcnemar_alpha))
        )
        if fair_drop_triggered:
            reasons.append(
                f"FAIR_PRINCE_DROP(prince_net={prince_net:+d}, delta={fair_delta_pp:+.2f}pp, "
                f"n01={prince_n01}, n10={prince_n10}, p_worse={fair_mcnemar_p_worse:.4f}, n_pairs={len(fair_pairs)})"
            )

    # Stage-1 Prince+King slice for DoW and Bankruptcy checks
    pk_diffs = {"prince", "king"}
    c_pk = [r for r in c_valid if str(r.get("difficulty", "")).strip().lower() in pk_diffs] or c_valid
    h_pk = [r for r in h_valid if str(r.get("difficulty", "")).strip().lower() in pk_diffs] or h_valid

    # (c) DOW_EXPLOSION: challenger_dow_rate > 0.12 when champion <= 0.06
    challenger_dow_rate: Optional[float] = _compute_dow_rate(c_pk) if c_pk else None
    champion_dow_rate: Optional[float] = _compute_dow_rate(h_pk) if h_pk else None
    dow_triggered = bool(
        challenger_dow_rate is not None
        and champion_dow_rate is not None
        and challenger_dow_rate > float(max_dow_rate)
        and champion_dow_rate <= float(champion_dow_rate_cap)
    )
    if dow_triggered:
        reasons.append(
            f"DOW_EXPLOSION(challenger={challenger_dow_rate:.3f} > {float(max_dow_rate):.2f}, "
            f"champion={champion_dow_rate:.3f} <= {float(champion_dow_rate_cap):.2f})"
        )

    # (d) BANKRUPTCY_EXPLOSION: bankrupt_delta_turns > +15.0 on Prince+King
    if c_pk and h_pk:
        c_bankr_mean = statistics.mean(float(r.get("bankrupt_turns", 0) or 0) for r in c_pk)
        h_bankr_mean = statistics.mean(float(r.get("bankrupt_turns", 0) or 0) for r in h_pk)
        bankrupt_delta_turns: Optional[float] = round(c_bankr_mean - h_bankr_mean, 2)
        bankrupt_triggered = bankrupt_delta_turns > float(max_bankrupt_delta_turns)
    else:
        c_bankr_mean = 0.0
        h_bankr_mean = 0.0
        bankrupt_delta_turns = None
        bankrupt_triggered = False
    if bankrupt_triggered:
        reasons.append(
            f"BANKRUPTCY_EXPLOSION(delta={bankrupt_delta_turns:+.2f}T > +{float(max_bankrupt_delta_turns):.1f}T)"
        )

    early_stop = bool(reasons)
    return {
        "early_stop": early_stop,
        "verdict": "NO-PROMOTE" if early_stop else "CONTINUE",
        "reasons": reasons,
        "checks": {
            "cp_leak_triggered": cp_leak_triggered,
            "total_cp_leak": total_cp_leak,
            "fair_prince_drop_triggered": fair_drop_triggered,
            "fair_delta_pp": fair_delta_pp,
            "prince_n01": prince_n01,
            "prince_n10": prince_n10,
            "prince_net": prince_net,
            "fair_mcnemar_p_worse": fair_mcnemar_p_worse,
            "min_futility_prince_net": int(min_futility_prince_net),
            "futility_mcnemar_alpha": float(futility_mcnemar_alpha),
            "fair_n_pairs": len(fair_pairs),
            "fair_complete_paired": fair_complete_paired,
            "max_fair_drop_pp": float(max_fair_drop_pp),
            "dow_explosion_triggered": dow_triggered,
            "challenger_dow_rate": round(challenger_dow_rate, 4) if challenger_dow_rate is not None else None,
            "champion_dow_rate": round(champion_dow_rate, 4) if champion_dow_rate is not None else None,
            "max_dow_rate": float(max_dow_rate),
            "champion_dow_rate_cap": float(champion_dow_rate_cap),
            "bankruptcy_explosion_triggered": bankrupt_triggered,
            "challenger_mean_bankrupt_turns": round(c_bankr_mean, 2),
            "champion_mean_bankrupt_turns": round(h_bankr_mean, 2),
            "bankrupt_delta_turns": bankrupt_delta_turns,
            "max_bankrupt_delta_turns": float(max_bankrupt_delta_turns),
        },
    }


def group_jobs_into_paired_seed_batches(
    jobs: Sequence[Mapping[str, Any]],
    batch_size: int = 6,
) -> List[List[Dict[str, Any]]]:
    """Group eval jobs into complete paired-seed batches (never splitting a seed across batches),
    keeping LPT order (`sort_jobs_lpt`) inside each batch."""
    bs = max(1, int(batch_size))
    by_seed: Dict[Any, List[Dict[str, Any]]] = collections.defaultdict(list)
    seed_order: List[Any] = []
    for j in jobs:
        s = j.get("seed")
        if s not in by_seed:
            seed_order.append(s)
        by_seed[s].append(dict(j))
    batches: List[List[Dict[str, Any]]] = []
    for i in range(0, len(seed_order), bs):
        chunk_seeds = seed_order[i : i + bs]
        chunk_jobs: List[Dict[str, Any]] = []
        for s in chunk_seeds:
            chunk_jobs.extend(by_seed[s])
        batches.append(sort_jobs_lpt(chunk_jobs))
    return batches


def evaluate_paired_batch_mathematical_futility(
    challenger_rows: Sequence[Mapping[str, Any]],
    champion_rows: Sequence[Mapping[str, Any]],
    *,
    remaining_pairs_by_diff: Mapping[str, int],
    target_difficulty: Optional[str] = None,
    gate_metric: str = "non_time_win",
    fair_difficulty: str = "prince",
    max_fair_drop_pp: Optional[float] = None,
    min_net_wins: int = DEFAULT_MIN_NET_WINS,
    dev_ladder: bool = False,
) -> Dict[str, Any]:
    """Zero-Type-I-error exact mathematical futility check after each complete paired-seed batch.

    Early-stops ONLY when it is mathematically impossible for the remaining paired games
    to satisfy the strict promotion gate even if challenger wins 100% of remaining pairs:
      1. `cp_leak_impossible`: any `cp_leak > 0` or missing audit on challenger.
      2. `fair_impossible`: even winning every remaining Prince pair leaves Fair Prince drop < -max_fair_drop_pp.
      3. `net_wins_impossible`: even winning every remaining pair leaves `net_wins < min_net_wins`.
    """
    c_valid = [r for r in challenger_rows if r.get("rc", 0) == 0]
    h_valid = [r for r in champion_rows if r.get("rc", 0) == 0]
    reasons: List[str] = []

    total_cp_leak = sum(max(0, int(r.get("cp_leak", 0) or 0)) for r in c_valid)
    missing_audit = sum(1 for r in c_valid if int(r.get("cp_leak", 0) or 0) < 0)
    cp_leak_impossible = (total_cp_leak > 0) or (missing_audit > 0)
    if cp_leak_impossible:
        reasons.append(f"MATH_FUTILE_CP_LEAK(total_cp_leak={total_cp_leak}, missing_audit={missing_audit})")

    fd = normalize_difficulty(fair_difficulty)
    c_fair = [r for r in c_valid if str(r.get("difficulty", "")).strip().lower() == fd]
    h_fair = [r for r in h_valid if str(r.get("difficulty", "")).strip().lower() == fd]
    fair_pairs = _pair_rows_by_key(c_fair, h_fair)
    rem_fair = int(remaining_pairs_by_diff.get(fd, 0) or 0)
    tot_fair = len(fair_pairs) + rem_fair
    if max_fair_drop_pp is None:
        eff_fair_drop_pp = 10.0 if (dev_ladder and tot_fair <= 18) else 5.0
    else:
        eff_fair_drop_pp = float(max_fair_drop_pp)

    fair_impossible = False
    max_possible_fair_delta_pp: Optional[float] = None
    if tot_fair > 0 and fair_pairs:
        c_fw = sum(1 for cr, _ in fair_pairs if bool(cr.get("official_win", False)))
        h_fw = sum(1 for _, hr in fair_pairs if bool(hr.get("official_win", False)))
        opt_fair_net = (c_fw - h_fw) + rem_fair
        max_possible_fair_delta_pp = round((opt_fair_net / float(tot_fair)) * 100.0, 2)
        if max_possible_fair_delta_pp < -eff_fair_drop_pp - 1e-9:
            fair_impossible = True
            reasons.append(
                f"MATH_FUTILE_FAIR_PRINCE(max_possible_delta={max_possible_fair_delta_pp:+.2f}pp < -{eff_fair_drop_pp:.1f}pp)"
            )

    target = normalize_difficulty(target_difficulty) if target_difficulty else None
    all_pairs = _pair_rows_by_key(c_valid, h_valid)
    if target:
        all_pairs = [(c, h) for c, h in all_pairs if normalize_difficulty(c["difficulty"]) == target]
    rem_total = sum(max(0, int(v or 0)) for d, v in remaining_pairs_by_diff.items()
                    if not target or normalize_difficulty(d) == target)

    # At the end of a dev ladder the champion non-time rate can cross 10%
    # in either direction. Bound every metric that can still be selected.
    metrics = [gate_metric]
    if dev_ladder and gate_metric == "non_time_win":
        nt = sum(bool(h.get("non_time_win")) for _, h in all_pairs)
        total = len(all_pairs) + rem_total
        if 10 * nt < total:
            metrics = ["official_win"]
            if 10 * (nt + rem_total) >= total:
                metrics.append("non_time_win")

    def flips(metric: str) -> Tuple[int, int]:
        return (sum(bool(c.get(metric)) and not h.get(metric, False) for c, h in all_pairs),
                sum(not c.get(metric, False) and bool(h.get(metric)) for c, h in all_pairs))

    n01, n10 = max(map(flips, metrics), key=lambda counts: counts[0] - counts[1])
    max_possible_net = (n01 - n10) + rem_total
    net_wins_impossible = gate_metric != "progress_index" and max_possible_net < int(min_net_wins)
    if net_wins_impossible:
        reasons.append(
            f"MATH_FUTILE_NET_WINS(max_possible_net={max_possible_net} < min={int(min_net_wins)}, n01={n01}, n10={n10}, rem={rem_total})"
        )

    early_stop = bool(reasons)
    return {
        "early_stop": early_stop,
        "verdict": "NO-PROMOTE" if early_stop else "CONTINUE",
        "reasons": reasons,
        "checks": {
            "cp_leak_impossible": cp_leak_impossible,
            "fair_impossible": fair_impossible,
            "net_wins_impossible": net_wins_impossible,
            "max_possible_fair_delta_pp": max_possible_fair_delta_pp,
            "max_possible_net_wins": max_possible_net,
            "n01": n01,
            "n10": n10,
            "remaining_total_pairs": rem_total,
            "remaining_fair_pairs": rem_fair,
        },
    }


def compute_gpu_transfer_gap(
    real_rows: Sequence[Mapping[str, Any]],
    *,
    gpu_win_rate: Optional[float] = None,
    gpu_non_time_win_rate: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute GPU-vs-Real-BNW transfer gap with 95% Wilson CI on real BNW outcomes."""
    valid = [r for r in real_rows if r.get("rc", 0) == 0]
    n = len(valid)
    wins = sum(1 for r in valid if bool(r.get("official_win", False)))
    nt_wins = sum(1 for r in valid if bool(r.get("non_time_win", False)))
    real_wr = (wins / float(n)) if n > 0 else 0.0
    real_nt_wr = (nt_wins / float(n)) if n > 0 else 0.0
    wr_lo, wr_hi = wilson_ci_95(wins, n)
    nt_lo, nt_hi = wilson_ci_95(nt_wins, n)
    out: Dict[str, Any] = {
        "n_real_games": n,
        "real_win_rate": round(real_wr, 4),
        "real_win_ci95": [round(wr_lo, 4), round(wr_hi, 4)],
        "real_non_time_win_rate": round(real_nt_wr, 4),
        "real_non_time_ci95": [round(nt_lo, 4), round(nt_hi, 4)],
        "gpu_win_rate": round(float(gpu_win_rate), 4) if gpu_win_rate is not None else None,
        "gpu_non_time_win_rate": round(float(gpu_non_time_win_rate), 4) if gpu_non_time_win_rate is not None else None,
        "win_rate_transfer_gap_pp": (
            round((real_wr - float(gpu_win_rate)) * 100.0, 2) if gpu_win_rate is not None else None
        ),
        "non_time_transfer_gap_pp": (
            round((real_nt_wr - float(gpu_non_time_win_rate)) * 100.0, 2) if gpu_non_time_win_rate is not None else None
        ),
    }
    return out


# ============================================================================
# Single Game Execution (`civ5-headless`)
# ============================================================================
def critic_difficulty_id(difficulty: str) -> str:
    """Match the public opponent difficulty IDs used for critic training."""
    ids = {"prince": "0", "king": "1", "emperor": "2", "immortal": "3", "deity": "4"}
    return ids[difficulty.strip().lower()]


def run_single_eval_game(job: Dict[str, Any]) -> Dict[str, Any]:
    seat = int(job.get("seat", 0))
    fc_mask = int(job.get("fc_mask", 1 << seat))
    gdir = Path(job["work_dir"]) / f"{job['arm']}_{job['difficulty']}_s{job['seed']}_p{seat}_{os.getpid()}"
    shutil.rmtree(gdir, ignore_errors=True)
    gdir.mkdir(parents=True, exist_ok=True)
    sum_csv = gdir / "summary.csv"
    ev_csv = gdir / "events.csv"
    wars_csv = gdir / "wars.csv"
    audit_path = gdir / "audit.json"
    fct1_path = gdir / "g.fct1"
    local_db = gdir / "equal.db"

    t0 = time.monotonic()
    try:
        shutil.copyfile(job["db_path"], local_db)
        cmd = [
            job["binary"],
            "--db", str(local_db),
            "--text-db", "",
            "--logs", "",
            *job["lua_flags"],
            "--map", job["map"],
            "--size", job.get("size", "WORLDSIZE_SMALL"),
            "--speed", job.get("speed", "GAMESPEED_QUICK"),
            "--handicap", "HANDICAP_PRINCE",
            "--players", str(int(job.get("players", 6))),
            "--turns", str(int(job["turns"])),
            "--seed", str(int(job["seed"])),
            "--summary", str(sum_csv),
            "--events", str(ev_csv),
            "--wars", str(wars_csv),
        ]

        # Strip all inherited CIV5_* env vars; NEVER set CIV5_STOP_ON_SEAT0_DEAD on official/virgin gates.
        env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
        # Preserve explicit v23/v24/v25 engine feature flags (explicitly whitelisted; never STOP_ON_SEAT0_DEAD).
        engine_env_applied: Dict[str, str] = {}
        for _ek in (
            "CIV5_FC_V23_INTERFACE",
            "CIV5_FC_V24_PLAN_PERSIST",
            "CIV5_FC_V24_PLAN_INTERVAL",
            "CIV5_FC_V24_PLAN_EMA",
            "CIV5_FC_V24_RIVAL_OBS",
            "CIV5_FC_V25_NAVAL_ECON",
            "CIV5_FC_V25_SAFE_EMERG_SS",
            "CIV5_FC_VARLEN_WORLD",
            "CIV5_FC_V26_SPACE_CONV",
            "CIV5_FC_V18_CULTURE_OBS",
            "CIV5_FC_V18_CS_GIFT_UNCAP",
            "CIV5_FC_PATH2_SPACE",
            "CIV5_FC_PATH2_MACRO",
            "CIV5_FC_PATH2_CAPITAL",
            "CIV5_FC_PATH2_WORKERS",
            "CIV5_FC_PATH2_TACTICS",
            "CIV5_FC_PATH2_DIPLO",
            "CIV5_FC_PATH2_GENOME",
            "CIV5_FC_PATH2_WAR_PORTFOLIO",
            "CIV5_FC_ENSEMBLE_MODE",
            "CIV5_FC_CRITIC_THETA",
            "CIV5_FC_CRITIC_THETA_OFF",
            "CIV5_FC_CRITIC_DIFF_ID",
            "CIV5_FC_PLAN_BIAS",
            "CIV5_FC_PLAN_BIAS_STRENGTH",
            "CIV5_FC_PLAN_START_TURN",
            "CIV5_FC_PLAN_END_TURN",
            "CIV5_FC_PLAN_SUB_MASK",
            "CIV5_FC_MACRO_EPS",
            "CIV5_FC_SEED",
        ):
            _ev = os.environ.get(_ek, "")
            if _ev != "":
                env[_ek] = _ev
                engine_env_applied[_ek] = _ev
        _ens_raw = str(os.environ.get("CIV5_FC_ENSEMBLE_WEIGHTS", "") or "").strip()
        if _ens_raw:
            _ens_paths = [Path(tok).resolve() for tok in _ens_raw.split(":") if tok.strip()]
            env["CIV5_FC_ENSEMBLE_WEIGHTS"] = ":".join(str(p) for p in _ens_paths)
            engine_env_applied["CIV5_FC_ENSEMBLE_SHA256"] = ",".join(
                sha256_file(p)[:16] for p in _ens_paths
            )
        _c_enc_raw = str(os.environ.get("CIV5_FC_CRITIC_ENCODER", "") or "").strip()
        _c_head_raw = str(os.environ.get("CIV5_FC_CRITIC_HEAD", "") or "").strip()
        if _c_enc_raw and _c_head_raw:
            _c_enc_p = Path(_c_enc_raw).resolve()
            _c_head_p = Path(_c_head_raw).resolve()
            env["CIV5_FC_CRITIC_ENCODER"] = str(_c_enc_p)
            env["CIV5_FC_CRITIC_HEAD"] = str(_c_head_p)
            engine_env_applied["CIV5_FC_CRITIC_SHA256"] = (
                f"{sha256_file(_c_enc_p)[:16]},{sha256_file(_c_head_p)[:16]}"
            )
            diff_id = critic_difficulty_id(job["difficulty"])
            if env.setdefault("CIV5_FC_CRITIC_DIFF_ID", diff_id) != diff_id:
                raise ValueError("Critic difficulty disagrees with the current game")
            engine_env_applied["CIV5_FC_CRITIC_DIFF_ID"] = diff_id
        if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
            env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
            env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
            env["MIMALLOC_PURGE_DELAY"] = "-1"

        env["CIV5_FULL_CONTROL_MASK"] = str(fc_mask)
        env["CIV5_FC_WEIGHTS"] = job["weights"]
        env["CIV5_FC_FEAT_SCHEMA"] = str(job.get("feat_schema", 2))
        env["CIV5_FC_TEMP"] = f"{float(job.get('temp', 0.0)):.3f}"
        env["CIV5_FC_AUDIT_PATH"] = str(audit_path)
        if job.get("record_fct1", True):
            env["CIV5_FC_FCT1_PATH"] = str(fct1_path)

        if job.get("opp_weights"):
            env["CIV5_FC_OPP_WEIGHTS"] = job["opp_weights"]
            env["CIV5_FC_RECORD_SEAT0_ONLY"] = "1"
            env["CIV5_NN_MASK"] = "0"
        elif job.get("vs_m13") and job.get("m13_env"):
            opp_mask = 63 ^ fc_mask
            env["CIV5_NN_MASK"] = str(opp_mask)
            env.update(job["m13_env"])
            for mv in ("CIV5_TACTICAL_NN_MASK", "CIV5_DIPLO_NN_MASK", "CIV5_CIVICS_NN_MASK"):
                env[mv] = str(opp_mask)
        elif job.get("opp_handicap", "HANDICAP_PRINCE") != "HANDICAP_PRINCE":
            env["CIV5_VARIANT_MASK"] = str(fc_mask)
            env["CIV5_NN_OPPONENT_HANDICAP"] = job["opp_handicap"]
            env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = str(int(job.get("opp_handicap_pct", 100)))
        else:
            env["CIV5_NN_MASK"] = "0"

        try:
            proc = subprocess.run(
                cmd,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=int(job.get("timeout", 900)),
                check=False,
            )
            rc = int(proc.returncode)
            out_txt = (proc.stdout or "") + "\n" + (proc.stderr or "")
        except subprocess.TimeoutExpired:
            rc = -9
            out_txt = "TIMEOUT"

        elapsed_s = round(time.monotonic() - t0, 2)
        s_info = parse_summary_csv(sum_csv, seat=seat)
        e_info = parse_events_csv(ev_csv, seat=seat)
        a_info = parse_audit_json(audit_path, stdout_text=out_txt, seat=seat)

        official_ended, winner, victory_type, end_turn = resolve_game_result(s_info, e_info, out_txt)
        official_win = official_ended and (winner == seat)
        time_win = official_win and ("TIME" in victory_type.upper())
        non_time_win = official_win and (not time_win)
        rival_win = official_ended and (winner >= 0) and (winner != seat)
        ss_launched = official_win and (victory_type.upper() == "SPACE")
        sp_info = parse_space_telemetry(
            fct1_path=fct1_path,
            record_fct1=bool(job.get("record_fct1", True)),
            summary_info=s_info,
            events_info=e_info,
            audit_path=audit_path,
            stdout_text=out_txt,
            seat=seat,
            ss_launched=ss_launched,
        )

        snaps = s_info["snapshots"]
        major_civs: Dict[str, str] = {}
        major_leaders: Dict[str, str] = {}
        for _ln in out_txt.splitlines():
            if "[headless] assigned major leader " in _ln:
                _m = re.search(r"slot=(\d+)\s+civ=(\S+)\s+leader=(\S+)", _ln)
                if _m:
                    major_civs[_m.group(1)] = _m.group(2)
                    major_leaders[_m.group(1)] = _m.group(3)
        row: Dict[str, Any] = {
            "checkpoint": job["checkpoint_label"],
            "arm": job["arm"],
            "mode": job["mode"],
            "engine_hash": job["engine_hash"],
            "engine_env": engine_env_applied,
            "db_hash": job["db_hash"],
            "lua_hash": job["lua_hash"],
            "seed": int(job["seed"]),
            "map": job["map"],
            "difficulty": job["difficulty"],
            "seat": seat,
            "seat_civ": major_civs.get(str(seat), ""),
            "seat_leader": major_leaders.get(str(seat), ""),
            "major_civs": major_civs,
            "major_leaders": major_leaders,
            "rc": rc,
            "stderr_tail": (out_txt.strip()[-400:] if rc != 0 else ""),
            "capital_actions": [list(map(int, match.split())) for match in
                                re.findall(r"^\[fc_capital\] ((?:-?\d+ ){8}-?\d+)$", out_txt, re.M)],
            "elapsed_s": elapsed_s,
            "summary_valid": bool(s_info["summary_valid"]),
            "winner": winner,
            "victory_type": victory_type,
            "official_ended": official_ended,
            "official_win": official_win,
            "non_time_win": non_time_win,
            "time_win": time_win,
            "rival_win": rival_win,
            "end_turn": end_turn,
            "cp_leak": int(a_info["cp_leak"]),
            "missing_audit": bool(int(a_info["cp_leak"]) < 0),
            "unhandled": int(a_info["unhandled"]),
            "neural_ownership_pct": float(a_info["neural_ownership_pct"]),
            "trade_telemetry": a_info.get("trade_telemetry"),
            "negotiations": a_info.get("negotiations"),
            "score": int(s_info["score"]),
            "score_rank": int(s_info["score_rank"]),
            "zero_wonder_vts": float(s_info["zero_wonder_vts"]),
            "zero_wonder_vts_rank": int(s_info["zero_wonder_vts_rank"]),
            "snapshots": snaps,
            "t100_cities": snaps["t100"]["cities"],
            "t100_workers": snaps["t100"]["workers"],
            "t200_cities": snaps["t200"]["cities"],
            "t200_sci": snaps["t200"]["sci"],
            "t200_wonders": snaps["t200"]["wonders"],
            "bankrupt_turns": int(s_info["bankrupt_turns"]),
            "first_bankrupt_turn": s_info["first_bankrupt_turn"],
            "min_gpt": float(s_info["min_gpt"]),
            "unhappy_turns": int(s_info["unhappy_turns"]),
            "fct1_recorded": bool(sp_info["fct1_recorded"]),
            "space_telemetry_available": bool(sp_info["space_telemetry_available"]),
            "space_telemetry_source": str(sp_info["space_telemetry_source"]),
            "rocketry_turn": sp_info["rocketry_turn"],
            "apollo_offered": sp_info["apollo_offered"],
            "apollo_picked": sp_info["apollo_picked"],
            "apollo_done_turn": sp_info["apollo_done_turn"],
            "ss_parts_offered": sp_info["ss_parts_offered"],
            "ss_parts_picked": sp_info["ss_parts_picked"],
            "ss_parts_added": sp_info["ss_parts_added"],
            "ss_launched": ss_launched,
            "seat_dows": int(e_info["seat_dows"]),
            "seat_dows_initiated": int(e_info["xray"]["seat_dows_initiated"]),
            "seat_dows_received": e_info["xray"]["seat_dows_received"],
            "seat_dows_source": str(e_info["xray"]["seat_dows_source"]),
            "war_trace": parse_war_trace(sum_csv, ev_csv),
            "xray_events_present": bool(e_info["xray"]["xray_events_present"]),
            "nc_turn": e_info["xray"]["nc_turn"],
            "edu_turn": e_info["xray"]["edu_turn"],
            "sci_theory_turn": e_info["xray"]["sci_theory_turn"],
            "plastics_turn": e_info["xray"]["plastics_turn"],
            "ss_parts_added_events": e_info["xray"]["ss_parts_added_events"],
            "first_expand_turn": e_info["xray"]["first_expand_turn"],
            "gs_born_count": e_info["xray"]["gs_born_count"],
            "units_killed_land": e_info["xray"]["units_killed_land"],
            "units_killed_naval": e_info["xray"]["units_killed_naval"],
            "units_killed_embarked": e_info["xray"]["units_killed_embarked"],
            "units_lost_land": e_info["xray"]["units_lost_land"],
            "units_lost_naval": e_info["xray"]["units_lost_naval"],
            "units_lost_embarked": e_info["xray"]["units_lost_embarked"],
            "combat_kd_ratio": e_info["xray"]["combat_kd_ratio"],
            "major_combat_kills": int(e_info["xray"].get("major_combat_kills", 0) or 0),
            "major_combat_losses": int(e_info["xray"].get("major_combat_losses", 0) or 0),
            "cities_lost": int(e_info["cities_lost"]),
            "cities_captured": int(e_info["cities_captured"]),
            "enemy_capitals_captured": int(e_info.get("enemy_capitals_captured", 0) or 0),
            "cap_lost": seat_lost_capital(s_info, e_info),
            "cap_loss_turn": e_info.get("first_capital_loss_turn"),
        }
        row["loss_cause"] = classify_loss_cause(row)
        row["loss_cause_confidence"] = LOSS_CAUSE_CONFIDENCE_HYPOTHESIS
        return row
    except Exception as exc:
        return {
            "checkpoint": job.get("checkpoint_label", ""),
            "arm": job.get("arm", ""),
            "mode": job.get("mode", ""),
            "engine_hash": job.get("engine_hash", ""),
            "db_hash": job.get("db_hash", ""),
            "lua_hash": job.get("lua_hash", ""),
            "seed": int(job.get("seed", 0)),
            "map": job.get("map", ""),
            "difficulty": job.get("difficulty", ""),
            "seat": seat,
            "rc": -1,
            "error": str(exc),
            "summary_valid": False,
            "cp_leak": -1,
            "missing_audit": True,
            "enemy_capitals_captured": 0,
            "loss_cause": "infra_error",
            "loss_cause_confidence": LOSS_CAUSE_CONFIDENCE_HYPOTHESIS,
        }
    finally:
        if not job.get("keep_artifacts", False):
            shutil.rmtree(gdir, ignore_errors=True)
        else:
            local_db.unlink(missing_ok=True)


# ============================================================================
# Suite Aggregation & `experiments/results.jsonl` Recording
# ============================================================================
def summarize_arm_rows(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Summarize per-difficulty metrics using `stats_ci` clustered CIs + Wilson CIs."""
    by_diff: Dict[str, List[Mapping[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        if r.get("rc", 0) == 0:
            by_diff[str(r.get("difficulty", "unknown"))].append(r)

    summary: Dict[str, Dict[str, Any]] = {}
    for diff, group in sorted(by_diff.items()):
        n = len(group)
        off_w = sum(1 for r in group if r.get("official_win"))
        nt_w = sum(1 for r in group if r.get("non_time_win"))
        tm_w = sum(1 for r in group if r.get("time_win"))
        rv_w = sum(1 for r in group if r.get("rival_win"))
        vts_rk1 = sum(1 for r in group if int(r.get("zero_wonder_vts_rank", 6)) == 1)
        w_lo, w_hi = wilson_ci_95(off_w, n)
        nt_lo, nt_hi = wilson_ci_95(nt_w, n)

        # Clustered bootstrap CI by map seed via stats_ci
        seed_off: Dict[Any, List[float]] = collections.defaultdict(list)
        seed_nt: Dict[Any, List[float]] = collections.defaultdict(list)
        for r in group:
            sid = f"{r.get('seed')}_{r.get('map', '')}"
            seed_off[sid].append(1.0 if r.get("official_win") else 0.0)
            seed_nt[sid].append(1.0 if r.get("non_time_win") else 0.0)
        cb_m, cb_lo, cb_hi, _, _ = clustered_bootstrap_ci(seed_off, n_boot=2000)
        cb_nt_m, cb_nt_lo, cb_nt_hi, _, _ = clustered_bootstrap_ci(seed_nt, n_boot=2000)

        # Canonical stats_ci suite summary (VTS / Score / True Victory)
        suite_view = [
            {
                "seed": r.get("seed"),
                "map": r.get("map"),
                "victory_type": r.get("victory_type"),
                "vts_nn_won": 1.0 if int(r.get("zero_wonder_vts_rank", 6)) == 1 else 0.0,
                "score_nn_won": 1.0 if int(r.get("score_rank", 6)) == 1 else 0.0,
                "true_victory_nn_won": 1.0 if r.get("non_time_win") else 0.0,
                "is_true_victory": bool(
                    r.get("official_ended") and str(r.get("victory_type", "")).upper() not in ("TIME", "CUTOFF", "HARNESS_CUTOFF")
                ),
            }
            for r in group
        ]
        suite_stats = summarize_suite_rows(suite_view, n_boot=1000)

        rocketry_turns = [int(r["rocketry_turn"]) for r in group if r.get("rocketry_turn") is not None]
        apollo_done_turns = [int(r["apollo_done_turn"]) for r in group if r.get("apollo_done_turn") is not None]
        ss_off_vals = [int(r["ss_parts_offered"]) for r in group if r.get("ss_parts_offered") is not None]
        ss_pick_vals = [int(r["ss_parts_picked"]) for r in group if r.get("ss_parts_picked") is not None]
        ss_add_vals = [float(r["ss_parts_added"]) for r in group if r.get("ss_parts_added") is not None]
        ss_launched_cnt = sum(1 for r in group if r.get("ss_launched"))
        space_telem_games = sum(
            1
            for r in group
            if (
                r.get("space_telemetry_available") is True
                or (
                    "space_telemetry_available" not in r
                    and (
                        r.get("rocketry_turn") is not None
                        or r.get("apollo_done_turn") is not None
                        or r.get("ss_parts_offered") is not None
                        or r.get("ss_parts_added") is not None
                    )
                )
            )
        )
        fct1_recorded_games = sum(1 for r in group if r.get("fct1_recorded") is True)
        apollo_done_cnt_raw = sum(1 for r in group if r.get("apollo_done_turn") is not None or _row_is_space_win(r))
        apollo_done_count: Optional[int] = (
            apollo_done_cnt_raw if (space_telem_games > 0 or ss_launched_cnt > 0) else None
        )
        ss_parts_added_mean: Optional[float] = (
            round(statistics.mean(ss_add_vals), 2) if (n > 0 and len(ss_add_vals) == n) else None
        )
        space_wins_cnt = sum(1 for r in group if _row_is_space_win(r))
        t200_surv_cnt = sum(1 for r in group if _row_t200_survived(r))
        cap_surv_cnt = sum(1 for r in group if _row_cap_survived(r))
        space_conv = round(space_wins_cnt / float(apollo_done_cnt_raw), 4) if apollo_done_cnt_raw > 0 else None
        nt_per_t200 = round(nt_w / float(t200_surv_cnt), 4) if t200_surv_cnt > 0 else None

        summary[diff] = {
            "n": n,
            "official_wins": off_w,
            "official_win_pct": round(100.0 * off_w / max(1, n), 1),
            "official_win_wilson_ci95": [round(100.0 * w_lo, 1), round(100.0 * w_hi, 1)],
            "official_win_clustered_ci": format_metric_ci(cb_m, cb_lo, cb_hi, as_pct=True),
            "non_time_wins": nt_w,
            "non_time_win_pct": round(100.0 * nt_w / max(1, n), 1),
            "non_time_wilson_ci95": [round(100.0 * nt_lo, 1), round(100.0 * nt_hi, 1)],
            "non_time_clustered_ci": format_metric_ci(cb_nt_m, cb_nt_lo, cb_nt_hi, as_pct=True),
            "time_wins": tm_w,
            "rival_win_pct": round(100.0 * rv_w / max(1, n), 1),
            "vts_rank1_pct": round(100.0 * vts_rk1 / max(1, n), 1),
            "cap_survival_pct": round(100.0 * cap_surv_cnt / max(1, n), 1),
            "t200_survivors": t200_surv_cnt,
            "space_wins": space_wins_cnt,
            "space_conversion": space_conv,
            "non_time_per_t200_survivor": nt_per_t200,
            "mean_end_turn": round(statistics.mean(float(r.get("end_turn", 0)) for r in group), 1),
            "mean_t100_cities": round(statistics.mean(float(r.get("t100_cities", 0)) for r in group), 2),
            "mean_t100_workers": round(statistics.mean(float(r.get("t100_workers", 0)) for r in group), 2),
            "mean_t200_sci": round(statistics.mean(float(r.get("t200_sci", 0)) for r in group), 1),
            "mean_bankrupt_turns": round(statistics.mean(float(r.get("bankrupt_turns", 0)) for r in group), 2),
            "mean_unhappy_turns": round(statistics.mean(float(r.get("unhappy_turns", 0)) for r in group), 2),
            "enemy_capitals_captured_total": sum(int(r.get("enemy_capitals_captured", 0) or 0) for r in group),
            "mean_enemy_capitals_captured": round(
                statistics.mean(float(r.get("enemy_capitals_captured", 0) or 0) for r in group), 2
            ),
            "space_telemetry_games": space_telem_games,
            "space_telemetry_complete": bool(n > 0 and space_telem_games == n),
            "fct1_recorded_games": fct1_recorded_games,
            "rocketry_count": len(rocketry_turns) if space_telem_games > 0 else None,
            "rocketry_turn_mean": round(statistics.mean(rocketry_turns), 1) if rocketry_turns else None,
            "apollo_done_count": apollo_done_count,
            "apollo_done_turn_mean": round(statistics.mean(apollo_done_turns), 1) if apollo_done_turns else None,
            "ss_parts_offered_total": sum(ss_off_vals) if ss_off_vals else None,
            "ss_parts_picked_total": sum(ss_pick_vals) if ss_pick_vals else None,
            "ss_parts_added_mean": ss_parts_added_mean,
            "ss_launched_count": ss_launched_cnt,
            "total_cp_leak": sum(max(0, audit_leak_count(r)) for r in group),
            "missing_audit_games": sum(1 for r in group if invalid_eval_row(r)),
            "stats_ci_suite": {
                "vts": suite_stats["vts"]["formatted"],
                "score": suite_stats["score"]["formatted"],
                "true_victory": suite_stats["true_victory"]["formatted"],
                "completion_rate": round(100.0 * suite_stats["completion_rate"], 1),
            },
        }
    return summary


def summarize_fishtest_h2h(
    cand_s0_rows: Sequence[Mapping[str, Any]],
    champ_s0_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Paired Seat-0 H2H summary using `stats_ci.paired_delta_bootstrap_ci` + McNemar + Elo."""
    c_by_s = {int(r["seed"]): r for r in cand_s0_rows if r.get("rc", 0) == 0 and r.get("summary_valid", True)}
    h_by_s = {int(r["seed"]): r for r in champ_s0_rows if r.get("rc", 0) == 0 and r.get("summary_valid", True)}
    common = sorted(set(c_by_s.keys()) & set(h_by_s.keys()))

    pair_w = pair_l = pair_d = 0
    seed_champ_win: Dict[int, List[float]] = {}
    seed_cand_win: Dict[int, List[float]] = {}
    for s in common:
        cr, hr = c_by_s[s], h_by_s[s]
        seed_cand_win[s] = [1.0 if cr.get("official_win") else 0.0]
        seed_champ_win[s] = [1.0 if hr.get("official_win") else 0.0]
        c_key = (1 if cr.get("official_win") else 0, -int(cr.get("zero_wonder_vts_rank", 6)))
        h_key = (1 if hr.get("official_win") else 0, -int(hr.get("zero_wonder_vts_rank", 6)))
        if c_key > h_key:
            pair_w += 1
        elif c_key < h_key:
            pair_l += 1
        else:
            pair_d += 1

    p_h2h = (pair_w + 0.5 * pair_d + 0.5) / max(1.0, len(common) + 1.0)
    elo_delta = round(elo_from_winrate(p_h2h), 1)
    paired_ci = paired_delta_bootstrap_ci(seed_champ_win, seed_cand_win, n_boot=3000)
    mcnemar_p = exact_mcnemar_pvalue(pair_w, pair_l)
    w_lo, w_hi = wilson_ci_95(pair_w, max(1, pair_w + pair_l)) if (pair_w + pair_l) > 0 else (0.0, 0.0)
    return {
        "n_pairs": len(common),
        "paired_wld": [pair_w, pair_l, pair_d],
        "decisive_win_wilson_ci95": [round(100.0 * w_lo, 1), round(100.0 * w_hi, 1)],
        "elo_delta": elo_delta,
        "mcnemar_p": round(mcnemar_p, 6),
        "paired_win_ci": paired_ci,
    }


def append_experiment_result(
    results_jsonl: Path,
    *,
    run_id: str,
    run_name: str,
    arch: str,
    arm_summary: Mapping[str, Mapping[str, Any]],
    gate: Mapping[str, Any],
    manifest: Mapping[str, Any],
    card: str = "",
) -> Dict[str, Any]:
    """Append one canonical experiment summary record to `experiments/results.jsonl`."""
    def _wr(diff: str) -> Optional[float]:
        d = arm_summary.get(diff)
        return float(d["official_win_pct"]) if d else None

    fair_wr = _wr("prince")
    king_wr = _wr("king")
    emp_wr = _wr("emperor")
    imm_wr = _wr("immortal")
    deity_wr = _wr("deity")
    fair_elo = round(elo_from_winrate(fair_wr / 100.0), 1) if fair_wr is not None else None

    total_n = sum(int(d.get("n", 0)) for d in arm_summary.values())
    total_nt = sum(int(d.get("non_time_wins", 0)) for d in arm_summary.values())
    non_time_wr = round(100.0 * total_nt / max(1, total_n), 1) if total_n > 0 else None

    verdict = str(gate.get("verdict", "NO-PROMOTE"))
    deity_cert = bool(gate.get("deity_certified", False))
    status = "PROMOTED" if verdict == "PROMOTE" else "EVALUATED"
    if deity_cert:
        status = "DEITY_CERTIFIED"

    parts = [f"mode={manifest.get('mode')} verdict={verdict}"]
    for dname, lbl in (("prince", "FP"), ("king", "King"), ("emperor", "Emp"), ("immortal", "Imm"), ("deity", "Deity")):
        if dname in arm_summary:
            d = arm_summary[dname]
            parts.append(
                f"{lbl}={d['official_win_pct']:.1f}%(NT={d['non_time_win_pct']:.1f}%,bankr={d['mean_bankrupt_turns']:.1f}T)"
            )
    if gate.get("reasons"):
        parts.append("gate=" + ",".join(str(x) for x in gate["reasons"]))

    record: Dict[str, Any] = {
        "id": run_id,
        "name": run_name,
        "arch": arch,
        "brains": 1,
        "fair_wr": fair_wr,
        "fair_elo": fair_elo,
        "king50_wr": None,
        "king100_wr": king_wr,
        "emp50_wr": None,
        "emp100_wr": emp_wr,
        "imm100_wr": imm_wr,
        "deity100_wr": deity_wr,
        "non_time_wr": non_time_wr,
        "verdict": verdict,
        "deity_milestone": str(gate.get("deity_milestone", "NONE")),
        "deity_certified": deity_cert,
        "engine_hash": str(manifest.get("engine_hash", ""))[:16],
        "db_hash": str(manifest.get("db_hash", ""))[:16],
        "settler_keep_rate": None,
        "ms_per_turn_mac": None,
        "spot_cost_usd": None,
        "status": status,
        "summary": " | ".join(parts),
        "card": card,
    }
    results_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(results_jsonl, "a", encoding="utf-8") as fp:
        fp.write(json.dumps(record, separators=(",", ":")) + "\n")
    return record


# ============================================================================
# Autonomous Methodology Discovery Loop: Reward-Quality Audit & Ledger Routing
# ============================================================================
def _canon_map_key(row: Mapping[str, Any]) -> str:
    raw = Path(str(row.get("map") or row.get("map_name") or "")).name.strip().lower()
    if raw.endswith(".lua"):
        raw = raw[:-4]
    return raw or "unknown"


def _row_t200_sci(row: Mapping[str, Any]) -> float:
    val = row.get("t200_sci")
    if val is not None and val != "":
        try:
            return float(val)
        except (TypeError, ValueError):
            pass
    snaps = row.get("snapshots") if isinstance(row.get("snapshots"), Mapping) else {}
    t200 = snaps.get("t200") if isinstance(snaps.get("t200"), Mapping) else {}
    raw = t200.get("sci", 0.0)
    try:
        return float(raw or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _row_combat_kills_losses(row: Mapping[str, Any]) -> Optional[Tuple[float, float]]:
    """Extract raw `(kills, losses)` counts preferring major-civ non-barbarian combat totals (includes Air)."""
    if row.get("major_combat_kills") is not None or row.get("major_combat_losses") is not None:
        k_tot = float(row.get("major_combat_kills") or 0)
        l_tot = float(row.get("major_combat_losses") or 0)
        return (k_tot, l_tot)
    kill_keys = ("units_killed_land", "units_killed_naval", "units_killed_embarked")
    loss_keys = ("units_lost_land", "units_lost_naval", "units_lost_embarked")
    if any(row.get(k) is not None for k in (*kill_keys, *loss_keys)):
        k_tot = sum(float(row.get(k) or 0) for k in kill_keys)
        l_tot = sum(float(row.get(k) or 0) for k in loss_keys)
        return (k_tot, l_tot)
    return None


def _row_combat_kd_ratio(row: Mapping[str, Any]) -> Optional[float]:
    raw = row.get("combat_kd_ratio")
    if raw is not None and raw != "":
        try:
            fv = float(raw)
            if math.isfinite(fv):
                return fv
        except (TypeError, ValueError):
            pass
    kill_keys = ("units_killed_land", "units_killed_naval", "units_killed_embarked")
    loss_keys = ("units_lost_land", "units_lost_naval", "units_lost_embarked")
    if any(row.get(k) is not None for k in (*kill_keys, *loss_keys)):
        k_tot = sum(float(row.get(k) or 0) for k in kill_keys)
        l_tot = sum(float(row.get(k) or 0) for k in loss_keys)
        if k_tot > 0.0 or l_tot > 0.0:
            return (k_tot / l_tot) if l_tot > 0.0 else k_tot
    if row.get("major_combat_kills") is not None or row.get("major_combat_losses") is not None:
        k_tot = float(row.get("major_combat_kills") or 0)
        l_tot = float(row.get("major_combat_losses") or 0)
        if k_tot > 0.0 or l_tot > 0.0:
            return (k_tot / l_tot) if l_tot > 0.0 else k_tot
    return None


def _row_kd_net(row: Mapping[str, Any]) -> float:
    for key in ("kd_net", "major_combat_kd_net"):
        raw = row.get(key)
        if raw is not None and raw != "":
            try:
                return float(raw)
            except (TypeError, ValueError):
                pass
    if row.get("major_combat_kills") is not None or row.get("major_combat_losses") is not None:
        return float(row.get("major_combat_kills") or 0) - float(row.get("major_combat_losses") or 0)
    for key in ("major_combat_kd_by_turn", "combat_kd_by_turn"):
        kd_map = row.get(key)
        if isinstance(kd_map, Mapping):
            return float(sum(float(v or 0) for v in kd_map.values()))
    kill_keys = ("units_killed_land", "units_killed_naval", "units_killed_embarked")
    loss_keys = ("units_lost_land", "units_lost_naval", "units_lost_embarked")
    if any(row.get(k) is not None for k in (*kill_keys, *loss_keys)):
        k_tot = sum(float(row.get(k) or 0) for k in kill_keys)
        l_tot = sum(float(row.get(k) or 0) for k in loss_keys)
        return k_tot - l_tot
    return 0.0


def _row_episode_proxy_score(row: Mapping[str, Any], *, exclude_capital: bool = False) -> float:
    """Use finite supplied scores as-is. Only the fallback can remove known label terms."""
    for key in ("shaping_score", "episode_proxy_score", "proxy_score", "shaping_total"):
        raw = row.get(key)
        if raw is not None and raw != "":
            try:
                fv = float(raw)
                if math.isfinite(fv):
                    return fv
            except (TypeError, ValueError, OverflowError):
                pass
    end_t = float(row.get("end_turn", 0) or 0)
    # When ranking against survival, count all city losses identically.
    # Discounting one loss only on captured capitals reveals the label.
    cap_lost = not exclude_capital and not _row_cap_survived(row)
    t200_sci = _row_t200_sci(row)
    bkr = float(row.get("bankrupt_turns", 0) or 0)
    unh = float(row.get("unhappy_turns", 0) or 0)
    apollo_done = (row.get("apollo_done_turn") is not None) or bool(row.get("apollo_done", False))
    ss_added = float(row.get("ss_parts_added", 0) or 0)
    cities_cap = float(row.get("cities_captured", 0) or 0)
    cities_lost = float(row.get("cities_lost", 0) or 0)
    kd_net = _row_kd_net(row)
    vts = float(row.get("zero_wonder_vts", 0.0) or 0.0)

    surv_pos = 0.006 * min(max(0.0, end_t), 250.0) + (0.0 if exclude_capital or cap_lost else 0.55)
    sci_pos = min(1.20, max(0.0, t200_sci) / 280.0)
    emp_pos = min(0.45, 0.15 * max(0.0, cities_cap)) + 0.50 * max(0.0, min(1.0, vts))
    space_pos = (0.30 if apollo_done else 0.0) + min(0.90, 0.15 * max(0.0, ss_added))
    kd_pos = max(-0.10, min(0.10, 0.0025 * kd_net))
    bkr_pen = (
        -min(0.35, 0.005 * max(0.0, bkr))
        - 0.70 * min(1.0, max(0.0, (bkr - 25.0) / 100.0))
        - 0.45 * min(1.0, max(0.0, (bkr - 125.0) / 75.0))
    )
    unh_pen = -min(0.25, 0.003 * max(0.0, unh))
    cap_pen = -1.20 if cap_lost else 0.0
    city_pen = -min(0.16, 0.04 * max(0.0, cities_lost - (1.0 if cap_lost else 0.0)))
    return round(0.30 * (surv_pos + sci_pos + emp_pos + space_pos + bkr_pen + unh_pen + cap_pen) + kd_pos + city_pen, 6)


def _mann_whitney_auc(scores: Sequence[float], labels: Sequence[bool]) -> Optional[float]:
    """Exact Mann-Whitney U rank AUC with mid-rank tie handling; returns None if only one class exists."""
    pairs = [(float(s), bool(y)) for s, y in zip(scores, labels) if math.isfinite(float(s))]
    n_pos = sum(1 for _, y in pairs if y)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    pairs.sort(key=lambda item: item[0])
    rank_sum_pos = 0.0
    i = 0
    total = len(pairs)
    while i < total:
        j = i + 1
        while j < total and pairs[j][0] == pairs[i][0]:
            j += 1
        # 1-based mid-rank for tied slice [i, j)
        mid_rank = 0.5 * ((i + 1) + j)
        pos_in_tie = sum(1 for k in range(i, j) if pairs[k][1])
        rank_sum_pos += mid_rank * float(pos_in_tie)
        i = j
    u_pos = rank_sum_pos - (float(n_pos) * float(n_pos + 1) / 2.0)
    return round(u_pos / float(n_pos * n_neg), 4)


def _extract_ledger_win_rate_pct(entry: Mapping[str, Any]) -> Optional[float]:
    for key in ("primary_win_rate_pct", "official_win_pct", "win_rate_pct"):
        val = entry.get(key)
        if val is not None and val != "":
            try:
                return float(val)
            except (TypeError, ValueError):
                pass
    for key in ("primary_win_rate", "official_win_rate", "win_rate"):
        val = entry.get(key)
        if val is not None and val != "":
            try:
                fv = float(val)
                return fv * 100.0 if fv <= 1.0 else fv
            except (TypeError, ValueError):
                pass
    wins = entry.get("official_wins")
    total = entry.get("total_games", entry.get("n_games"))
    if wins is not None and total is not None:
        try:
            n_val = int(total)
            if n_val > 0:
                return 100.0 * float(wins) / float(n_val)
        except (TypeError, ValueError):
            pass
    return None


def _extract_ledger_delta_pp(entry: Mapping[str, Any]) -> Optional[float]:
    for key in ("win_rate_delta_pp", "primary_win_rate_delta_pp", "delta_pp"):
        val = entry.get(key)
        if val is not None and val != "":
            try:
                return float(val)
            except (TypeError, ValueError):
                pass
    return None


def _extract_ledger_bankrupt_mean(entry: Mapping[str, Any]) -> Optional[float]:
    for key in ("mean_bankrupt_turns", "bankrupt_turns_mean"):
        val = entry.get(key)
        if val is not None and val != "":
            try:
                return float(val)
            except (TypeError, ValueError):
                pass
    return None


def load_experiment_ledger(ledger_path: Path) -> List[Dict[str, Any]]:
    """Load structured wave records from `runs/EXPERIMENT_LEDGER.jsonl` (returns `[]` if missing)."""
    p = Path(ledger_path)
    if not p.is_file():
        return []
    out: List[Dict[str, Any]] = []
    with open(p, "r", encoding="utf-8", errors="replace") as fp:
        for line in fp:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except Exception:
                continue
            if isinstance(obj, dict):
                out.append(obj)
    return out


def append_experiment_ledger(ledger_path: Path, entry: Mapping[str, Any]) -> None:
    """Atomically append one compact JSONL record to `runs/EXPERIMENT_LEDGER.jsonl`."""
    p = Path(ledger_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dict(entry), separators=(",", ":"), sort_keys=True) + "\n"
    try:
        import fcntl  # type: ignore[import-not-found]
    except Exception:
        fcntl = None  # type: ignore[assignment]
    with open(p, "a", encoding="utf-8") as fp:
        if fcntl is not None:
            fcntl.flock(fp.fileno(), fcntl.LOCK_EX)
        try:
            fp.write(line)
            fp.flush()
            os.fsync(fp.fileno())
        finally:
            if fcntl is not None:
                fcntl.flock(fp.fileno(), fcntl.LOCK_UN)


def compute_reward_quality_and_routing(
    rows: Sequence[Mapping[str, Any]],
    ledger_history: Optional[Sequence[Mapping[str, Any]]] = None,
    *,
    circuit_breaker_tripped: bool = False,
) -> Dict[str, Any]:
    """Compute post-wave reward quality, anomaly audit triggers, and automatic bottleneck routing.

    Pure stdlib helper operating directly on `eval_games.jsonl` rows and optional prior
    `runs/EXPERIMENT_LEDGER.jsonl` history.
    """
    all_rows = list(rows or ())

    def _is_invalid_eval_row(r: Mapping[str, Any]) -> bool:
        return (
            int(r.get("rc", 0) or 0) != 0
            or r.get("summary_valid") is False
            or str(r.get("loss_cause", "")).strip().lower() == "infra_error"
            or bool(r.get("missing_audit", False))
            or audit_leak_count(r) != 0
        )

    valid = [r for r in all_rows if not _is_invalid_eval_row(r)]
    n = len(valid)
    hist = []
    scoped_history = False
    if ledger_history:
        # Only the controller has the ledger. Workers receive fc_eval.py alone.
        from fc_lab_memory import is_recovery_shard
        hist = [entry for entry in ledger_history if not is_recovery_shard(entry)]

        # An adjacent receipt can be a different difficulty in a concurrent
        # fleet. Preserve legacy all-unlabelled histories, but never mix them
        # into a labelled series. Compare a ladder only with the same ladder.
        def difficulties(entry: Mapping[str, Any]) -> frozenset[str]:
            raw = entry.get("difficulties") or entry.get("difficulty") or ()
            if isinstance(raw, str):
                raw = raw.split(",")
            return frozenset(str(d).strip().lower() for d in raw if d and str(d).strip())

        current = {d for row in all_rows for d in difficulties(row)}
        if current and any(difficulties(entry) for entry in hist):
            scoped_history = True
            hist = [entry for entry in hist if difficulties(entry) == current]
        elif current:
            # Legacy fleet receipts use primary_win_rate_pct. A free-form
            # experiment note with win_rate_pct has no identifiable cohort.
            hist = [entry for entry in hist if "primary_win_rate_pct" in entry]

    infra_error_count = len(all_rows) - len(valid)

    kd_all: List[float] = []
    kd_pangaea: List[float] = []
    pooled_kills_all = 0.0
    pooled_losses_all = 0.0
    has_raw_kd_all = False
    pooled_kills_pangaea = 0.0
    pooled_losses_pangaea = 0.0
    has_raw_kd_pangaea = False
    map_total: Dict[str, int] = collections.Counter()
    map_cap_lost: Dict[str, int] = collections.Counter()

    cap_lost_count = 0
    apollo_count = 0
    apollo_missing_parts = 0
    ss_parts_offered = 0
    ss_parts_picked = 0
    ss_parts_added = 0
    saturated_count = 0
    official_wins = 0
    bankrupt_vals: List[float] = []

    proxy_scores: List[float] = []
    proxy_scores_non_circular: List[float] = []
    win_labels: List[bool] = []
    surv_labels: List[bool] = []

    for r in valid:
        mkey = _canon_map_key(r)
        map_total[mkey] += 1
        survived = _row_cap_survived(r)
        if not survived:
            cap_lost_count += 1
            map_cap_lost[mkey] += 1

        kl = _row_combat_kills_losses(r)
        if kl is not None:
            k_i, l_i = kl
            if k_i > 0.0 or l_i > 0.0:
                has_raw_kd_all = True
                pooled_kills_all += k_i
                pooled_losses_all += l_i
                if mkey == "pangaea":
                    has_raw_kd_pangaea = True
                    pooled_kills_pangaea += k_i
                    pooled_losses_pangaea += l_i
        kd_val = _row_combat_kd_ratio(r)
        if kd_val is not None:
            kd_all.append(kd_val)
            if mkey == "pangaea":
                kd_pangaea.append(kd_val)

        if r.get("apollo_done_turn") is not None or bool(r.get("apollo_done", False)) or _row_is_space_win(r):
            apollo_count += 1
            # An event-only trace can confirm Apollo without observing any
            # part counts. Keep the full denominator and withhold the rate.
            apollo_missing_parts += int(r.get("ss_parts_added") is None)
        ss_parts_offered += int(r.get("ss_parts_offered", 0) or 0)
        ss_parts_picked += int(r.get("ss_parts_picked", 0) or 0)
        ss_parts_added += int(r.get("ss_parts_added", 0) or 0)

        bkr = float(r.get("bankrupt_turns", 0) or 0)
        bankrupt_vals.append(bkr)
        t200_sci = _row_t200_sci(r)
        kd_net = _row_kd_net(r)
        # Match actual R6 shaping caps: |kd_net|>=40, bkr>=200 (125+75 tail), t200_sci>=850 (300+550 two-tier)
        if abs(kd_net) >= 40.0 or bkr >= 200.0 or t200_sci >= 850.0:
            saturated_count += 1

        won = bool(r.get("official_win", False))
        if won:
            official_wins += 1

        proxy_scores.append(_row_episode_proxy_score(r))
        proxy_scores_non_circular.append(_row_episode_proxy_score(r, exclude_capital=True))
        win_labels.append(won)
        surv_labels.append(survived)

    combat_kd_mean = (
        round(pooled_kills_all / max(1.0, pooled_losses_all), 4)
        if has_raw_kd_all
        else (round(statistics.mean(kd_all), 4) if kd_all else None)
    )
    combat_kd_pangaea = (
        round(pooled_kills_pangaea / max(1.0, pooled_losses_pangaea), 4)
        if has_raw_kd_pangaea
        else (round(statistics.mean(kd_pangaea), 4) if kd_pangaea else None)
    )
    cap_lost_frac = round(float(cap_lost_count) / float(n), 4) if n > 0 else 0.0
    cap_lost_by_map = {
        mk: round(float(map_cap_lost[mk]) / float(cnt), 4)
        for mk, cnt in sorted(map_total.items())
        if cnt > 0
    }
    pangaea_cap_lost_frac = cap_lost_by_map.get("pangaea")
    ss_add_per_apollo = (
        round(ss_parts_added / apollo_count, 4) if apollo_count and not apollo_missing_parts else None
    )
    shaping_cap_saturation_frac = round(float(saturated_count) / float(n), 4) if n > 0 else 0.0
    shaping_vs_outcome_auc = _mann_whitney_auc(proxy_scores, win_labels)
    shaping_vs_survival_auc = _mann_whitney_auc(proxy_scores, surv_labels)
    shaping_vs_survival_non_circular_auc = _mann_whitney_auc(proxy_scores_non_circular, surv_labels)

    primary_win_rate_pct = round(100.0 * float(official_wins) / float(n), 2) if n > 0 else 0.0
    mean_bankrupt_turns = round(statistics.mean(bankrupt_vals), 2) if bankrupt_vals else 0.0

    # Compute wave-to-wave delta & 2-consecutive-flat-waves check (< +5pp lift)
    hist_wrs = [wr for wr in (_extract_ledger_win_rate_pct(e) for e in hist) if wr is not None]
    win_rate_delta_pp: Optional[float] = (
        round(primary_win_rate_pct - hist_wrs[-1], 2) if (n > 0 and hist_wrs) else None
    )

    two_flat_waves = False
    if n > 0 and len(hist_wrs) >= 2:
        prev_delta = hist_wrs[-1] - hist_wrs[-2]
        curr_delta = primary_win_rate_pct - hist_wrs[-1]
        if prev_delta < 5.0 - 1e-9 and curr_delta < 5.0 - 1e-9:
            two_flat_waves = True
    # Old stored deltas have no predecessor identity and can cross difficulties.
    elif not scoped_history and n > 0 and len(hist) >= 1 and win_rate_delta_pp is not None:
        prev_explicit = _extract_ledger_delta_pp(hist[-1])
        if prev_explicit is not None and prev_explicit < 5.0 - 1e-9 and win_rate_delta_pp < 5.0 - 1e-9:
            two_flat_waves = True
    elif not scoped_history and len(hist) >= 2:
        last_two_explicit = [_extract_ledger_delta_pp(e) for e in hist[-2:]]
        if all(d is not None and d < 5.0 - 1e-9 for d in last_two_explicit):
            if win_rate_delta_pp is None or win_rate_delta_pp < 5.0 - 1e-9:
                two_flat_waves = True

    triggered_audits: List[str] = []

    # 5 Behavioral Anomaly Triggers (Playbook §5.3)
    if len(cap_lost_by_map) >= 2 and max(cap_lost_by_map.values()) >= 0.75 and min(cap_lost_by_map.values()) <= 0.50:
        triggered_audits.append("map_specific_collapse")
    if apollo_missing_parts:
        triggered_audits.append("incomplete_space_telemetry")
    elif ss_parts_picked >= 6 and ss_parts_added == 0:
        triggered_audits.append("funnel_cliff")
    hist_bkrs = [b for b in (_extract_ledger_bankrupt_mean(e) for e in hist) if b is not None]
    if n > 0 and hist_bkrs:
        if (mean_bankrupt_turns - hist_bkrs[-1]) >= 15.0:
            triggered_audits.append("economy_drift")
        elif len(hist_bkrs) >= 2 and hist_bkrs[-2] < hist_bkrs[-1] < mean_bankrupt_turns and (mean_bankrupt_turns - hist_bkrs[-2]) >= 10.0:
            triggered_audits.append("economy_drift")
    if n > 0 and official_wins == 0:
        trailing_zero = 0
        for e in reversed(hist):
            ewr = _extract_ledger_win_rate_pct(e)
            if ewr is not None and ewr <= 0.0:
                trailing_zero += 1
            else:
                break
        if (1 + trailing_zero) >= 4:
            triggered_audits.append("zero_win_streak")
    if infra_error_count > 0:
        triggered_audits.append("infra_friction")

    # 3 Methodology & Reward-Quality Audit Triggers (Playbook §5.4)
    if shaping_cap_saturation_frac > 0.25:
        triggered_audits.append("shaping_cap_saturation")
    if (shaping_vs_outcome_auc is not None and shaping_vs_outcome_auc < 0.65) or (
        shaping_vs_survival_auc is not None and shaping_vs_survival_auc < 0.65
    ):
        triggered_audits.append("low_shaping_auc")
    if two_flat_waves:
        triggered_audits.append("two_flat_waves")
    if circuit_breaker_tripped:
        triggered_audits.append("circuit_breaker_tripped")

    # Automatic Post-Wave Bottleneck Routing (Playbook §5.5)
    if n == 0 and infra_error_count > 0:
        recommended_track = "infra_debug"
    elif any(
        flag in triggered_audits
        for flag in ("shaping_cap_saturation", "low_shaping_auc", "two_flat_waves", "circuit_breaker_tripped")
    ):
        recommended_track = "methodology_research_audit"
    elif (
        "map_specific_collapse" in triggered_audits
        or (combat_kd_mean is not None and combat_kd_mean < 0.60)
        or (pangaea_cap_lost_frac is not None and pangaea_cap_lost_frac >= 0.75)
    ):
        recommended_track = "tactical_combat"
    elif apollo_missing_parts:
        recommended_track = "methodology_research_audit"
    elif "funnel_cliff" in triggered_audits or (apollo_count > 0 and ss_parts_added / apollo_count < 0.50):
        recommended_track = "endgame_conversion"
    elif triggered_audits:
        # Playbook §5.3 blocks scaling even when aggregate metrics look healthy.
        recommended_track = "infra_debug" if infra_error_count else "methodology_research_audit"
    else:
        recommended_track = "scale_up"

    return {
        "n_games": n,
        "official_wins": official_wins,
        "primary_win_rate_pct": primary_win_rate_pct,
        "win_rate_delta_pp": win_rate_delta_pp,
        "mean_bankrupt_turns": mean_bankrupt_turns,
        "combat_kd_mean": combat_kd_mean,
        "combat_kd_pangaea": combat_kd_pangaea,
        "cap_lost_frac": cap_lost_frac,
        "cap_lost_by_map": cap_lost_by_map,
        "pangaea_cap_lost_frac": pangaea_cap_lost_frac,
        "apollo_count": apollo_count,
        "ss_parts_offered": ss_parts_offered,
        "ss_parts_picked": ss_parts_picked,
        "apollo_missing_parts": apollo_missing_parts,
        "ss_parts_added": None if apollo_missing_parts else ss_parts_added,
        "ss_add_per_apollo": ss_add_per_apollo,
        "shaping_cap_saturation_frac": shaping_cap_saturation_frac,
        "shaping_vs_outcome_auc": shaping_vs_outcome_auc,
        "shaping_vs_survival_auc": shaping_vs_survival_auc,
        "shaping_vs_survival_non_circular_auc": shaping_vs_survival_non_circular_auc,
        "triggered_audits": triggered_audits,
        "recommended_track": recommended_track,
    }


# ============================================================================
# CLI
# ============================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Unified Canonical Full-Control Evaluator, Failure-Mode Clusterer & Promotion Gate"
    )
    ap.add_argument(
        "--mode",
        choices=("sealed", "fishtest", "gpu_transfer"),
        default="sealed",
        help="Evaluation mode: sealed (360T genuine endings), fishtest (paired H2H + gate), or gpu_transfer (.pt/.cvfc -> real BNW)",
    )
    ap.add_argument("--binary", default="/home/guido/civ5-work/bin/civ5-headless-fc-pure-avx2")
    ap.add_argument("--db-path", default="/home/guido/civ5-work/data/equal.db")
    ap.add_argument("--lua-root", default="/home/guido/civ5-work/data/lua")
    ap.add_argument("--m13-dir", default="/home/guido/civ5-work/fc_code/weights/milestones/m13_w2_ctrl_emp8")
    ap.add_argument("--checkpoint", default="", help="Challenger / target checkpoint (.cvfc or .pt)")
    ap.add_argument("--champion", default="", help="Optional Champion baseline checkpoint (.cvfc or .pt) for paired Promotion Gate / Fishtest")
    ap.add_argument("--tag", default="challenger", help="Run identifier / tag")
    ap.add_argument("--arch", default="PureCivFormer Deep-128", help="Architecture label for experiments/results.jsonl")
    ap.add_argument(
        "--difficulties",
        default="prince,king,emperor,immortal,deity",
        help="Comma-separated difficulties (prince,king,emperor,immortal,deity,vs_m13; legacy FP/EMP/IMM also accepted)",
    )
    ap.add_argument("--maps", default=",".join(MAPS_DEFAULT), help="Comma-separated map scripts")
    ap.add_argument("--seats", default="0", help="Comma-separated seats for FC agent (e.g. '0' or '0,1')")
    ap.add_argument("--mirror-seats", action="store_true", help="Evaluate mirrored seats (0 and 1) per seed")
    ap.add_argument("--seed-start", type=int, default=720001)
    ap.add_argument(
        "--global-seed-start",
        type=int,
        default=None,
        help="Global seed_start of the full eval panel so sharded runs preserve exact (seed, map) rotation (default: --seed-start)",
    )
    ap.add_argument("--n-seeds", type=int, default=18)
    ap.add_argument("--turns", type=int, default=360)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--feat-schema", type=int, default=2)
    ap.add_argument("--workers", type=int, default=72)
    ap.add_argument("--timeout", "--game-timeout", dest="timeout", type=int, default=900)
    ap.add_argument("--work-dir", default="/tmp/fc_eval_work")
    ap.add_argument("--out-dir", default="", help="Output directory for eval_games.jsonl & eval_summary.json")
    ap.add_argument("--no-record-fct1", action="store_true", help="Disable .fct1 recording (faster, omits Rocketry/Apollo/SS candidate funnel)")
    ap.add_argument("--shard-only", action="store_true", help="Write eval_games.jsonl only and skip local stats_ci summary (zero-numpy remote shard mode)")
    ap.add_argument("--skip-h2h", action="store_true", help="Skip 6-seat H2H mirror games in fishtest mode (used by Stage 2 of 2-stage futility eval)")
    ap.add_argument("--keep-artifacts", action="store_true", help="Retain per-game CSV/audit/fct1 directories")
    ap.add_argument("--sealed", action="store_true", help="Explicitly confirm touching sealed seeds 900001..900036")
    # Promotion gate options
    ap.add_argument("--gate-metric", choices=("non_time_win", "official_win"), default="non_time_win")
    ap.add_argument("--target-difficulty", default="", help="Optional difficulty to filter the primary paired CI gate")
    ap.add_argument("--min-paired-games", type=int, default=DEFAULT_MIN_PAIRED_GAMES, help="Minimum paired games required before PROMOTE (default 18; canonical fleet promotion uses >=100)")
    ap.add_argument("--min-net-wins", type=int, default=DEFAULT_MIN_NET_WINS, help="Minimum net additional wins (n01 - n10) required before PROMOTE (default 2)")
    ap.add_argument("--max-mcnemar-p", type=float, default=0.05, help="Maximum two-sided exact McNemar p-value required before PROMOTE (default 0.05)")
    ap.add_argument(
        "--max-fair-drop-pp",
        type=float,
        default=None,
        help="Max allowed Fair Prince win-rate drop in pp (default: 5.0pp, or 10.0pp at N<=18 under --dev-ladder)",
    )
    ap.add_argument("--max-bankrupt-delta-turns", type=float, default=15.0)
    ap.add_argument(
        "--dev-ladder",
        action="store_true",
        default=False,
        help="Enable dev-ladder promotion mode (uses official_win when champion non_time_win < 10%% and 10pp Prince guard at N<=18)",
    )
    ap.add_argument("--strict-zero-leak", action="store_true", help="Exit non-zero if any game has cp_leak != 0")
    ap.add_argument(
        "--paired-batch-futility",
        action="store_true",
        default=False,
        help="Run paired-seed batches and stop early only when promotion is mathematically impossible",
    )
    ap.add_argument("--paired-batch-size", type=int, default=6, help="Seeds per paired batch when --paired-batch-futility is enabled")
    # Counterfactual replay verification mode
    ap.add_argument(
        "--counterfactual-compare",
        nargs=2,
        metavar=("BASELINE_JSONL", "INTERVENTION_JSONL"),
        default=None,
        help="Offline counterfactual verification comparing paired seeds from baseline vs intervention eval_games.jsonl",
    )
    ap.add_argument(
        "--target-cause",
        default="",
        help="Target loss_cause to verify with --counterfactual-compare (defaults to most frequent non-win baseline cause)",
    )
    ap.add_argument(
        "--counterfactual-metric",
        choices=("official_win", "non_time_win"),
        default="official_win",
        help="Win metric used by --counterfactual-compare",
    )
    # GPU transfer options
    ap.add_argument("--gpu-win-rate", type=float, default=None, help="Reported NativeCivRLGPUEnv win rate in [0, 1] for transfer-gap logging")
    ap.add_argument("--gpu-non-time-win-rate", type=float, default=None, help="Reported NativeCivRLGPUEnv non-Time win rate in [0, 1]")
    ap.add_argument("--gpu-metrics-json", default="", help="Optional JSON file with gpu_win_rate / gpu_non_time_win_rate")
    # Experiment log recording
    ap.add_argument("--record-result", action="store_true", help="Append run summary to experiments/results.jsonl")
    ap.add_argument("--results-jsonl", default=str(REPO_ROOT / "experiments" / "results.jsonl"))
    ap.add_argument("--card", default="", help="Optional markdown card path for results.jsonl")
    return ap


def assign_map_for_seed(seed: int, maps: Sequence[str], global_seed_start: int) -> str:
    """Deterministically assign map script from global seed offset `(seed - global_seed_start) % len(maps)`."""
    if not maps:
        raise ValueError("maps must be non-empty")
    return str(maps[(int(seed) - int(global_seed_start)) % len(maps)])


def _load_jsonl_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fp:
        for line in fp:
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    # Offline counterfactual verification mode (no civ5-headless execution needed)
    if args.counterfactual_compare:
        base_path = Path(args.counterfactual_compare[0])
        intv_path = Path(args.counterfactual_compare[1])
        base_rows = _load_jsonl_rows(base_path)
        intv_rows = _load_jsonl_rows(intv_path)
        target_cause = str(args.target_cause or "").strip().lower()
        if not target_cause:
            cause_counts = collections.Counter(
                str(r.get("loss_cause") or classify_loss_cause(r)).strip().lower()
                for r in base_rows
                if r.get("rc", 0) == 0
            )
            cause_counts.pop("win", None)
            if not cause_counts:
                raise SystemExit("No non-win loss causes found in baseline JSONL; pass --target-cause explicitly.")
            target_cause = cause_counts.most_common(1)[0][0]
        report = verify_loss_cause_counterfactual(
            base_rows,
            intv_rows,
            target_cause,
            metric=args.counterfactual_metric,
        )
        if args.out_dir:
            out_dir_cf = Path(args.out_dir)
            out_dir_cf.mkdir(parents=True, exist_ok=True)
            (out_dir_cf / "counterfactual_report.json").write_text(
                json.dumps(report, indent=2), encoding="utf-8"
            )
        print(
            f"=== COUNTERFACTUAL VERIFICATION === target_cause={report['target_cause']} "
            f"status={report['status']} flipped={report['n_flipped_to_win']}/{report['n_target_pairs']} "
            f"({report['outcome_flip_rate_pct']:.1f}%) mcnemar_p={report['mcnemar_p']:.6f}"
        )
        print(json.dumps(report, indent=2))
        return 0

    if not args.checkpoint or not args.out_dir:
        ap.error("--checkpoint and --out-dir are required unless --counterfactual-compare is specified")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    export_dir = out_dir / "exported_cvfc"

    # Guard sealed seeds 900001..900036 unless --sealed is explicitly passed
    seeds = list(range(int(args.seed_start), int(args.seed_start) + int(args.n_seeds)))
    global_seed_start = (
        int(args.seed_start) if getattr(args, "global_seed_start", None) is None else int(args.global_seed_start)
    )
    if any(900001 <= s <= 900036 for s in seeds) and not args.sealed:
        raise SystemExit("REFUSING to touch sealed seeds 900001..900036 without --sealed!")

    diffs = [normalize_difficulty(d) for d in args.difficulties.split(",") if d.strip()]
    maps = [m.strip() for m in args.maps.split(",") if m.strip()] or list(MAPS_DEFAULT)
    seats = [0, 1] if args.mirror_seats else [int(x.strip()) for x in args.seats.split(",") if x.strip()]

    # Resolve & verify .cvfc v1 checkpoints (auto-exporting .pt if needed)
    cand_cvfc, cand_export = ensure_cvfc_v1(Path(args.checkpoint), export_dir)
    champ_cvfc: Optional[Path] = None
    champ_export: Optional[Dict[str, Any]] = None
    if args.champion:
        champ_cvfc, champ_export = ensure_cvfc_v1(Path(args.champion), export_dir)
    elif args.mode == "fishtest":
        raise SystemExit("--mode fishtest requires --champion <checkpoint>!")

    # Pin binary, DB, and Lua tree SHA256 hashes
    bin_path = Path(args.binary)
    db_path = Path(args.db_path)
    lua_root = Path(args.lua_root)
    engine_hash = sha256_file(bin_path)
    db_hash = sha256_file(db_path)
    lua_hash = sha256_tree(lua_root)
    lua_flags = _discover_lua_flags(lua_root)
    m13_env = _discover_m13_env(Path(args.m13_dir) if args.m13_dir else None)

    manifest = {
        "mode": args.mode,
        "tag": args.tag,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": str(args.checkpoint),
        "checkpoint_cvfc": str(cand_cvfc),
        "checkpoint_export": cand_export,
        "champion": str(args.champion) if args.champion else None,
        "champion_cvfc": str(champ_cvfc) if champ_cvfc else None,
        "champion_export": champ_export,
        "binary": str(bin_path),
        "engine_hash": engine_hash,
        "db_path": str(db_path),
        "db_hash": db_hash,
        "lua_root": str(lua_root),
        "lua_hash": lua_hash,
        "difficulties": diffs,
        "maps": maps,
        "seats": seats,
        "seed_start": int(args.seed_start),
        "global_seed_start": int(global_seed_start),
        "n_seeds": int(args.n_seeds),
        "turns": int(args.turns),
        "temp": float(args.temp),
        "sealed_confirmed": bool(args.sealed),
        "dev_ladder": bool(args.dev_ladder),
        "record_fct1": (not args.no_record_fct1),
    }

    jobs: List[Dict[str, Any]] = []
    base_job = {
        "mode": args.mode,
        "binary": str(bin_path),
        "db_path": str(db_path),
        "lua_flags": lua_flags,
        "m13_env": m13_env,
        "turns": int(args.turns),
        "temp": float(args.temp),
        "feat_schema": int(args.feat_schema),
        "timeout": int(args.timeout),
        "work_dir": str(args.work_dir),
        "record_fct1": (not args.no_record_fct1),
        "keep_artifacts": bool(args.keep_artifacts),
        "engine_hash": engine_hash,
        "db_hash": db_hash,
        "lua_hash": lua_hash,
    }

    if args.mode == "fishtest":
        assert champ_cvfc is not None
        for s in seeds:
            mp = assign_map_for_seed(s, maps, global_seed_start)
            if not getattr(args, "skip_h2h", False):
                # Paired H2H mirrors (6-seat Prince symmetric FFA: Seat 0 vs 5x rival)
                jobs.append({
                    **base_job,
                    "arm": "h2h_challenger",
                    "checkpoint_label": args.tag,
                    "weights": str(cand_cvfc),
                    "opp_weights": str(champ_cvfc),
                    "fc_mask": 63,
                    "seat": 0,
                    "difficulty": "h2h",
                    "opp_handicap": "HANDICAP_PRINCE",
                    "opp_handicap_pct": 100,
                    "vs_m13": False,
                    "seed": s,
                    "map": mp,
                })
                jobs.append({
                    **base_job,
                    "arm": "h2h_champion",
                    "checkpoint_label": "champion",
                    "weights": str(champ_cvfc),
                    "opp_weights": str(cand_cvfc),
                    "fc_mask": 63,
                    "seat": 0,
                    "difficulty": "h2h",
                    "opp_handicap": "HANDICAP_PRINCE",
                    "opp_handicap_pct": 100,
                    "vs_m13": False,
                    "seed": s,
                    "map": mp,
                })
            # Paired CP grounding across requested difficulties
            for diff in diffs:
                hcap, hpct, vs_m13 = DIFFICULTY_SPECS[diff]
                for arm_name, lbl, wpath in (
                    ("challenger", args.tag, str(cand_cvfc)),
                    ("champion", "champion", str(champ_cvfc)),
                ):
                    jobs.append({
                        **base_job,
                        "arm": arm_name,
                        "checkpoint_label": lbl,
                        "weights": wpath,
                        "opp_weights": "",
                        "fc_mask": 1,
                        "seat": 0,
                        "difficulty": diff,
                        "opp_handicap": hcap,
                        "opp_handicap_pct": hpct,
                        "vs_m13": vs_m13,
                        "seed": s,
                        "map": mp,
                    })
    else:
        # `sealed` or `gpu_transfer`
        arms: List[Tuple[str, str, str]] = [("challenger", args.tag, str(cand_cvfc))]
        if champ_cvfc is not None:
            arms.append(("champion", "champion", str(champ_cvfc)))
        for arm_name, lbl, wpath in arms:
            for diff in diffs:
                hcap, hpct, vs_m13 = DIFFICULTY_SPECS[diff]
                for s in seeds:
                    mp = assign_map_for_seed(s, maps, global_seed_start)
                    for seat in seats:
                        jobs.append({
                            **base_job,
                            "arm": arm_name,
                            "checkpoint_label": lbl,
                            "weights": wpath,
                            "opp_weights": "",
                            "fc_mask": 1 << seat,
                            "seat": seat,
                            "difficulty": diff,
                            "opp_handicap": hcap,
                            "opp_handicap_pct": hpct,
                            "vs_m13": vs_m13,
                            "seed": s,
                            "map": mp,
                        })

    # True LPT ordering: hardest/slowest games launch first (deity->immortal->emperor->king->prince, Pangaea->Continents->Archipelago)
    jobs = sort_jobs_lpt(jobs)

    t0 = time.monotonic()
    print(
        f"[fc_eval:{args.mode}] launching {len(jobs)} games in LPT order (workers={min(args.workers, len(jobs))}, "
        f"turns={args.turns}, engine={engine_hash[:12]}, db={db_hash[:12]})",
        flush=True,
    )
    rows: List[Dict[str, Any]] = []
    math_futility_info: Optional[Dict[str, Any]] = None
    if bool(getattr(args, "paired_batch_futility", False)) and champ_cvfc is not None:
        batches = group_jobs_into_paired_seed_batches(jobs, batch_size=int(getattr(args, "paired_batch_size", 6)))
        total_games = len(jobs)
        completed_games = 0
        stopped_after_batch: Optional[int] = None
        last_futility_res: Optional[Dict[str, Any]] = None
        for b_idx, b_jobs in enumerate(batches, start=1):
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(args.workers, len(b_jobs)))) as ex:
                futs = [ex.submit(run_single_eval_game, job) for job in b_jobs]
                for fut in concurrent.futures.as_completed(futs):
                    rows.append(fut.result())
                    completed_games += 1
            rem_jobs = [j for rem_b in batches[b_idx:] for j in rem_b]
            rem_by_diff: Dict[str, int] = collections.Counter()
            for rj in rem_jobs:
                if rj.get("arm") == "challenger":
                    rem_by_diff[str(rj.get("difficulty", "")).strip().lower()] += 1
            if rem_jobs:
                cand_so_far = [r for r in rows if r.get("arm") == "challenger"]
                champ_so_far = [r for r in rows if r.get("arm") == "champion"]
                last_futility_res = evaluate_paired_batch_mathematical_futility(
                    cand_so_far,
                    champ_so_far,
                    remaining_pairs_by_diff=rem_by_diff,
                    target_difficulty=args.target_difficulty or None,
                    gate_metric=args.gate_metric,
                    max_fair_drop_pp=args.max_fair_drop_pp,
                    min_net_wins=args.min_net_wins,
                    dev_ladder=bool(args.dev_ladder),
                )
                if last_futility_res["early_stop"]:
                    stopped_after_batch = b_idx
                    break
        math_futility_info = {
            "enabled": True,
            "batch_size": int(getattr(args, "paired_batch_size", 6)),
            "total_batches": len(batches),
            "early_stop": stopped_after_batch is not None,
            "stopped_after_batch": stopped_after_batch,
            "games_completed": completed_games,
            "games_skipped": max(0, total_games - completed_games),
            "last_check": last_futility_res,
        }
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(args.workers, len(jobs)))) as ex:
            futs = [ex.submit(run_single_eval_game, job) for job in jobs]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                rows.append(fut.result())
                if idx % 18 == 0 or idx == len(jobs):
                    print(f"[fc_eval:{args.mode}] {idx}/{len(jobs)} done in {time.monotonic() - t0:.1f}s", flush=True)
    wall_s = round(time.monotonic() - t0, 1)

    # Write per-game telemetry JSONL
    games_jsonl = out_dir / "eval_games.jsonl"
    with open(games_jsonl, "w", encoding="utf-8") as fp:
        for r in rows:
            fp.write(json.dumps(r, separators=(",", ":")) + "\n")

    if args.shard_only:
        print(f"[fc_eval:{args.mode}] shard-only wrote {len(rows)} rows to {games_jsonl} in {wall_s}s", flush=True)
        return 0

    cand_cp_rows = [r for r in rows if r["arm"] == "challenger"]
    champ_cp_rows = [r for r in rows if r["arm"] == "champion"]
    cand_summary = summarize_arm_rows(cand_cp_rows)
    champ_summary = summarize_arm_rows(champ_cp_rows) if champ_cp_rows else {}
    failure_modes = cluster_failure_modes(cand_cp_rows)

    gate = evaluate_promotion_gate(
        cand_cp_rows,
        champ_cp_rows if champ_cp_rows else None,
        gate_metric=args.gate_metric,
        target_difficulty=(args.target_difficulty or None),
        max_fair_drop_pp=args.max_fair_drop_pp,
        max_bankrupt_delta_turns=args.max_bankrupt_delta_turns,
        min_paired_games=args.min_paired_games,
        min_net_wins=args.min_net_wins,
        max_mcnemar_p=args.max_mcnemar_p,
        dev_ladder=bool(args.dev_ladder),
    )

    h2h_summary = None
    if args.mode == "fishtest":
        h2h_cand = [r for r in rows if r["arm"] == "h2h_challenger"]
        h2h_champ = [r for r in rows if r["arm"] == "h2h_champion"]
        h2h_summary = summarize_fishtest_h2h(h2h_cand, h2h_champ)

    transfer_summary = None
    if args.mode == "gpu_transfer":
        gpu_wr = args.gpu_win_rate
        gpu_nt = args.gpu_non_time_win_rate
        if args.gpu_metrics_json and Path(args.gpu_metrics_json).is_file():
            gm = json.loads(Path(args.gpu_metrics_json).read_text(encoding="utf-8"))
            if gpu_wr is None and gm.get("gpu_win_rate") is not None:
                gpu_wr = float(gm["gpu_win_rate"])
            if gpu_nt is None and gm.get("gpu_non_time_win_rate") is not None:
                gpu_nt = float(gm["gpu_non_time_win_rate"])
        transfer_summary = compute_gpu_transfer_gap(
            cand_cp_rows, gpu_win_rate=gpu_wr, gpu_non_time_win_rate=gpu_nt
        )

    if math_futility_info is not None and math_futility_info.get("early_stop"):
        gate["verdict"] = "NO-PROMOTE"
        gate["two_tier_verdict"] = "NO-PROMOTE"
        gate["dev_anchor"] = False
        if isinstance(gate.get("checks"), dict):
            gate["checks"]["two_tier_verdict"] = "NO-PROMOTE"
            gate["checks"]["dev_anchor_eligible"] = False
        gate["mathematical_futility_early_stop"] = True

    cand_slices = summarize_active_signal_and_slices(cand_cp_rows)
    champ_slices = summarize_active_signal_and_slices(champ_cp_rows) if champ_cp_rows else {}
    routing_audit = compute_reward_quality_and_routing(cand_cp_rows)

    payload: Dict[str, Any] = {
        "manifest": manifest,
        "wall_s": wall_s,
        "challenger_summary": cand_summary,
        "champion_summary": champ_summary,
        "challenger_slices": cand_slices,
        "champion_slices": champ_slices,
        "failure_modes": failure_modes,
        "promotion_gate": gate,
        "reward_quality_and_routing": routing_audit,
        "mathematical_futility": math_futility_info,
        "fishtest_h2h": h2h_summary,
        "gpu_transfer": transfer_summary,
        "games_jsonl": str(games_jsonl),
    }
    summary_path = out_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Concise Markdown Report to stdout
    print(f"\n=== FC_EVAL [{args.mode}] {args.tag} ({len(rows)} games in {wall_s}s) ===")
    print("| diff | N | OffWin% (95% Wilson) | NonTime% | VTS_Rk1% | T100_C/W | T200_Sci | BankrT | Apollo/SS_Add/Launch | cp_leak |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for diff, d in cand_summary.items():
        wlo, whi = d["official_win_wilson_ci95"]
        ap_str = str(d["apollo_done_count"]) if d.get("apollo_done_count") is not None else "n/a"
        ss_str = f"{d['ss_parts_added_mean']:.1f}" if d.get("ss_parts_added_mean") is not None else "n/a"
        print(
            f"| {diff:8s} | {d['n']:2d} | {d['official_win_pct']:5.1f}% [{wlo:4.1f},{whi:4.1f}] | "
            f"{d['non_time_win_pct']:5.1f}% | {d['vts_rank1_pct']:5.1f}% | "
            f"{d['mean_t100_cities']:.2f}/{d['mean_t100_workers']:.1f} | {d['mean_t200_sci']:5.1f} | "
            f"{d['mean_bankrupt_turns']:5.1f} | "
            f"{ap_str}/{ss_str}/{d['ss_launched_count']} | "
            f"{d['total_cp_leak']} |"
        )

    print("\n=== FAILURE-MODE HISTOGRAM ===")
    for diff, fm in failure_modes.items():
        nz = {k: f"{v}({fm['pct'][k]:.0f}%)" for k, v in fm["counts"].items() if v > 0}
        print(f"  {diff:8s}: {nz}")

    if h2h_summary is not None:
        print(
            f"\n=== FISHTEST H2H === pairs={h2h_summary['n_pairs']} W/L/D={h2h_summary['paired_wld']} "
            f"elo={h2h_summary['elo_delta']:+.1f} mcnemar_p={h2h_summary['mcnemar_p']:.4f}"
        )

    if transfer_summary is not None:
        print(
            f"\n=== GPU-VS-REAL-BNW TRANSFER === real_wr={transfer_summary['real_win_rate']*100:.1f}% "
            f"gpu_wr={transfer_summary['gpu_win_rate']} gap_pp={transfer_summary['win_rate_transfer_gap_pp']} "
            f"real_nt={transfer_summary['real_non_time_win_rate']*100:.1f}% nt_gap_pp={transfer_summary['non_time_transfer_gap_pp']}"
        )

    print(
        f"\n=== PROMOTION GATE === VERDICT={gate['verdict']} "
        f"two_tier={gate.get('two_tier_verdict', gate['verdict'])} "
        f"deity_milestone={gate.get('deity_milestone', 'NONE')} "
        f"tags={gate['certification_tags']} reasons={gate['reasons']}"
    )
    pk_s = cand_slices.get("active_signal_prince_king", {})
    kp_s = cand_slices.get("king_pangaea", {})
    all_s = cand_slices.get("all_diffs", {})
    print(
        f"=== ACTIVE-SIGNAL & SLICES === Prince+King: {pk_s.get('official_wins', 0)}/{pk_s.get('n', 0)} "
        f"(NT={pk_s.get('non_time_wins', 0)}, surv={pk_s.get('cap_survival_pct')}%) | "
        f"King_Pangaea: surv={kp_s.get('cap_survival_pct')}% wins={kp_s.get('wins', 0)}/{kp_s.get('n', 0)} "
        f"(NT={kp_s.get('non_time_wins', 0)}) | "
        f"Space/Apollo={all_s.get('space_wins', 0)}/{all_s.get('apollo_built', 0)} ({all_s.get('space_conversion')}) | "
        f"NT/T200={all_s.get('non_time_wins', 0)}/{all_s.get('t200_survivors', 0)} ({all_s.get('non_time_per_t200_survivor')})"
    )

    if args.record_result:
        rec = append_experiment_result(
            Path(args.results_jsonl),
            run_id=args.tag,
            run_name=f"{args.tag} ({args.mode})",
            arch=args.arch,
            arm_summary=cand_summary,
            gate=gate,
            manifest=manifest,
            card=args.card,
        )
        print(f"[fc_eval] appended result id={rec['id']} to {args.results_jsonl}")

    if args.strict_zero_leak and not gate["checks"].get("cp_leak_zero", False):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
