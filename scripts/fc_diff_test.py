#!/usr/bin/env python3
"""Strict 2-Lane Zero-Drift Differential Verification Harness for CivRL (`civ5-headless`).

Verification Contract:
  Lane 1 (Ref-vs-Ref Determinism):
    Runs `--ref` twice (`ref_a` vs `ref_b`) on every spec in `--suite` with identical
    seeds, DB copy, weights, and `CIV5_FC_TEMP=0.0` to prove the reference baseline
    itself is 100% bit-deterministic before evaluating `--opt`.

  Lane 2 (Ref-vs-Opt Zero-Drift & Speedup):
    Runs `--opt` on identical seeds/specs and asserts strict parity against `ref_a`:
      1. Process exit code == 0 and Ownership Audit (`cp_leak == 0`, `unhandled == 0`)
      2. Terminal victory `(final_turn, winner_seat, victory_type)`
      3. `summary.csv` exact integer yields/cities/pop/techs/score across every `(turn, player)`
      4. `events.csv` exact event stream parity
      5. `wars.csv` exact war history parity
      6. `FCT1` binary stream parity:
           - World frame count, `mask`, `type_id`, `hex_qr`, `rel_id`, and `feat`
           - Decision frame count, legal `K` (`num_cands`), `chosen_idx`, `cand_verb/ptr/rel_qr/feat`
           - `max|log_prob_ref - log_prob_opt| < 1e-5` (default `--logprob-tol 1e-5`)
           - Outcome frame parity
      7. Wall-time speedup ratio (`ref_s / opt_s`) per case + aggregate + geometric mean.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _load_fct1_stream(path: Path) -> Any:
    """Read a C++ FCT1Recorder stream via `fct1_stream_reader` (or pure-NumPy fallback if torch is absent)."""
    try:
        from civ_ai.civ5.training.fct1_stream_reader import read_cpp_fct1_stream

        return read_cpp_fct1_stream(path, allow_truncated=False)
    except ImportError:
        return _read_fct1_stream_numpy(path)


def _read_fct1_stream_numpy(path: Path) -> Any:
    """Zero-PyTorch byte-exact fallback reader for C++ CivFCNet::FCT1Recorder streams."""
    from types import SimpleNamespace

    raw = path.read_bytes()
    hdr_s = struct.Struct("<6I")
    ft_s = struct.Struct("<I")
    wm_s = struct.Struct("<Iii2h4B")
    dm_s = struct.Struct("<2i4BI4h2f")
    om_s = struct.Struct("<2i4Bf")

    magic, version, d_w, d_cand, feat_dtype, _ = hdr_s.unpack_from(raw, 0)
    if magic != 0x31544346 or version != 1:
        raise ValueError(f"Invalid FCT1 header in {path}: magic=0x{magic:x} ver={version}")
    f_dt = np.dtype("<f2") if feat_dtype == 1 else np.dtype("<f4")
    f_sz = f_dt.itemsize

    pos = hdr_s.size
    n_bytes = len(raw)
    worlds: List[Any] = []
    decisions: List[Any] = []
    outcomes: List[Any] = []

    while pos < n_bytes:
        (ftype,) = ft_s.unpack_from(raw, pos)
        pos += ft_s.size
        if ftype == 1:  # WORLD
            epoch_id, turn, seat, map_w, map_h, wrap_x, n_active, has_mp, _ = wm_s.unpack_from(raw, pos)
            pos += wm_s.size
            type_id = np.frombuffer(raw, dtype=np.uint8, count=64, offset=pos).copy(); pos += 64
            mask = np.frombuffer(raw, dtype=np.uint8, count=64, offset=pos).astype(bool); pos += 64
            hex_qr = np.frombuffer(raw, dtype="<i2", count=128, offset=pos).reshape(64, 2).copy(); pos += 256
            packed = np.frombuffer(raw, dtype=np.uint8, count=1024, offset=pos); pos += 1024
            rel = np.empty(4096, dtype=np.uint8)
            rel[0::4] = packed & 3
            rel[1::4] = (packed >> 2) & 3
            rel[2::4] = (packed >> 4) & 3
            rel[3::4] = (packed >> 6) & 3
            rel_id = rel.reshape(64, 64)
            feat = np.zeros((64, d_w), dtype=np.float32)
            active_idx = np.flatnonzero(mask)
            if len(active_idx) != n_active:
                active_idx = active_idx[:n_active]
            if n_active > 0:
                af = np.frombuffer(raw, dtype=f_dt, count=n_active * d_w, offset=pos).astype(np.float32).reshape(n_active, d_w)
                feat[active_idx] = af
                pos += n_active * d_w * f_sz
            if has_mp:
                pos += (64 + 10) * f_sz
            worlds.append(SimpleNamespace(
                world_epoch_id=epoch_id, turn=turn, seat=seat, map_w=map_w, map_h=map_h,
                wrap_x=bool(wrap_x), n_active=n_active, mask=mask, type_id=type_id,
                hex_qr=hex_qr, rel_id=rel_id, feat=feat,
            ))
        elif ftype == 2:  # DECISION
            turn, seat, sub_id, is_t, orig, k, epoch_id, aq, ar, chosen, _, lp, ve = dm_s.unpack_from(raw, pos)
            pos += dm_s.size
            act_feat = np.frombuffer(raw, dtype=f_dt, count=16, offset=pos).astype(np.float32).copy(); pos += 16 * f_sz
            cand_verb = np.frombuffer(raw, dtype=np.uint8, count=k, offset=pos).copy(); pos += k
            cand_ptr = np.frombuffer(raw, dtype=np.int8, count=k, offset=pos).copy(); pos += k
            cand_rel_qr = np.frombuffer(raw, dtype="<i2", count=2 * k, offset=pos).reshape(k, 2).copy(); pos += 4 * k
            cand_feat = np.frombuffer(raw, dtype=f_dt, count=k * d_cand, offset=pos).astype(np.float32).reshape(k, d_cand).copy()
            pos += k * d_cand * f_sz
            decisions.append(SimpleNamespace(
                turn=turn, seat=seat, sub_id=sub_id, is_teacher=bool(is_t), origin_code=orig,
                num_cands=k, world_epoch_id=epoch_id, act_qr=np.array([aq, ar], dtype=np.int16),
                chosen_idx=chosen, log_prob=float(lp), value_est=float(ve), act_feat=act_feat,
                cand_verb=cand_verb, cand_ptr=cand_ptr, cand_rel_qr=cand_rel_qr, cand_feat=cand_feat,
            ))
        elif ftype == 3:  # OUTCOME
            seat, fturn, rank, won, vtype, _, rvts = om_s.unpack_from(raw, pos)
            pos += om_s.size
            outcomes.append(SimpleNamespace(
                seat=seat, final_turn=fturn, final_rank=rank, won_flag=bool(won),
                victory_type=vtype, real_vts=float(rvts),
            ))
        else:
            raise ValueError(f"Unknown FCT1 frame type {ftype} at offset {pos - 4} in {path}")
    return SimpleNamespace(worlds=worlds, decisions=decisions, outcomes=outcomes)

SCENARIOS_DIR = REPO_ROOT / "cpp" / "scenarios"

VICTORY_ID_TO_NAME: Dict[int, str] = {
    0: "TIME",
    1: "SPACE",
    2: "DOM",
    3: "CULT",
    4: "DIPLO",
}


# ============================================================================
# Suite Definitions & Run Spec
# ============================================================================


@dataclass
class DiffSpec:
    case_id: str
    map_script: str = "Pangaea.lua"
    world_size: str = "WORLDSIZE_SMALL"
    game_speed: str = "GAMESPEED_QUICK"
    handicap: str = "HANDICAP_PRINCE"
    opp_handicap: str = "HANDICAP_PRINCE"
    era: str = "ERA_ANCIENT"
    players: int = 6
    minors: int = 12
    turns: int = 80
    seed: int = 710001
    fc_mask: int = 1
    subsystem_mask: Optional[int] = None
    arena_level: Optional[str] = None
    arena_w: Optional[int] = None
    arena_h: Optional[int] = None
    arena_wrap_x: Optional[int] = None
    load_save: Optional[str] = None
    extra_env: Dict[str, str] = field(default_factory=dict)


def build_builtin_suite(name: str) -> List[DiffSpec]:
    key = name.strip().lower()
    if key == "smoke":
        return [
            DiffSpec(case_id="smoke_pangaea_50t", map_script="Pangaea.lua", turns=50, seed=710001),
            DiffSpec(case_id="smoke_continents_50t", map_script="Continents.lua", turns=50, seed=710002),
        ]
    if key == "l1":
        return [
            DiffSpec(
                case_id=f"l1_arena_s{710100 + i}",
                map_script="ArenaMicro.lua",
                world_size="WORLDSIZE_DUEL",
                players=2,
                minors=0,
                turns=40,
                seed=710100 + i,
                fc_mask=3,
                subsystem_mask=(1 << 11) | (1 << 4) | (1 << 10),
                arena_level="L1",
            )
            for i in range(4)
        ]
    if key == "l2":
        return [
            DiffSpec(
                case_id=f"l2_arena_s{710200 + i}",
                map_script="ArenaMicro.lua",
                world_size="WORLDSIZE_DUEL",
                players=2,
                minors=0,
                turns=80,
                seed=710200 + i,
                fc_mask=3,
                subsystem_mask=(1 << 11) | (1 << 4) | (1 << 10) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 5) | (1 << 9),
                arena_level="L2",
            )
            for i in range(4)
        ]
    if key == "l3":
        return [
            DiffSpec(
                case_id=f"l3_arena_s{710300 + i}",
                map_script="ArenaMicro.lua",
                world_size="WORLDSIZE_TINY",
                players=4,
                minors=2,
                turns=120,
                seed=710300 + i,
                fc_mask=1,
                arena_level="L3",
            )
            for i in range(3)
        ]
    if key == "l4":
        return [
            DiffSpec(
                case_id=f"l4_arena_s{710400 + i}",
                map_script="ArenaMicro.lua",
                world_size="WORLDSIZE_TINY",
                players=4,
                minors=4,
                turns=160,
                seed=710400 + i,
                fc_mask=1,
                arena_level="L4",
            )
            for i in range(3)
        ]
    if key in ("l5", "standard"):
        return [
            DiffSpec(case_id="std_pangaea_120t_fp", map_script="Pangaea.lua", turns=120, seed=710501, opp_handicap="HANDICAP_PRINCE"),
            DiffSpec(case_id="std_continents_120t_fp", map_script="Continents.lua", turns=120, seed=710502, opp_handicap="HANDICAP_PRINCE"),
            DiffSpec(case_id="std_archipelago_120t_fp", map_script="Archipelago.lua", turns=120, seed=710503, opp_handicap="HANDICAP_PRINCE"),
            DiffSpec(case_id="std_pangaea_120t_deity", map_script="Pangaea.lua", turns=120, seed=710504, opp_handicap="HANDICAP_DEITY"),
        ]
    if key == "full":
        return (
            build_builtin_suite("l1")[:2]
            + build_builtin_suite("l2")[:2]
            + build_builtin_suite("standard")
            + [
                DiffSpec(case_id="full_pangaea_360t_fp", map_script="Pangaea.lua", turns=360, seed=710901, opp_handicap="HANDICAP_PRINCE"),
                DiffSpec(case_id="full_continents_360t_deity", map_script="Continents.lua", turns=360, seed=710902, opp_handicap="HANDICAP_DEITY"),
            ]
        )
    raise ValueError(f"Unknown built-in suite {name!r}; expected smoke|l1|l2|l3|l4|l5|standard|full or JSON file path")


def load_suite(suite_arg: str) -> List[DiffSpec]:
    p = Path(suite_arg)
    if p.is_file():
        raw = json.loads(p.read_text(encoding="utf-8"))
        items = raw["cases"] if isinstance(raw, dict) and "cases" in raw else raw
        if not isinstance(items, list):
            raise ValueError(f"Suite JSON {p} must contain a list of cases or {{'cases': [...]}}")
        return [DiffSpec(**item) for item in items]
    return build_builtin_suite(suite_arg)


# ============================================================================
# Single Run Execution
# ============================================================================


@dataclass
class RunArtifact:
    lane: str
    case_id: str
    binary: str
    run_dir: Path
    returncode: int
    elapsed_s: float
    final_turn: int
    winner_seat: int
    victory_type: str
    neural_ownership_pct: float
    cp_leak: int
    unhandled: int
    summary_csv: Path
    events_csv: Path
    wars_csv: Path
    fct1_path: Path
    stderr_tail: str = ""


def _discover_lua_flags(lua_root: str) -> List[str]:
    flags: List[str] = []
    lr = Path(lua_root)
    sub_found = False
    for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
        sd = lr / sub
        if sd.is_dir():
            flags.extend(["--scripts", str(sd)])
            sub_found = True
    if not sub_found and lr.is_dir():
        flags.extend(["--scripts", str(lr)])
    if SCENARIOS_DIR.is_dir():
        flags.extend(["--scripts", str(SCENARIOS_DIR)])
    return flags


def run_spec(
    *,
    lane: str,
    binary: str,
    spec: DiffSpec,
    out_dir: Path,
    db_path: str,
    lua_root: str,
    weights_path: str,
    opp_weights_path: str,
    timeout_s: int,
) -> RunArtifact:
    run_dir = out_dir / lane / spec.case_id
    if run_dir.exists():
        shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    local_db = run_dir / "equal.db"
    shutil.copyfile(db_path, local_db)
    summary_csv = run_dir / "summary.csv"
    events_csv = run_dir / "events.csv"
    wars_csv = run_dir / "wars.csv"
    fct1_path = run_dir / "trace.fct1"

    lua_flags = _discover_lua_flags(lua_root)
    cmd = [
        binary,
        "--db", str(local_db),
        "--text-db", "",
        "--logs", "",
        *lua_flags,
        "--map", spec.map_script,
        "--size", spec.world_size,
        "--speed", spec.game_speed,
        "--handicap", spec.handicap,
        "--era", spec.era,
        "--players", str(spec.players),
        "--minors", str(spec.minors),
        "--turns", str(spec.turns),
        "--seed", str(spec.seed),
        "--summary", str(summary_csv),
        "--events", str(events_csv),
        "--wars", str(wars_csv),
    ]
    if spec.load_save:
        cmd.extend(["--load-save", spec.load_save, "--reseed"])

    env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
    env["CIV5_FULL_CONTROL_MASK"] = str(spec.fc_mask)
    env["CIV5_FULL_CONTROL_STRICT"] = "1"
    env["CIV5_FC_SEED"] = str(int(spec.seed) ^ 0x5EEDFC01)
    env["CIV5_FC_TEMP"] = "0.0"
    env["CIV5_FC_FEAT_SCHEMA"] = "2"
    env["CIV5_FC_FCT1_PATH"] = str(fct1_path)
    if weights_path:
        env["CIV5_FC_WEIGHTS"] = str(Path(weights_path).resolve())
    if opp_weights_path:
        env["CIV5_FC_OPP_WEIGHTS"] = str(Path(opp_weights_path).resolve())
        env["CIV5_FC_RECORD_SEAT0_ONLY"] = "1"
    if spec.opp_handicap != "HANDICAP_PRINCE":
        env["CIV5_VARIANT_MASK"] = "1"
        env["CIV5_NN_OPPONENT_HANDICAP"] = spec.opp_handicap
        env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
    else:
        env["CIV5_NN_MASK"] = "0"
    if spec.subsystem_mask is not None:
        env["CIV5_FC_SUBSYSTEM_MASK"] = hex(int(spec.subsystem_mask))
    if spec.arena_level is not None:
        env["CIV5_ARENA_LEVEL"] = str(spec.arena_level)
    if spec.arena_w is not None:
        env["CIV5_ARENA_W"] = str(int(spec.arena_w))
    if spec.arena_h is not None:
        env["CIV5_ARENA_H"] = str(int(spec.arena_h))
    if spec.arena_wrap_x is not None:
        env["CIV5_ARENA_WRAP_X"] = str(int(spec.arena_wrap_x))
    env.update(spec.extra_env)

    t0 = time.monotonic()
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s, check=False)
        rc = proc.returncode
        combined = proc.stdout + "\n" + proc.stderr
        stderr_tail = proc.stderr[-800:]
    except subprocess.TimeoutExpired:
        rc = -9
        combined = "TIMEOUT"
        stderr_tail = "TIMEOUT"
    finally:
        local_db.unlink(missing_ok=True)
    elapsed = time.monotonic() - t0

    (run_dir / "stdout_stderr.log").write_text(combined, encoding="utf-8", errors="replace")

    m_own = re.search(r"neural_ownership_pct=([0-9.]+)%.*cp_leak=(\d+).*unhandled=(\d+)", combined)
    own_pct = float(m_own.group(1)) if m_own else 0.0
    cp_leak = int(m_own.group(2)) if m_own else -1
    unhandled = int(m_own.group(3)) if m_own else -1

    winner_seat = -1
    vic_type = "CUTOFF"
    m_v = re.search(
        r"game over on turn\s+\d+:\s+winning team\s+(-?\d+),\s+victory type\s+(-?\d+)",
        combined,
        re.I,
    )
    if m_v:
        winner_seat = int(m_v.group(1))
        vic_type = VICTORY_ID_TO_NAME.get(int(m_v.group(2)), f"VT_{m_v.group(2)}")

    final_turn = 0
    if summary_csv.is_file():
        with open(summary_csv, "r", encoding="utf-8", errors="replace") as fp:
            for row in csv.DictReader(fp):
                t = int(float(row.get("turn", 0) or 0))
                if t > final_turn:
                    final_turn = t
    if events_csv.is_file():
        for ln in events_csv.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = ln.split(",")
            if len(parts) >= 4 and parts[1] == "victory":
                try:
                    winner_seat = int(parts[2])
                except ValueError:
                    pass
                m_vid = re.search(r"victory_id=(-?\d+)", ln)
                if m_vid:
                    vic_type = VICTORY_ID_TO_NAME.get(int(m_vid.group(1)), f"VT_{m_vid.group(1)}")
                else:
                    vic_type = parts[-1].strip().upper() or "OFFICIAL"

    return RunArtifact(
        lane=lane,
        case_id=spec.case_id,
        binary=binary,
        run_dir=run_dir,
        returncode=rc,
        elapsed_s=elapsed,
        final_turn=final_turn,
        winner_seat=winner_seat,
        victory_type=vic_type,
        neural_ownership_pct=own_pct,
        cp_leak=cp_leak,
        unhandled=unhandled,
        summary_csv=summary_csv,
        events_csv=events_csv,
        wars_csv=wars_csv,
        fct1_path=fct1_path,
        stderr_tail=stderr_tail,
    )


# ============================================================================
# Strict Parity Comparators
# ============================================================================


def _compare_summary_csv(path_a: Path, path_b: Path) -> Dict[str, Any]:
    if not path_a.is_file() or not path_b.is_file():
        return {"ok": False, "reason": f"missing summary.csv (a={path_a.is_file()}, b={path_b.is_file()})"}

    with open(path_a, "r", encoding="utf-8", errors="replace") as fa:
        rows_a = list(csv.DictReader(fa))
    with open(path_b, "r", encoding="utf-8", errors="replace") as fb:
        rows_b = list(csv.DictReader(fb))

    if len(rows_a) != len(rows_b):
        return {"ok": False, "reason": f"summary.csv row count mismatch: a={len(rows_a)} vs b={len(rows_b)}"}

    # Verify exact integer parity on all key gameplay columns + all numeric columns present
    priority_cols = (
        "turn", "player", "seat", "alive", "cities", "pop", "population",
        "techs", "science", "production", "gold", "culture", "faith",
        "happiness", "score", "military_might", "might", "wonders", "workers",
    )
    for idx, (ra, rb) in enumerate(zip(rows_a, rows_b)):
        if ra.keys() != rb.keys():
            return {"ok": False, "reason": f"summary.csv header mismatch at row {idx}"}
        cols = list(priority_cols) + [c for c in ra.keys() if c not in priority_cols]
        for col in cols:
            if col not in ra:
                continue
            va = (ra.get(col) or "").strip()
            vb = (rb.get(col) or "").strip()
            if va == vb:
                continue
            # Check integer/numeric exactness
            try:
                fa_v = float(va)
                fb_v = float(vb)
                if int(fa_v) == fa_v and int(fb_v) == fb_v:
                    if int(fa_v) != int(fb_v):
                        return {
                            "ok": False,
                            "reason": (
                                f"summary.csv int drift at row={idx} turn={ra.get('turn')} "
                                f"player={ra.get('player', ra.get('seat'))} col={col}: a={va} vs b={vb}"
                            ),
                        }
                elif abs(fa_v - fb_v) > 1e-6:
                    return {
                        "ok": False,
                        "reason": (
                            f"summary.csv float drift at row={idx} turn={ra.get('turn')} "
                            f"player={ra.get('player', ra.get('seat'))} col={col}: a={va} vs b={vb}"
                        ),
                    }
            except ValueError:
                return {
                    "ok": False,
                    "reason": (
                        f"summary.csv value drift at row={idx} turn={ra.get('turn')} "
                        f"player={ra.get('player', ra.get('seat'))} col={col}: a={va!r} vs b={vb!r}"
                    ),
                }
    return {"ok": True, "rows": len(rows_a)}


def _compare_text_csv(path_a: Path, path_b: Path, label: str) -> Dict[str, Any]:
    if not path_a.is_file() and not path_b.is_file():
        return {"ok": True, "lines": 0}
    if not path_a.is_file() or not path_b.is_file():
        return {"ok": False, "reason": f"missing {label} (a={path_a.is_file()}, b={path_b.is_file()})"}
    lines_a = path_a.read_text(encoding="utf-8", errors="replace").splitlines()
    lines_b = path_b.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines_a) != len(lines_b):
        return {
            "ok": False,
            "reason": f"{label} line count mismatch: a={len(lines_a)} vs b={len(lines_b)}",
        }
    for i, (la, lb) in enumerate(zip(lines_a, lines_b)):
        if la != lb:
            return {
                "ok": False,
                "reason": f"{label} first mismatch at line {i + 1}:\n  a: {la}\n  b: {lb}",
            }
    return {"ok": True, "lines": len(lines_a)}


def _compare_fct1_streams(
    path_a: Path,
    path_b: Path,
    *,
    logprob_tol: float,
    feat_tol: float,
) -> Dict[str, Any]:
    has_a = path_a.is_file() and path_a.stat().st_size > 0
    has_b = path_b.is_file() and path_b.stat().st_size > 0
    if not has_a and not has_b:
        return {"ok": True, "worlds": 0, "decisions": 0, "outcomes": 0, "max_logprob_diff": 0.0, "max_feat_diff": 0.0}
    if has_a != has_b:
        return {"ok": False, "reason": f"FCT1 presence mismatch (a={has_a}, b={has_b})"}

    sa = _load_fct1_stream(path_a)
    sb = _load_fct1_stream(path_b)

    if len(sa.worlds) != len(sb.worlds):
        return {"ok": False, "reason": f"FCT1 world frame count mismatch: a={len(sa.worlds)} vs b={len(sb.worlds)}"}
    if len(sa.decisions) != len(sb.decisions):
        return {"ok": False, "reason": f"FCT1 decision frame count mismatch: a={len(sa.decisions)} vs b={len(sb.decisions)}"}
    if len(sa.outcomes) != len(sb.outcomes):
        return {"ok": False, "reason": f"FCT1 outcome frame count mismatch: a={len(sa.outcomes)} vs b={len(sb.outcomes)}"}

    max_world_feat_diff = 0.0
    for wi, (wa, wb) in enumerate(zip(sa.worlds, sb.worlds)):
        meta_a = (wa.world_epoch_id, wa.turn, wa.seat, wa.map_w, wa.map_h, wa.wrap_x, wa.n_active)
        meta_b = (wb.world_epoch_id, wb.turn, wb.seat, wb.map_w, wb.map_h, wb.wrap_x, wb.n_active)
        if meta_a != meta_b:
            return {"ok": False, "reason": f"FCT1 world[{wi}] meta mismatch: a={meta_a} vs b={meta_b}"}
        if not np.array_equal(wa.mask, wb.mask):
            return {"ok": False, "reason": f"FCT1 world[{wi}] (turn={wa.turn}, seat={wa.seat}) mask mismatch"}
        if not np.array_equal(wa.type_id, wb.type_id):
            return {"ok": False, "reason": f"FCT1 world[{wi}] (turn={wa.turn}, seat={wa.seat}) type_id mismatch"}
        if not np.array_equal(wa.hex_qr, wb.hex_qr):
            return {"ok": False, "reason": f"FCT1 world[{wi}] (turn={wa.turn}, seat={wa.seat}) hex_qr mismatch"}
        if not np.array_equal(wa.rel_id, wb.rel_id):
            return {"ok": False, "reason": f"FCT1 world[{wi}] (turn={wa.turn}, seat={wa.seat}) rel_id mismatch"}
        active = wa.mask
        if active.any():
            fd = float(np.max(np.abs(wa.feat[active] - wb.feat[active])))
            if fd > max_world_feat_diff:
                max_world_feat_diff = fd
            if fd > feat_tol:
                return {
                    "ok": False,
                    "reason": f"FCT1 world[{wi}] (turn={wa.turn}, seat={wa.seat}) feat diff={fd:.3e} > tol={feat_tol:.3e}",
                }

    max_logprob_diff = 0.0
    max_cand_feat_diff = 0.0
    for di, (da, db) in enumerate(zip(sa.decisions, sb.decisions)):
        dmeta_a = (da.turn, da.seat, da.sub_id, da.world_epoch_id, da.num_cands, da.chosen_idx)
        dmeta_b = (db.turn, db.seat, db.sub_id, db.world_epoch_id, db.num_cands, db.chosen_idx)
        if dmeta_a != dmeta_b:
            return {
                "ok": False,
                "reason": (
                    f"FCT1 decision[{di}] mismatch (turn,seat,sub,epoch,K,chosen): "
                    f"a={dmeta_a} vs b={dmeta_b}"
                ),
            }
        if not np.array_equal(da.cand_verb, db.cand_verb):
            return {"ok": False, "reason": f"FCT1 decision[{di}] (turn={da.turn}, sub={da.sub_id}) cand_verb mismatch"}
        if not np.array_equal(da.cand_ptr, db.cand_ptr):
            return {"ok": False, "reason": f"FCT1 decision[{di}] (turn={da.turn}, sub={da.sub_id}) cand_ptr mismatch"}
        if not np.array_equal(da.cand_rel_qr, db.cand_rel_qr):
            return {"ok": False, "reason": f"FCT1 decision[{di}] (turn={da.turn}, sub={da.sub_id}) cand_rel_qr mismatch"}

        if da.num_cands > 0:
            cfd = float(np.max(np.abs(da.cand_feat - db.cand_feat)))
            if cfd > max_cand_feat_diff:
                max_cand_feat_diff = cfd
            if cfd > feat_tol:
                return {
                    "ok": False,
                    "reason": f"FCT1 decision[{di}] (turn={da.turn}, sub={da.sub_id}) cand_feat diff={cfd:.3e} > tol={feat_tol:.3e}",
                }

        lpd = abs(float(da.log_prob) - float(db.log_prob))
        if lpd > max_logprob_diff:
            max_logprob_diff = lpd
        if not (math.isfinite(da.log_prob) and math.isfinite(db.log_prob)) or lpd >= logprob_tol:
            return {
                "ok": False,
                "reason": (
                    f"FCT1 decision[{di}] (turn={da.turn}, seat={da.seat}, sub={da.sub_id}) "
                    f"log_prob diff={lpd:.3e} >= tol={logprob_tol:.3e} (a={da.log_prob:.6f}, b={db.log_prob:.6f})"
                ),
            }

    for oi, (oa, ob) in enumerate(zip(sa.outcomes, sb.outcomes)):
        om_a = (oa.seat, oa.final_turn, oa.final_rank, oa.won_flag, oa.victory_type)
        om_b = (ob.seat, ob.final_turn, ob.final_rank, ob.won_flag, ob.victory_type)
        if om_a != om_b or abs(oa.real_vts - ob.real_vts) > 1e-4:
            return {"ok": False, "reason": f"FCT1 outcome[{oi}] mismatch: a={oa} vs b={ob}"}

    return {
        "ok": True,
        "worlds": len(sa.worlds),
        "decisions": len(sa.decisions),
        "outcomes": len(sa.outcomes),
        "max_world_feat_diff": max_world_feat_diff,
        "max_cand_feat_diff": max_cand_feat_diff,
        "max_logprob_diff": max_logprob_diff,
    }


def compare_artifacts(
    a: RunArtifact,
    b: RunArtifact,
    *,
    logprob_tol: float,
    feat_tol: float,
) -> Dict[str, Any]:
    failures: List[str] = []

    if a.returncode != 0 or b.returncode != 0:
        failures.append(f"nonzero returncode: {a.lane}={a.returncode}, {b.lane}={b.returncode}")
    if a.cp_leak != 0 or b.cp_leak != 0:
        failures.append(f"CP leak detected: {a.lane}={a.cp_leak}, {b.lane}={b.cp_leak}")
    if a.unhandled != 0 or b.unhandled != 0:
        failures.append(f"unhandled events detected: {a.lane}={a.unhandled}, {b.lane}={b.unhandled}")

    term_a = (a.final_turn, a.winner_seat, a.victory_type)
    term_b = (b.final_turn, b.winner_seat, b.victory_type)
    if term_a != term_b:
        failures.append(f"terminal victory mismatch: {a.lane}={term_a} vs {b.lane}={term_b}")

    sum_cmp = _compare_summary_csv(a.summary_csv, b.summary_csv)
    if not sum_cmp["ok"]:
        failures.append(sum_cmp["reason"])

    ev_cmp = _compare_text_csv(a.events_csv, b.events_csv, "events.csv")
    if not ev_cmp["ok"]:
        failures.append(ev_cmp["reason"])

    wars_cmp = _compare_text_csv(a.wars_csv, b.wars_csv, "wars.csv")
    if not wars_cmp["ok"]:
        failures.append(wars_cmp["reason"])

    fct1_cmp = _compare_fct1_streams(a.fct1_path, b.fct1_path, logprob_tol=logprob_tol, feat_tol=feat_tol)
    if not fct1_cmp["ok"]:
        failures.append(fct1_cmp["reason"])

    speedup = (a.elapsed_s / b.elapsed_s) if b.elapsed_s > 0.0 else 0.0
    return {
        "case_id": a.case_id,
        "ok": len(failures) == 0,
        "failures": failures,
        "elapsed_a_s": round(a.elapsed_s, 3),
        "elapsed_b_s": round(b.elapsed_s, 3),
        "speedup": round(speedup, 3),
        "terminal_a": term_a,
        "terminal_b": term_b,
        "summary": sum_cmp,
        "events": ev_cmp,
        "wars": wars_cmp,
        "fct1": fct1_cmp,
    }


# ============================================================================
# CLI Main Entrypoint (2-Lane Execution)
# ============================================================================


def _run_lane(
    lane_name: str,
    binary: str,
    specs: Sequence[DiffSpec],
    args: argparse.Namespace,
    artifacts_dir: Path,
) -> Dict[str, RunArtifact]:
    results: Dict[str, RunArtifact] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(
                run_spec,
                lane=lane_name,
                binary=binary,
                spec=sp,
                out_dir=artifacts_dir,
                db_path=args.db,
                lua_root=args.lua_root,
                weights_path=args.weights,
                opp_weights_path=args.opp_weights,
                timeout_s=args.timeout,
            ): sp.case_id
            for sp in specs
        }
        for fut in concurrent.futures.as_completed(futs):
            art = fut.result()
            results[art.case_id] = art
    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Strict 2-Lane Zero-Drift Differential Verifier for CivRL")
    ap.add_argument("--ref", required=True, help="Path to reference civ5-headless binary")
    ap.add_argument("--opt", default="", help="Path to optimized civ5-headless binary (omit for Lane 1 determinism only)")
    ap.add_argument("--suite", default="smoke", help="Built-in suite (smoke|l1|l2|l3|l4|l5|standard|full) or JSON file path")
    ap.add_argument("--artifacts", type=Path, required=True, help="Output directory for run artifacts and diff_report.json")
    ap.add_argument("--db", default=os.environ.get("CIV5_DB_PATH", "/home/guido/civ5-work/data/equal.db"))
    ap.add_argument("--lua-root", default=os.environ.get("CIV5_LUA_ROOT", "/home/guido/civ5-work/data/lua"))
    ap.add_argument("--weights", default=os.environ.get("CIV5_FC_WEIGHTS", ""), help="Optional .cvfc weights file")
    ap.add_argument("--opp-weights", default="", help="Optional opponent .cvfc weights file")
    ap.add_argument("--workers", type=int, default=min(8, max(1, os.cpu_count() or 4)))
    ap.add_argument("--timeout", type=int, default=480)
    ap.add_argument("--logprob-tol", type=float, default=1e-5, help="Strict FCT1 log_prob parity threshold (default 1e-5)")
    ap.add_argument("--feat-tol", type=float, default=1e-4, help="Strict FCT1 feature parity threshold (default 1e-4)")
    ap.add_argument("--skip-ref-determinism", action="store_true", help="Skip Lane 1 ref-vs-ref check (not recommended)")
    args = ap.parse_args(argv)

    specs = load_suite(args.suite)
    args.artifacts.mkdir(parents=True, exist_ok=True)

    print(
        f"[fc_diff_test] suite={args.suite} cases={len(specs)} workers={args.workers} "
        f"ref={args.ref} opt={args.opt or '(none)'}",
        flush=True,
    )

    t_start = time.monotonic()
    ref_a = _run_lane("ref_a", args.ref, specs, args, args.artifacts)

    lane1_results: List[Dict[str, Any]] = []
    lane1_ok = True
    if not args.skip_ref_determinism:
        print("[fc_diff_test] Lane 1: Running ref_b for strict ref-vs-ref determinism check...", flush=True)
        ref_b = _run_lane("ref_b", args.ref, specs, args, args.artifacts)
        for sp in specs:
            cmp_res = compare_artifacts(
                ref_a[sp.case_id],
                ref_b[sp.case_id],
                logprob_tol=args.logprob_tol,
                feat_tol=args.feat_tol,
            )
            lane1_results.append(cmp_res)
            status = "PASS" if cmp_res["ok"] else "FAIL"
            print(
                f"  [Lane1 {status}] {sp.case_id:<26s} "
                f"ref_a={cmp_res['elapsed_a_s']:6.2f}s ref_b={cmp_res['elapsed_b_s']:6.2f}s "
                f"decs={cmp_res['fct1'].get('decisions', 0):5d} "
                f"max|dlp|={cmp_res['fct1'].get('max_logprob_diff', 0.0):.2e}",
                flush=True,
            )
            if not cmp_res["ok"]:
                lane1_ok = False
                for msg in cmp_res["failures"]:
                    print(f"    -> {msg}", flush=True)

    lane2_results: List[Dict[str, Any]] = []
    lane2_ok = True
    speedup_summary: Dict[str, float] = {}
    if args.opt:
        if not lane1_ok:
            print("[fc_diff_test] ABORTING Lane 2 because Lane 1 (ref-vs-ref determinism) FAILED!", flush=True)
            lane2_ok = False
        else:
            print("[fc_diff_test] Lane 2: Running --opt and verifying strict ref-vs-opt zero-drift...", flush=True)
            opt_runs = _run_lane("opt", args.opt, specs, args, args.artifacts)
            total_ref_s = 0.0
            total_opt_s = 0.0
            ratios: List[float] = []
            for sp in specs:
                cmp_res = compare_artifacts(
                    ref_a[sp.case_id],
                    opt_runs[sp.case_id],
                    logprob_tol=args.logprob_tol,
                    feat_tol=args.feat_tol,
                )
                lane2_results.append(cmp_res)
                total_ref_s += cmp_res["elapsed_a_s"]
                total_opt_s += cmp_res["elapsed_b_s"]
                if cmp_res["speedup"] > 0.0:
                    ratios.append(cmp_res["speedup"])
                status = "PASS" if cmp_res["ok"] else "FAIL"
                print(
                    f"  [Lane2 {status}] {sp.case_id:<26s} "
                    f"ref={cmp_res['elapsed_a_s']:6.2f}s opt={cmp_res['elapsed_b_s']:6.2f}s "
                    f"speedup={cmp_res['speedup']:5.2f}x "
                    f"decs={cmp_res['fct1'].get('decisions', 0):5d} "
                    f"max|dlp|={cmp_res['fct1'].get('max_logprob_diff', 0.0):.2e}",
                    flush=True,
                )
                if not cmp_res["ok"]:
                    lane2_ok = False
                    for msg in cmp_res["failures"]:
                        print(f"    -> {msg}", flush=True)

            agg_speedup = (total_ref_s / total_opt_s) if total_opt_s > 0.0 else 0.0
            geomean_speedup = math.exp(sum(math.log(r) for r in ratios) / len(ratios)) if ratios else 0.0
            speedup_summary = {
                "total_ref_s": round(total_ref_s, 3),
                "total_opt_s": round(total_opt_s, 3),
                "aggregate_speedup": round(agg_speedup, 3),
                "geomean_speedup": round(geomean_speedup, 3),
            }
            print(
                f"[fc_diff_test] Lane 2 Speedup: aggregate={agg_speedup:.2f}x "
                f"geomean={geomean_speedup:.2f}x (ref={total_ref_s:.2f}s -> opt={total_opt_s:.2f}s)",
                flush=True,
            )

    overall_ok = lane1_ok and lane2_ok
    report = {
        "ok": overall_ok,
        "lane1_determinism_ok": lane1_ok,
        "lane2_parity_ok": lane2_ok,
        "suite": args.suite,
        "ref": args.ref,
        "opt": args.opt,
        "logprob_tol": args.logprob_tol,
        "feat_tol": args.feat_tol,
        "wall_s": round(time.monotonic() - t_start, 2),
        "speedup": speedup_summary,
        "specs": [asdict(s) for s in specs],
        "lane1_ref_vs_ref": lane1_results,
        "lane2_ref_vs_opt": lane2_results,
    }
    report_path = args.artifacts / "diff_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[fc_diff_test] OVERALL={'PASS' if overall_ok else 'FAIL'} report={report_path}",
        flush=True,
    )
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
