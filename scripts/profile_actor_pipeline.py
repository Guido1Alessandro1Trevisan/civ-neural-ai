#!/usr/bin/env python3
"""Zero-PyTorch Actor Pipeline Profiler & Fleet Capacity Benchmark.

Answers two concrete systems-performance questions on real GCP actor hardware
(e.g., ``civ5-rl-train-1``, 128 vCPUs) with zero PyTorch dependency:

1. **Where does single-game actor wall time actually go?**
   - ``bands``: Matched-seed turn-band timing (``T0-100``, ``T100-200``,
     ``T200-320``, ``T320-420``) across multiple binaries
     (``--binaries w9d=...,clean=...,w11=...``) to measure exact Wave 11 C++
     cache speedups (``EmpireScanCache``, ``DiploTurnStateCache``, 16-slot FiLM).
   - ``perf``: ``perf record -F 999 -g --call-graph dwarf`` (auto-fallback to
     ``fp`` -> flat) on real T200 and T360 games, parsing ``perf report --stdio``
     (both ``--no-children`` exclusive and ``--children`` inclusive) into:
       * Native VP Planning (14 named AI classes + Other VP AI)
       * Game-Rule Execution (``CvUnit``, ``CvCity``, ``CvPlot``, ``CvGame``,
         ``CvPlayer``, ``CvTeam``, ``CvMap``, ``CvPlotManager``)
       * Neural Inference (``CivNN``, ``CivTacticalNN``, ``CivDiploNN``,
         ``CivCivicsNN``, ``CivEconNN``, ``CivCoEvMinor``)
       * SQLite / Lua / Trajectory I/O
       * ``other_runtime`` (kernel / libc / libm / allocator / unmatched / tail)
     summing strictly non-overlapping to 100.0%, with exact Amdahl speedup
     ceilings ``S = 1 / (1 - p)`` per bucket, plus a separate clearly-labeled
     overlapping ``--children`` call-root diagnostic table.
   - ``seats``: Matched-seed comparison of 0 NN seats (pure VP r3) vs 1 NN seat
     (Solo 1v5) vs 3 NN seats (3v3) vs 6 NN seats (all NN) to isolate neural
     inference + controlled-seat planning overhead.

2. **Reconcile the 928-vCPU vs 400-512 games/min fleet utilization gap:**
   - ``concurrency``: Sustained concurrent local-sink benchmark across
     ``--concurrency 1,16,32,64,96,120`` on both T200 and T360 workloads,
     timing separately:
       * ``sim_sec`` (``civ5-headless`` wall time, logging ON vs OFF)
       * ``io_bytes`` (``.cvtraj``/``.ttraj``/``.dtraj``/``.ctraj``/``.etraj``/
         ``.mtr1``/CSV bytes written to ``/dev/shm``)
       * ``parse_sec`` (pure-NumPy ``pack_episode_coev1`` COEV1BIN pre-parsing)
     and reporting games/min, turns/sec, per-core efficiency, and extrapolated
     928-vCPU fleet ceilings across T200/T360 workload mixes.

Usage examples:
  # Local dry-run check (zero PyTorch, zero civ5-headless needed)
  PYTHONPATH=src .venv/bin/python scripts/profile_actor_pipeline.py --dry-run

  # Full GCP actor host run comparing 3 binaries + perf + seats + concurrency
  PYTHONPATH=src python3 scripts/profile_actor_pipeline.py \\
      --binaries w9d=~/civ5-work/bin/civ5-headless-w9d,clean=~/civ5-work/bin/civ5-headless-clean,w11=~/civ5-work/bin/civ5-headless-w11 \\
      --weights-dir weights/w10c_harvest \\
      --concurrency 1,16,32,64,96,120 \\
      --out runs/profile_actor_pipeline.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import json
import math
import os
import platform
import random
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

# Ensure repo `src/` is on sys.path so pure-NumPy COEV1BIN pre-parser resolves cleanly
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if _SRC_ROOT.is_dir() and str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

# Lazy/optional pure-NumPy COEV1BIN preparser (strictly zero PyTorch required!)
_pack_episode_coev1: Optional[Callable[..., Optional[bytes]]] = None
_PREPARSER_ERROR: Optional[str] = None
try:
    from civ_ai.civ5.training.coev_episode_parser import (
        pack_episode_coev1 as _pack_episode_coev1,
    )
except Exception as _exc:  # pragma: no cover - optional when numpy missing
    _PREPARSER_ERROR = f"{type(_exc).__name__}: {_exc}"


# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------
DEFAULT_BIN = os.environ.get(
    "CIV5_HEADLESS_BIN", os.path.expanduser("~/civ5-work/bin/civ5-headless-coev")
)
DEFAULT_CWD = os.environ.get("CIV5_GAME_CWD", os.path.expanduser("~/civ5-work"))
DEFAULT_DB = "data/equal.db"
DEFAULT_MIMALLOC = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
DEFAULT_SHM = "/dev/shm/civ5_profile" if Path("/dev/shm").exists() else "/tmp/civ5_profile"
DEFAULT_OUT = "runs/profile_actor_pipeline.json"

ALL_STAGES: Tuple[str, ...] = ("bands", "perf", "seats", "concurrency")
DEFAULT_BANDS: Tuple[Tuple[int, int], ...] = (
    (0, 100),
    (100, 200),
    (200, 320),
    (320, 420),
)
DEFAULT_CONCURRENCY: Tuple[int, ...] = (1, 16, 32, 64, 96, 120)
DEFAULT_SEAT_CONFIGS: Tuple[int, ...] = (0, 1, 3, 6)

# 6-player FFA seat masks: 0=pure VP, 1=Solo 1v5, 3=3v3 (even seats), 6=All NN
SEAT_MASKS: Dict[int, Tuple[str, Optional[str], int]] = {
    0: ("0 NN (Pure VP r3)", None, 0),
    1: ("1 NN (Solo 1v5)", "0x00000001", 0x01),
    3: ("3 NN (3v3)", "0x00000015", 0x15),
    6: ("6 NN (All NN)", "0x0000003F", -1),
}

# Ordered weight-file discovery patterns per brain under --weights-dir
BRAIN_WEIGHT_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "major": (
        "policy_major_ema.cvnn",
        "policy_major_latest.cvnn",
        "policy_major.cvnn",
        "policy_v3.cvnn",
        "major.cvnn",
    ),
    "tact": (
        "policy_tactical_ema.cvnn",
        "policy_tactical.cvnn",
        "tact.cvnn",
        "tactical.cvnn",
    ),
    "diplo": (
        "policy_diplo_ema.cvnn",
        "policy_diplo.cvnn",
        "diplo.cvnn",
    ),
    "civics": (
        "policy_civics_ema.cvnn",
        "policy_civics.cvnn",
        "civics.cvnn",
    ),
    "econ": (
        "policy_econ_ema.cvnn",
        "policy_econ.cvnn",
        "econ.cvnn",
    ),
    "cs": (
        "policy_citystate_ema.cvnn",
        "policy_citystate.cvnn",
        "cs.cvnn",
        "citystate.cvnn",
    ),
    "barb": (
        "policy_barbarian_ema.cvnn",
        "policy_barbarian.cvnn",
        "barb.cvnn",
        "barbarian.cvnn",
    ),
}

# 10D UBCL archetypes (pure-stdlib mirror of coev_actor_fleet.ARCHETYPES_10D)
_ARCHETYPES_10D: Tuple[Tuple[float, ...], ...] = (
    (0.36, 0.08, 0.08, 0.14, 0.05, 0.03, 0.12, 0.05, 0.05, 0.04),
    (0.04, 0.36, 0.05, 0.06, 0.10, 0.10, 0.03, 0.14, 0.06, 0.06),
    (0.16, 0.08, 0.36, 0.07, 0.10, 0.04, 0.07, 0.04, 0.04, 0.04),
    (0.10, 0.10, 0.06, 0.36, 0.08, 0.05, 0.05, 0.06, 0.09, 0.05),
    (0.04, 0.10, 0.08, 0.06, 0.34, 0.08, 0.04, 0.06, 0.04, 0.16),
    (0.04, 0.10, 0.04, 0.05, 0.08, 0.36, 0.03, 0.12, 0.10, 0.08),
    (0.16, 0.07, 0.06, 0.08, 0.10, 0.04, 0.34, 0.05, 0.04, 0.06),
    (0.05, 0.14, 0.05, 0.05, 0.08, 0.10, 0.03, 0.36, 0.08, 0.06),
    (0.08, 0.07, 0.04, 0.12, 0.06, 0.12, 0.04, 0.07, 0.35, 0.05),
    (0.04, 0.09, 0.07, 0.05, 0.16, 0.10, 0.04, 0.06, 0.05, 0.34),
)

_GAME_OVER_RE = re.compile(
    r"game over on turn\s+(\d+):\s+winning team\s+(-?\d+),\s+victory type\s+(-?\d+)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Perf Symbol Bucketing Rules (Ordered to Avoid Cross-Classification)
# ---------------------------------------------------------------------------
BUCKET_VP_PLANNING = "Native VP Planning"
BUCKET_GAME_RULES = "Game-Rule Execution"
BUCKET_NEURAL = "Neural Inference"
BUCKET_IO_ENGINE = "SQLite / Lua / Trajectory I/O"
BUCKET_OTHER_RUNTIME = "other_runtime"

MAJOR_BUCKET_ORDER: Tuple[str, ...] = (
    BUCKET_VP_PLANNING,
    BUCKET_GAME_RULES,
    BUCKET_NEURAL,
    BUCKET_IO_ENGINE,
    BUCKET_OTHER_RUNTIME,
)

# Specific Neural Inference rules first (so CivDiploNN != CvDiplomacyAI, CivTacticalNN != CvTacticalAI)
_NEURAL_SUB_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("CivTacticalNN", ("CivTacticalNN", "TacticalPolicy")),
    ("CivDiploNN", ("CivDiploNN", "DiploCollabPolicy", "DiploTurnStateCache", "DiploPolicy")),
    ("CivCivicsNN", ("CivCivicsNN", "CivicsFaithPolicy", "CivicsPolicy")),
    ("CivEconNN", ("CivEconNN", "EconPolicy")),
    ("CivCoEvMinor", ("CivCoEvMinor", "CityStatePolicy", "BarbarianPolicy")),
    ("CivNN", ("CivNN", "CivNeuralPolicy", "EmpireScanCache", "PolicyV3")),
)

# Native VP Planning sub-buckets (exact prompt list + Other VP AI catch-all)
_VP_PLANNING_SUB_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    (
        "CvTacticalAI",
        (
            "CvTacticalAI",
            "CvTacticalAnalysis",
            "CvTacticalDominance",
            "CvTacticalPosition",
            "CvTacticalMove",
            "CvTacticalTarget",
            "CvTacticalPlot",
            "CvTacticalCity",
            "CvTacticalUnit",
            "CvTacticalPosture",
        ),
    ),
    ("CvDangerPlots", ("CvDangerPlots", "DangerPlots")),
    (
        "CvAStar / FPathFinder",
        (
            "CvAStar",
            "FPathFinder",
            "FAStar",
            "CvPathFinder",
            "CvTwoLayerPathFinder",
            "CvStepPathFinder",
            "CvInfluencePathFinder",
            "CvPathNode",
            "SPathFinder",
            "PathNode",
            "AStar",
        ),
    ),
    ("CvCityStrategyAI", ("CvCityStrategyAI", "CvCitySpecializationAI")),
    ("CvHomelandAI", ("CvHomelandAI", "CvHomelandUnit", "CvHomelandTarget")),
    ("CvBuilderTaskingAI", ("CvBuilderTaskingAI", "CvBuilderDirective")),
    ("CvDiplomacyAI", ("CvDiplomacyAI", "CvDealAI", "CvLeagueAI")),
    ("CvEconomicAI", ("CvEconomicAI",)),
    (
        "CvMilitaryAI",
        ("CvMilitaryAI", "CvArmyAI", "CvAIOperation", "CvOperationalAI", "CvTacticalOperation"),
    ),
    ("CvGrandStrategyAI", ("CvGrandStrategyAI",)),
    ("CvWonderProductionAI", ("CvWonderProductionAI",)),
    ("CvTechAI", ("CvTechAI",)),
    ("CvPolicyAI", ("CvPolicyAI",)),
    ("CvReligionAI", ("CvReligionAI",)),
    (
        "Other VP AI",
        (
            "CvUnitProductionAI",
            "CvBuildingProductionAI",
            "CvProjectProductionAI",
            "CvProcessProductionAI",
            "CvEspionageAI",
            "CvMinorCivAI",
            "CvBarbarians",
            "CvSiteEvaluation",
            "CvCitySiteEvaluator",
            "CvPlotEvaluation",
            "CvFlavorManager",
            "CvStrategyAI",
            "AI::",
        ),
    ),
)

# Game-Rule Execution sub-buckets (CvPlotManager before CvPlot!)
_GAME_RULES_SUB_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("CvPlotManager", ("CvPlotManager",)),
    ("CvUnit", ("CvUnit",)),
    ("CvCity", ("CvCity",)),
    ("CvPlot", ("CvPlot",)),
    ("CvGame", ("CvGame", "CvRandom")),
    ("CvPlayer", ("CvPlayer",)),
    ("CvTeam", ("CvTeam",)),
    ("CvMap", ("CvMap", "CvArea", "CvDistanceMap", "CvFractal")),
)

_SQLITE_PATTERNS: Tuple[str, ...] = ("sqlite3", "Database::", "SQLite", "libsqlite")
_LUA_PATTERNS: Tuple[str, ...] = (
    "CvLua",
    "lua_",
    "luaV_",
    "luaH_",
    "luaC_",
    "luaD_",
    "luaS_",
    "luaM_",
    "luaG_",
    "luaK_",
    "luaT_",
    "luaO_",
    "luaP_",
    "luaF_",
    "luaL_",
    "luaB_",
    "liblua",
)
_TRAJ_IO_PATTERNS: Tuple[str, ...] = (
    "LogDecision",
    "LogBaseline",
    "WriteTraj",
    "FlushTraj",
    "WriteSummary",
    "fwrite",
    "fflush",
    "_IO_file_xsputn",
    "_IO_file_write",
    "basic_ofstream",
    "basic_filebuf",
    "vfprintf",
    "fprintf",
    "snprintf",
    "vsnprintf",
)
_OS_DSO_PATTERNS: Tuple[str, ...] = (
    "[kernel.kallsyms]",
    "vmlinux",
    "[vdso]",
    "libmimalloc",
    "libc.so",
    "libc-",
    "libm.so",
    "libm-",
    "libstdc++",
    "libgcc_s",
    "libpthread",
    "ld-linux",
)
_OS_SYM_PATTERNS: Tuple[str, ...] = (
    "mi_",
    "malloc",
    "free",
    "realloc",
    "calloc",
    "operator new",
    "operator delete",
    "__memcpy",
    "__memmove",
    "__memset",
    "__memcmp",
    "memcpy",
    "memmove",
    "memset",
    "memcmp",
    "pthread_",
    "syscall",
    "std::",
    "__gnu_cxx::",
)


def classify_perf_symbol(symbol: str, dso: str) -> Tuple[str, str]:
    """Map a ``perf report`` ``(symbol, dso)`` pair into strictly non-overlapping ``(major_bucket, sub_bucket)``."""
    sym = symbol or ""
    dso_l = (dso or "").lower()

    # 1. Kernel / OS / allocator / sqlite / lua shared-object fast paths
    if any(k in dso_l for k in ("[kernel.kallsyms]", "vmlinux", "[vdso]")):
        return BUCKET_OTHER_RUNTIME, "Kernel / OS"
    if "libmimalloc" in dso_l:
        return BUCKET_OTHER_RUNTIME, "Allocator / libc / libm"
    if "sqlite" in dso_l:
        return BUCKET_IO_ENGINE, "SQLite"
    if "liblua" in dso_l:
        return BUCKET_IO_ENGINE, "Lua"

    # 2. Neural Inference (checked before VP AI / Game Rules to avoid false overlap)
    for sub, pats in _NEURAL_SUB_RULES:
        if any(p in sym for p in pats):
            return BUCKET_NEURAL, sub

    # 3. Trajectory I/O, SQLite, Lua inside the binary
    if any(p in sym for p in _TRAJ_IO_PATTERNS):
        return BUCKET_IO_ENGINE, "Trajectory I/O"
    if any(p in sym for p in _SQLITE_PATTERNS):
        return BUCKET_IO_ENGINE, "SQLite"
    if any(p in sym for p in _LUA_PATTERNS):
        return BUCKET_IO_ENGINE, "Lua"

    # 4. Native VP Planning
    for sub, pats in _VP_PLANNING_SUB_RULES:
        if any(p in sym for p in pats):
            return BUCKET_VP_PLANNING, sub

    # 5. Game-Rule Execution
    for sub, pats in _GAME_RULES_SUB_RULES:
        if any(p in sym for p in pats):
            return BUCKET_GAME_RULES, sub

    # 6. Explicit other_runtime: libc / libm / libstdc++ / allocator / unmatched symbols
    if any(k in dso_l for k in _OS_DSO_PATTERNS) or any(p in sym for p in _OS_SYM_PATTERNS):
        return BUCKET_OTHER_RUNTIME, "Allocator / libc / libm"

    return BUCKET_OTHER_RUNTIME, "Unmatched Symbols"


def amdahl_ceiling(pct: float) -> float:
    """Theoretical Amdahl speedup ceiling ``S = 1 / (1 - p)`` for percentage ``pct``."""
    p = max(0.0, min(float(pct) / 100.0, 0.9999))
    return 1.0 / (1.0 - p)


# ---------------------------------------------------------------------------
# Helpers: Stats, Formatting, Paths, Env & Summary Parsing
# ---------------------------------------------------------------------------
def _mean(vals: Sequence[float]) -> float:
    return float(sum(vals) / len(vals)) if vals else 0.0


def _percentile(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(float(v) for v in vals)
    if len(s) == 1:
        return s[0]
    idx = max(0.0, min(1.0, q / 100.0)) * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _fmt_table(headers: Sequence[str], rows: Sequence[Sequence[str]], right_align: Optional[set] = None) -> str:
    right = right_align or set()
    widths = [len(str(h)) for h in headers]
    for r in rows:
        for i, cell in enumerate(r):
            if i < len(widths):
                widths[i] = max(widths[i], len(str(cell)))
    def _row_str(cells: Sequence[str]) -> str:
        parts = []
        for i, c in enumerate(cells):
            s = str(c)
            parts.append(s.rjust(widths[i]) if i in right else s.ljust(widths[i]))
        return " | ".join(parts)
    sep = "-+-".join("-" * w for w in widths)
    lines = [_row_str(headers), sep]
    for r in rows:
        lines.append(_row_str(r))
    return "\n".join(lines)


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def cleanup_orphan_shm(shm_dir: Path) -> int:
    """Clean orphaned ``/dev/shm/civ5-run-<dead_pid>.db*`` and profile scratch dirs."""
    removed = 0
    shm_root = Path("/dev/shm")
    if shm_root.exists():
        for p in shm_root.glob("civ5-run-*.db*"):
            rest = p.name[len("civ5-run-"):]
            pid_s = rest.split(".", 1)[0]
            if pid_s.isdigit() and not _is_pid_alive(int(pid_s)):
                try:
                    p.unlink(missing_ok=True)
                    removed += 1
                except OSError:
                    pass
    if shm_dir.exists():
        for d in shm_dir.glob("prof_*"):
            if not d.is_dir():
                continue
            parts = d.name.split("_")
            pid_s = parts[-2] if len(parts) >= 3 and parts[-2].isdigit() else parts[-1]
            if pid_s.isdigit() and not _is_pid_alive(int(pid_s)):
                try:
                    shutil.rmtree(d, ignore_errors=True)
                    removed += 1
                except OSError:
                    pass
    return removed


def stage_equal_db(db_path: str, game_cwd: str) -> str:
    """Copy ``equal.db`` into ``/dev/shm/equal.db`` when available (eliminates disk I/O)."""
    src_db = Path(db_path) if Path(db_path).is_absolute() else (Path(game_cwd) / db_path)
    if Path("/dev/shm").exists() and src_db.exists():
        shm_db = Path("/dev/shm/equal.db")
        try:
            if not shm_db.exists() or shm_db.stat().st_size != src_db.stat().st_size:
                tmp_db = shm_db.with_suffix(f".db.{os.getpid()}.tmp")
                shutil.copy2(src_db, tmp_db)
                os.replace(tmp_db, shm_db)
            return str(shm_db)
        except OSError:
            pass
    return str(src_db) if src_db.exists() else db_path


def discover_weights(weights_dir: Optional[str]) -> Dict[str, str]:
    """Auto-discover up to all 7 brain ``.cvnn`` weight files under ``weights_dir``."""
    found: Dict[str, str] = {}
    if not weights_dir:
        return found
    wdir = Path(weights_dir).expanduser()
    if not wdir.is_dir():
        return found
    for brain, candidates in BRAIN_WEIGHT_CANDIDATES.items():
        for name in candidates:
            p = wdir / name
            if p.is_file():
                found[brain] = str(p.resolve())
                break
    return found


def build_z_env(seed: int, num_civs: int, temp: float = 0.35) -> Dict[str, str]:
    """Deterministic pure-stdlib 10D personality vector env (zero NumPy/PyTorch required)."""
    rng = random.Random(int(seed) ^ 0x5A5A5A5A)
    order = list(range(len(_ARCHETYPES_10D)))
    rng.shuffle(order)
    env: Dict[str, str] = {"CIV5_NN_TEMP": f"{float(temp):.3f}"}
    z_parts: List[str] = []
    for p in range(max(1, int(num_civs))):
        base = _ARCHETYPES_10D[order[p % len(order)]]
        raw = [rng.gammavariate(max(v * 24.0, 1e-3), 1.0) for v in base]
        s = sum(raw) or 1.0
        zs = ",".join(f"{(v / s):.4f}" for v in raw)
        env[f"CIV5_NN_Z_{p}"] = zs
        z_parts.append(f"{p}:{zs}")
    env["CIV5_NN_Z"] = ";".join(z_parts)
    return env


def build_headless_cmd(
    binary: str,
    db_path: str,
    gdir: Path,
    *,
    map_script: str,
    world_size: str,
    game_speed: str,
    handicap: str,
    players: int,
    minors: int,
    seed: int,
    turns: int,
    save_turn: Optional[int] = None,
    save_out: Optional[Path] = None,
    load_save: Optional[Path] = None,
) -> List[str]:
    """Construct canonical ``civ5-headless`` CLI invocation matching ``coev_actor_fleet``."""
    cmd: List[str] = [
        binary,
        "--db", db_path,
        "--text-db", "",
        "--size", world_size,
        "--speed", game_speed,
        "--handicap", handicap,
        "--players", str(int(players)),
        "--minors", str(int(minors)),
        "--turns", str(int(turns)),
        "--seed", str(int(seed)),
        "--summary", str(gdir / "summary.csv"),
        "--events", str(gdir / "events.csv"),
        "--wars", str(gdir / "wars.csv"),
        "--logs", "",
    ]
    if map_script:
        cmd += ["--map", map_script]
    if save_turn is not None and save_out is not None:
        cmd += ["--save-turn", str(int(save_turn)), "--save-out", str(save_out)]
    if load_save is not None:
        cmd += ["--load-save", str(load_save)]
    return cmd


def build_episode_env(
    weights: Mapping[str, str],
    gdir: Path,
    *,
    seed: int,
    players: int,
    nn_mode: str = "sample",
    nn_mask: Optional[str] = "0xFFFFFFFF",
    logging_on: bool = True,
    include_minors: bool = True,
    temp: float = 0.35,
    minor_temp: float = 0.50,
    mimalloc: str = "",
    include_ld_preload: bool = True,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Build sanitized subprocess env + ``major_z_env`` matching ``coev_actor_fleet``."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
    if include_ld_preload and mimalloc and os.path.exists(mimalloc):
        prev = env.get("LD_PRELOAD", "")
        env["LD_PRELOAD"] = f"{mimalloc}:{prev}" if prev else mimalloc
    if mimalloc and os.path.exists(mimalloc):
        env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
        env["MIMALLOC_PURGE_DELAY"] = "-1"

    z_env = build_z_env(seed=seed, num_civs=players, temp=temp)
    env.update(z_env)

    nn_enabled = nn_mode != "off" and bool(nn_mask) and nn_mask not in ("0", "0x0", "0x00000000")

    # 1. Major brain
    if nn_enabled and weights.get("major"):
        env["CIV5_NN_WEIGHTS"] = weights["major"]
        env["CIV5_NN_MODE"] = nn_mode
        env["CIV5_NN_MASK"] = str(nn_mask)
        env["CIV5_NN_SEED"] = str(int(seed) ^ 0x77777777)
        if logging_on:
            traj = str(gdir / "traj_v2.cvtraj")
            env["CIV5_NN_LOG"] = traj
            env["CIV5_NN_TRAJ"] = traj
    else:
        env["CIV5_NN_MODE"] = "off"

    # 2. City-State & Barbarian brains
    if nn_enabled and include_minors and weights.get("cs"):
        env["CIV5_CS_NN_WEIGHTS"] = weights["cs"]
        env["CIV5_CS_NN_MODE"] = nn_mode
        env["CIV5_CS_NN_TEMP"] = f"{minor_temp:.3f}" if nn_mode == "sample" else "0.000"
        env["CIV5_CS_NN_SEED"] = str(int(seed) ^ 0x11111111)
        if logging_on:
            env["CIV5_CS_NN_LOG"] = str(gdir / "traj_cs.mtr1")
    else:
        env["CIV5_CS_NN_MODE"] = "off"

    if nn_enabled and include_minors and weights.get("barb"):
        env["CIV5_BARB_NN_WEIGHTS"] = weights["barb"]
        env["CIV5_BARB_NN_MODE"] = nn_mode
        env["CIV5_BARB_NN_TEMP"] = f"{minor_temp:.3f}" if nn_mode == "sample" else "0.000"
        env["CIV5_BARB_NN_SEED"] = str(int(seed) ^ 0x22222222)
        if logging_on:
            env["CIV5_BARB_NN_LOG"] = str(gdir / "traj_barb.mtr1")
    else:
        env["CIV5_BARB_NN_MODE"] = "off"

    # 3. Tactical / Diplo / Civics / Econ specialist brains (share major seat mask)
    specialist_specs = (
        ("tact", "CIV5_TACTICAL_NN", "traj_tact.ttraj", 0x33333333),
        ("diplo", "CIV5_DIPLO_NN", "traj_diplo.dtraj", 0x44444444),
        ("civics", "CIV5_CIVICS_NN", "traj_civics.ctraj", 0x55555555),
        ("econ", "CIV5_ECON_NN", "econ.cvtraj", 0x66666666),
    )
    for key, prefix, log_name, xor_salt in specialist_specs:
        if nn_enabled and weights.get(key):
            env[f"{prefix}_WEIGHTS"] = weights[key]
            env[f"{prefix}_MODE"] = nn_mode
            env[f"{prefix}_MASK"] = str(nn_mask)
            env[f"{prefix}_TEMP"] = f"{minor_temp:.3f}" if nn_mode == "sample" else "0.000"
            env[f"{prefix}_SEED"] = str(int(seed) ^ xor_salt)
            if key == "civics":
                env["CIV5_CIVICS_WEIGHTS"] = weights[key]
            if logging_on:
                lp = str(gdir / log_name)
                env[f"{prefix}_LOG"] = lp
                if key == "civics":
                    env["CIV5_CIVICS_LOG"] = lp
        else:
            env[f"{prefix}_MODE"] = "off"

    return env, z_env


def build_local_match_spec(
    *,
    match_id: str,
    seed: int,
    turns: int,
    map_script: str,
    world_size: str,
    game_speed: str,
    handicap: str,
    players: int,
    minors: int,
    mask_int: int,
    weights: Mapping[str, str],
    logging_on: bool,
    include_minors: bool,
) -> Dict[str, Any]:
    """Build a ``coev_episode_parser``-compatible ``match_spec`` for local-sink preparsing."""
    def _pol(role: str, key: str, with_mask: bool = False) -> Dict[str, Any]:
        active = bool(weights.get(key)) and (include_minors or key not in ("cs", "barb"))
        d: Dict[str, Any] = {
            "id": f"profile_{role}",
            "version": 1,
            "mode": "sample" if active else "off",
        }
        if with_mask:
            d["mask"] = mask_int
        return d

    return {
        "match_id": match_id,
        "bucket": "latest_coev",
        "seed": int(seed),
        "turns": int(turns),
        "map": map_script,
        "size": world_size,
        "speed": game_speed,
        "handicap": handicap,
        "handicap_pct": 100,
        "players": int(players),
        "minors": int(minors),
        "eval_only": not logging_on,
        "freeze_minors": not logging_on,
        "freeze_cs_barb": (not logging_on) or (not include_minors),
        "major_policy": _pol("major", "major", with_mask=True),
        "cs_policy": _pol("cs", "cs"),
        "barb_policy": _pol("barb", "barb"),
        "tact_policy": _pol("tact", "tact", with_mask=True),
        "diplo_policy": _pol("diplo", "diplo", with_mask=True),
        "civics_policy": _pol("civics", "civics", with_mask=True),
        "econ_policy": _pol("econ", "econ", with_mask=True),
    }


def read_actual_turns(summary_csv: Path, stdout_path: Path, fallback_turns: int) -> Tuple[int, bool]:
    """Read actual simulated turns + true-victory flag from ``summary.csv`` / ``stdout.txt``."""
    max_turn = 0
    true_vic = False
    if stdout_path.is_file():
        try:
            txt = stdout_path.read_text(encoding="utf-8", errors="ignore")
            m = _GAME_OVER_RE.search(txt)
            if m:
                max_turn = max(max_turn, int(m.group(1)))
                vtype = int(m.group(3))
                if vtype > 0:
                    true_vic = True
        except OSError:
            pass
    if summary_csv.is_file():
        try:
            with summary_csv.open("r", encoding="utf-8", errors="ignore", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    t_raw = row.get("turn") or row.get("Turn")
                    if t_raw is not None and t_raw != "":
                        try:
                            max_turn = max(max_turn, int(float(t_raw)))
                        except ValueError:
                            pass
        except OSError:
            pass
    return (max_turn if max_turn > 0 else int(fallback_turns)), true_vic


def measure_episode_io(gdir: Path) -> Tuple[int, Dict[str, int]]:
    """Measure total bytes written into the episode ``/dev/shm`` dir by artifact class."""
    by_type: Dict[str, int] = {
        "cvtraj": 0,
        "ttraj": 0,
        "dtraj": 0,
        "ctraj": 0,
        "etraj": 0,
        "mtr1": 0,
        "csv": 0,
        "other": 0,
    }
    total = 0
    if not gdir.is_dir():
        return 0, by_type
    for p in gdir.iterdir():
        if not p.is_file():
            continue
        try:
            sz = int(p.stat().st_size)
        except OSError:
            continue
        total += sz
        name = p.name.lower()
        if name.endswith(".etraj") or name == "econ.cvtraj":
            by_type["etraj"] += sz
        elif name.endswith(".cvtraj"):
            by_type["cvtraj"] += sz
        elif name.endswith(".ttraj"):
            by_type["ttraj"] += sz
        elif name.endswith(".dtraj"):
            by_type["dtraj"] += sz
        elif name.endswith(".ctraj"):
            by_type["ctraj"] += sz
        elif name.endswith(".mtr1"):
            by_type["mtr1"] += sz
        elif name.endswith(".csv"):
            by_type["csv"] += sz
        else:
            by_type["other"] += sz
    return total, by_type


# ---------------------------------------------------------------------------
# Picklable Single-Episode Worker (Safe for ProcessPoolExecutor)
# ---------------------------------------------------------------------------
def _run_episode_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    """Execute one ``civ5-headless`` episode in ``/dev/shm``, measure I/O and COEV1BIN parse."""
    shm_dir = Path(task["shm_dir"])
    shm_dir.mkdir(parents=True, exist_ok=True)
    tag = str(task["tag"])
    gdir = shm_dir / f"prof_{tag}_{os.getpid()}_{task['idx']}"
    keep_dir = bool(task.get("keep_dir", False))
    logging_on = bool(task.get("logging_on", True))
    run_preparse = bool(task.get("run_preparse", False))

    t_start = time.perf_counter()
    sim_sec = 0.0
    parse_sec = 0.0
    io_bytes = 0
    io_breakdown: Dict[str, int] = {}
    coev1_bytes = 0
    parse_ok = False
    parse_err: Optional[str] = None
    rc = -1
    timed_out = False
    actual_turns = 0
    true_vic = False

    try:
        gdir.mkdir(parents=True, exist_ok=True)
        weights: Dict[str, str] = dict(task.get("weights") or {})
        env, z_env = build_episode_env(
            weights,
            gdir,
            seed=int(task["seed"]),
            players=int(task["players"]),
            nn_mode=str(task.get("nn_mode", "sample")),
            nn_mask=task.get("nn_mask"),
            logging_on=logging_on,
            include_minors=bool(task.get("include_minors", True)),
            mimalloc=str(task.get("mimalloc", "")),
        )
        spec = build_local_match_spec(
            match_id=f"{tag}_{task['idx']}",
            seed=int(task["seed"]),
            turns=int(task["turns"]),
            map_script=str(task["map_script"]),
            world_size=str(task["world_size"]),
            game_speed=str(task["game_speed"]),
            handicap=str(task["handicap"]),
            players=int(task["players"]),
            minors=int(task["minors"]),
            mask_int=int(task.get("mask_int", -1)),
            weights=weights,
            logging_on=logging_on,
            include_minors=bool(task.get("include_minors", True)),
        )
        if logging_on or run_preparse:
            (gdir / "match_spec.json").write_text(json.dumps(spec), encoding="utf-8")
            job_meta = {
                "match_id": spec["match_id"],
                "seed": int(task["seed"]),
                "map": str(task["map_script"]),
                "turns": int(task["turns"]),
                "handicap": str(task["handicap"]),
                "handicap_pct": 100,
                "players": int(task["players"]),
                "minors": int(task["minors"]),
                "env": z_env,
            }
            (gdir / "job.json").write_text(json.dumps(job_meta), encoding="utf-8")

        save_out = Path(task["save_out"]) if task.get("save_out") else None
        load_save = Path(task["load_save"]) if task.get("load_save") else None
        cmd = build_headless_cmd(
            str(task["binary"]),
            str(task["db_path"]),
            gdir,
            map_script=str(task["map_script"]),
            world_size=str(task["world_size"]),
            game_speed=str(task["game_speed"]),
            handicap=str(task["handicap"]),
            players=int(task["players"]),
            minors=int(task["minors"]),
            seed=int(task["seed"]),
            turns=int(task["turns"]),
            save_turn=task.get("save_turn"),
            save_out=save_out,
            load_save=load_save,
        )

        stdout_path = gdir / "stdout.txt"
        t_sim0 = time.perf_counter()
        try:
            with stdout_path.open("wb") as out_f:
                proc = subprocess.run(
                    cmd,
                    cwd=str(task["game_cwd"]),
                    stdout=out_f,
                    stderr=subprocess.DEVNULL,
                    env=env,
                    timeout=int(task["timeout"]),
                )
            rc = int(proc.returncode)
        except subprocess.TimeoutExpired:
            timed_out = True
            rc = 124
        except OSError:
            rc = 127
        sim_sec = time.perf_counter() - t_sim0

        io_bytes, io_breakdown = measure_episode_io(gdir)
        actual_turns, true_vic = read_actual_turns(
            gdir / "summary.csv", stdout_path, int(task["turns"])
        )

        if (
            rc == 0
            and logging_on
            and run_preparse
            and _pack_episode_coev1 is not None
            and (gdir / "summary.csv").is_file()
        ):
            t_p0 = time.perf_counter()
            try:
                blob = _pack_episode_coev1(gdir, spec)
                parse_sec = time.perf_counter() - t_p0
                if blob is not None:
                    coev1_bytes = len(blob)
                    parse_ok = True
                else:
                    parse_err = "pack_episode_coev1 returned None"
            except Exception as exc:
                parse_sec = time.perf_counter() - t_p0
                parse_err = f"{type(exc).__name__}: {exc}"
    finally:
        if not keep_dir:
            shutil.rmtree(gdir, ignore_errors=True)
        if timed_out or rc != 0:
            cleanup_orphan_shm(shm_dir)

    t_end = time.perf_counter()
    return {
        "idx": int(task["idx"]),
        "seed": int(task["seed"]),
        "map": str(task["map_script"]),
        "target_turns": int(task["turns"]),
        "actual_turns": int(actual_turns),
        "true_victory": bool(true_vic),
        "rc": int(rc),
        "sim_sec": round(sim_sec, 4),
        "parse_sec": round(parse_sec, 4),
        "total_sec": round(t_end - t_start, 4),
        "io_bytes": int(io_bytes),
        "io_breakdown": io_breakdown,
        "coev1_bytes": int(coev1_bytes),
        "parse_ok": bool(parse_ok),
        "parse_err": parse_err,
        "t_start": t_start,
        "t_end": t_end,
    }


# ---------------------------------------------------------------------------
# Stage 1: Turn-Band Timing Benchmark Across Binaries
# ---------------------------------------------------------------------------
def run_stage_bands(
    *,
    binaries: Sequence[Tuple[str, str]],
    bands: Sequence[Tuple[int, int]],
    maps: Sequence[str],
    seeds: Sequence[int],
    band_mode: str,
    nn_mode: str,
    logging_on: bool,
    common: Dict[str, Any],
) -> Dict[str, Any]:
    """Run matched seeds across binaries and measure cumulative + per-band deltas."""
    print("\n" + "=" * 88)
    print("STAGE 1: TURN-BAND TIMING BENCHMARK (Matched Seeds Across Binaries)")
    print("=" * 88)

    horizons = sorted({end for _, end in bands})
    raw_results: Dict[str, List[Dict[str, Any]]] = {}
    band_summary: Dict[str, Dict[str, Any]] = {}

    for bin_name, bin_path in binaries:
        bin_rows: List[Dict[str, Any]] = []
        print(f"  Running binary [{bin_name}] ({bin_path}) | mode={band_mode} | seeds={len(seeds)} x maps={len(maps)} ...")
        idx = 0
        for map_script in maps:
            for seed in seeds:
                prev_snap: Optional[Path] = None
                cum_times: Dict[int, Tuple[float, int, int]] = {0: (0.0, 0, 0)}
                snap_dir = Path(common["shm_dir"]) / f"snaps_{bin_name}_{os.getpid()}_{seed}"
                if band_mode == "chain":
                    snap_dir.mkdir(parents=True, exist_ok=True)
                try:
                    for h in horizons:
                        idx += 1
                        save_out = (snap_dir / f"t{h}.civ5snap") if (band_mode == "chain" and h < horizons[-1]) else None
                        task = {
                            **common,
                            "binary": bin_path,
                            "tag": f"band_{bin_name}_t{h}",
                            "idx": idx,
                            "map_script": map_script,
                            "seed": seed,
                            "turns": h + 1 if save_out is not None else h,
                            "nn_mode": nn_mode,
                            "nn_mask": "0xFFFFFFFF" if nn_mode != "off" else None,
                            "mask_int": -1 if nn_mode != "off" else 0,
                            "logging_on": logging_on,
                            "include_minors": nn_mode != "off",
                            "run_preparse": False,
                            "save_turn": h if save_out is not None else None,
                            "save_out": str(save_out) if save_out is not None else None,
                            "load_save": str(prev_snap) if (band_mode == "chain" and prev_snap is not None) else None,
                        }
                        res = _run_episode_worker(task)
                        bin_rows.append(res)
                        if band_mode == "chain":
                            prev_total = cum_times[max(cum_times.keys())][0]
                            cum_times[h] = (prev_total + res["sim_sec"], res["actual_turns"], res["rc"])
                            if save_out is not None and save_out.is_file():
                                prev_snap = save_out
                        else:
                            cum_times[h] = (res["sim_sec"], res["actual_turns"], res["rc"])
                finally:
                    if snap_dir.exists():
                        shutil.rmtree(snap_dir, ignore_errors=True)

                # Attach per-band deltas for this (map, seed)
                for a, b in bands:
                    ta, turns_a, rca = cum_times.get(a, (0.0, 0, 0))
                    tb, turns_b, rcb = cum_times.get(b, (0.0, 0, -1))
                    delta_s = max(0.0, tb - ta)
                    band_turns = max(0, min(turns_b, b) - min(turns_a, a))
                    bin_rows.append(
                        {
                            "record_type": "band_delta",
                            "binary": bin_name,
                            "map": map_script,
                            "seed": seed,
                            "band": f"T{a}-{b}",
                            "delta_sec": round(delta_s, 4),
                            "band_turns": band_turns,
                            "ms_per_turn": round((delta_s * 1000.0) / band_turns, 2) if band_turns > 0 else 0.0,
                            "ok": (rca == 0 and rcb == 0),
                        }
                    )
        raw_results[bin_name] = bin_rows

        # Aggregate per-band and per-horizon stats for this binary
        b_stats: Dict[str, Any] = {"binary": bin_path, "bands": {}, "cumulative": {}}
        for a, b in bands:
            label = f"T{a}-{b}"
            deltas = [
                r for r in bin_rows
                if r.get("record_type") == "band_delta" and r["band"] == label and r["ok"]
            ]
            d_secs = [float(r["delta_sec"]) for r in deltas]
            d_ms = [float(r["ms_per_turn"]) for r in deltas if r["band_turns"] > 0]
            b_stats["bands"][label] = {
                "n": len(deltas),
                "mean_sec": round(_mean(d_secs), 3),
                "p50_sec": round(_percentile(d_secs, 50), 3),
                "mean_ms_per_turn": round(_mean(d_ms), 2),
            }
        for h in horizons:
            runs = [
                r for r in bin_rows
                if r.get("record_type") != "band_delta" and r["target_turns"] in (h, h + 1) and r["rc"] == 0
            ]
            s_secs = [float(r["sim_sec"]) for r in runs]
            a_turns = [float(r["actual_turns"]) for r in runs]
            b_stats["cumulative"][f"T{h}"] = {
                "n": len(runs),
                "mean_sec": round(_mean(s_secs), 3),
                "p50_sec": round(_percentile(s_secs, 50), 3),
                "mean_actual_turns": round(_mean(a_turns), 1),
            }
        band_summary[bin_name] = b_stats

    # Compute speedups relative to first binary (baseline)
    base_name = binaries[0][0]
    speedups: Dict[str, Dict[str, float]] = {}
    for bin_name, _ in binaries:
        speedups[bin_name] = {}
        for a, b in bands:
            label = f"T{a}-{b}"
            base_s = band_summary[base_name]["bands"][label]["mean_sec"]
            cand_s = band_summary[bin_name]["bands"][label]["mean_sec"]
            speedups[bin_name][label] = round(base_s / cand_s, 3) if cand_s > 0 else 0.0
        top_h = f"T{horizons[-1]}"
        base_t = band_summary[base_name]["cumulative"][top_h]["mean_sec"]
        cand_t = band_summary[bin_name]["cumulative"][top_h]["mean_sec"]
        speedups[bin_name][f"TOTAL_{top_h}"] = round(base_t / cand_t, 3) if cand_t > 0 else 0.0

    # Print comparison table
    headers = ["Turn Band"]
    for bin_name, _ in binaries:
        headers.append(f"{bin_name} (s | ms/t)")
        if bin_name != base_name:
            headers.append(f"{bin_name} vs {base_name}")
    table_rows: List[List[str]] = []
    for a, b in bands:
        label = f"T{a}-{b}"
        row = [label]
        for bin_name, _ in binaries:
            st = band_summary[bin_name]["bands"][label]
            row.append(f"{st['mean_sec']:6.2f}s | {st['mean_ms_per_turn']:6.1f}")
            if bin_name != base_name:
                sp = speedups[bin_name][label]
                pct = (sp - 1.0) * 100.0 if sp > 0 else 0.0
                row.append(f"{sp:5.2f}x ({pct:+5.1f}%)")
        table_rows.append(row)

    top_h = f"T{horizons[-1]}"
    tot_row = [f"TOTAL ({top_h})"]
    for bin_name, _ in binaries:
        st = band_summary[bin_name]["cumulative"][top_h]
        denom_turns = st["mean_actual_turns"] if st.get("mean_actual_turns", 0) > 0 else float(horizons[-1])
        ms_t = (st["mean_sec"] * 1000.0) / max(denom_turns, 1.0)
        tot_row.append(f"{st['mean_sec']:6.2f}s | {ms_t:6.1f}")
        if bin_name != base_name:
            sp = speedups[bin_name][f"TOTAL_{top_h}"]
            pct = (sp - 1.0) * 100.0 if sp > 0 else 0.0
            tot_row.append(f"{sp:5.2f}x ({pct:+5.1f}%)")
    table_rows.append(tot_row)
    print(_fmt_table(headers, table_rows, right_align=set(range(1, len(headers)))))
    comparison_note = (
        "Note: `clean` has identical gameplay to `w9d` (except bugfixes), isolating pure compute speedup; "
        "`w11` also changes heuristics, so free-running wall times reflect BOTH compute speed AND "
        "game-length/trajectory changes (inspect ms/turn and actual_turns alongside wall time)."
    )
    print(f"  {comparison_note}")

    return {
        "baseline": base_name,
        "mode": band_mode,
        "bands": [f"T{a}-{b}" for a, b in bands],
        "comparison_note": comparison_note,
        "summary": band_summary,
        "speedups_vs_baseline": speedups,
        "raw": raw_results,
    }


# ---------------------------------------------------------------------------
# Stage 2: `perf record` + `perf report` Bucketing & Amdahl Ceiling
# ---------------------------------------------------------------------------
_PERF_TAG_RE = re.compile(r"^\[.\]\s+")
_PERF_SAMPLES_RE = re.compile(r"#\s*Samples:\s*([0-9.]+[KMG]?)", re.IGNORECASE)
_PERF_EVENTS_RE = re.compile(r"#\s*Event count\s*\(approx\.\):\s*(\d+)", re.IGNORECASE)
_PERF_WS_SELF_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)%\s+(\S+)\s+(\[.\]\s+.*)$")
_PERF_WS_CHILD_RE = re.compile(
    r"^\s*([0-9]+(?:\.[0-9]+)?)%\s+([0-9]+(?:\.[0-9]+)?)%\s+(\S+)\s+(\[.\]\s+.*)$"
)


def parse_perf_report_stdio(
    text: str,
    *,
    has_children: bool = False,
) -> Dict[str, Any]:
    """Parse ``perf report --stdio`` (tab-delimited or whitespace fallback) into structured rows."""
    samples_str = ""
    event_count = 0
    rows: List[Dict[str, Any]] = []

    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            m_s = _PERF_SAMPLES_RE.search(s)
            if m_s:
                samples_str = m_s.group(1)
            m_e = _PERF_EVENTS_RE.search(s)
            if m_e:
                event_count = int(m_e.group(1))
            continue

        pct_self = 0.0
        pct_children = 0.0
        dso = ""
        symbol = ""

        if "\t" in line:
            parts = [p.strip() for p in line.split("\t")]
            try:
                if has_children and len(parts) >= 4:
                    pct_children = float(parts[0].rstrip("%"))
                    pct_self = float(parts[1].rstrip("%"))
                    dso = parts[2]
                    symbol = _PERF_TAG_RE.sub("", parts[3])
                elif (not has_children) and len(parts) >= 3:
                    pct_self = float(parts[0].rstrip("%"))
                    dso = parts[1]
                    symbol = _PERF_TAG_RE.sub("", parts[2])
                else:
                    continue
            except ValueError:
                continue
        else:
            if has_children:
                m = _PERF_WS_CHILD_RE.match(line)
                if not m:
                    continue
                pct_children = float(m.group(1))
                pct_self = float(m.group(2))
                dso = m.group(3)
                symbol = _PERF_TAG_RE.sub("", m.group(4).strip())
            else:
                m = _PERF_WS_SELF_RE.match(line)
                if not m:
                    continue
                pct_self = float(m.group(1))
                dso = m.group(2)
                symbol = _PERF_TAG_RE.sub("", m.group(3).strip())

        major, sub = classify_perf_symbol(symbol, dso)
        rows.append(
            {
                "self_pct": pct_self,
                "children_pct": pct_children if has_children else pct_self,
                "dso": dso,
                "symbol": symbol,
                "major_bucket": major,
                "sub_bucket": sub,
            }
        )

    return {
        "samples": samples_str,
        "event_count": event_count,
        "rows": rows,
    }


def aggregate_perf_buckets(
    self_rows: Sequence[Mapping[str, Any]],
    wall_sec: float,
) -> Dict[str, Any]:
    """Aggregate strictly non-overlapping exclusive (``--no-children``) samples summing to 100.0%."""
    major_totals: Dict[str, float] = {b: 0.0 for b in MAJOR_BUCKET_ORDER}
    sub_totals: Dict[Tuple[str, str], float] = defaultdict(float)
    unmatched_syms: List[Dict[str, Any]] = []

    for r in self_rows:
        pct = float(r["self_pct"])
        maj = str(r["major_bucket"])
        sub = str(r["sub_bucket"])
        major_totals[maj] = major_totals.get(maj, 0.0) + pct
        sub_totals[(maj, sub)] += pct
        if maj == BUCKET_OTHER_RUNTIME and sub == "Unmatched Symbols":
            unmatched_syms.append(dict(r))

    raw_sum = sum(major_totals.values())
    residual_tail = 0.0
    if raw_sum > 0.0 and raw_sum < 100.0:
        # Fold sub-threshold (<0.01% perf report cutoff) residual into explicit other_runtime so total = 100.0%
        residual_tail = 100.0 - raw_sum
        major_totals[BUCKET_OTHER_RUNTIME] += residual_tail
        sub_totals[(BUCKET_OTHER_RUNTIME, "Sub-Cutoff Tail (<0.01%)")] += residual_tail
    elif raw_sum > 100.0:
        # Normalize minor perf rounding drift (>100.0%) back to exact 100.0%
        scale = 100.0 / raw_sum
        for b in major_totals:
            major_totals[b] *= scale
        for k in list(sub_totals.keys()):
            sub_totals[k] *= scale

    total_pct = sum(major_totals.values())
    major_out: Dict[str, Dict[str, Any]] = {}
    for b in MAJOR_BUCKET_ORDER:
        pct = major_totals.get(b, 0.0)
        major_out[b] = {
            "self_pct": round(pct, 2),
            "est_sec": round(wall_sec * pct / 100.0, 3),
            "amdahl_ceiling": round(amdahl_ceiling(pct), 3),
            "amdahl_50pct_cut": round(amdahl_ceiling(pct * 0.5), 3),
        }

    sub_out: List[Dict[str, Any]] = []
    for (maj, sub), pct in sorted(sub_totals.items(), key=lambda kv: kv[1], reverse=True):
        sub_out.append(
            {
                "major_bucket": maj,
                "sub_bucket": sub,
                "self_pct": round(pct, 2),
                "est_sec": round(wall_sec * pct / 100.0, 3),
                "amdahl_ceiling": round(amdahl_ceiling(pct), 3),
            }
        )

    unmatched_syms.sort(key=lambda r: float(r["self_pct"]), reverse=True)
    return {
        "raw_reported_pct": round(raw_sum, 2),
        "residual_tail_pct": round(residual_tail, 2),
        "total_pct": round(total_pct, 2),
        "major_buckets": major_out,
        "sub_buckets": sub_out,
        "top_unmatched_symbols": unmatched_syms[:10],
    }


def _run_perf_single_game(
    *,
    binary: str,
    turns: int,
    seed: int,
    map_script: str,
    freq: int,
    preferred_cg: str,
    logging_on: bool,
    keep_perf_data: bool,
    common: Dict[str, Any],
) -> Dict[str, Any]:
    """Record ``perf`` profile for one game with automatic ``dwarf -> fp -> none`` fallback."""
    perf_bin = shutil.which("perf")
    if not perf_bin:
        return {
            "turns": turns,
            "ok": False,
            "error": "`perf` binary not found in PATH (install linux-tools-common / linux-tools-$(uname -r))",
        }

    shm_dir = Path(common["shm_dir"])
    gdir = shm_dir / f"prof_perf_t{turns}_{os.getpid()}"
    perf_data = gdir / f"perf_t{turns}.data"

    fallback_chain: List[str]
    if preferred_cg == "dwarf":
        fallback_chain = ["dwarf", "fp", "none"]
    elif preferred_cg == "fp":
        fallback_chain = ["fp", "none"]
    else:
        fallback_chain = ["none"]

    weights: Dict[str, str] = dict(common.get("weights") or {})
    mimalloc = str(common.get("mimalloc", ""))
    used_cg = ""
    wall_sec = 0.0
    actual_turns = turns
    rc = -1
    last_stderr = ""

    try:
        gdir.mkdir(parents=True, exist_ok=True)
        # Keep LD_PRELOAD out of `perf`'s own env; inject via `env LD_PRELOAD=...` for child only
        env, _ = build_episode_env(
            weights,
            gdir,
            seed=seed,
            players=int(common["players"]),
            nn_mode="sample",
            nn_mask="0xFFFFFFFF",
            logging_on=logging_on,
            include_minors=True,
            mimalloc=mimalloc,
            include_ld_preload=False,
        )
        child_cmd = build_headless_cmd(
            binary,
            str(common["db_path"]),
            gdir,
            map_script=map_script,
            world_size=str(common["world_size"]),
            game_speed=str(common["game_speed"]),
            handicap=str(common["handicap"]),
            players=int(common["players"]),
            minors=int(common["minors"]),
            seed=seed,
            turns=turns,
        )
        if mimalloc and os.path.exists(mimalloc):
            wrapped_child = ["env", f"LD_PRELOAD={mimalloc}", *child_cmd]
        else:
            wrapped_child = child_cmd

        for cg in fallback_chain:
            if perf_data.exists():
                perf_data.unlink(missing_ok=True)
            perf_cmd = [perf_bin, "record", "-F", str(int(freq))]
            if cg == "dwarf":
                perf_cmd += ["-g", "--call-graph", "dwarf"]
            elif cg == "fp":
                perf_cmd += ["-g", "--call-graph", "fp"]
            perf_cmd += ["-o", str(perf_data), "--", *wrapped_child]

            stdout_p = gdir / "stdout.txt"
            t0 = time.perf_counter()
            with stdout_p.open("wb") as out_f:
                proc = subprocess.run(
                    perf_cmd,
                    cwd=str(common["game_cwd"]),
                    stdout=out_f,
                    stderr=subprocess.PIPE,
                    env=env,
                    timeout=int(common["timeout"]),
                )
            wall_sec = time.perf_counter() - t0
            rc = int(proc.returncode)
            last_stderr = proc.stderr.decode("utf-8", errors="ignore").strip()
            if rc == 0 and perf_data.is_file() and perf_data.stat().st_size > 4096:
                used_cg = cg
                actual_turns, _ = read_actual_turns(gdir / "summary.csv", stdout_p, turns)
                break
            print(
                f"    [perf] T{turns} call-graph={cg} failed (rc={rc}); trying next fallback...",
                file=sys.stderr,
                flush=True,
            )

        if not used_cg:
            hint = ""
            if "paranoid" in last_stderr.lower() or "permission" in last_stderr.lower():
                hint = " (hint: sudo sysctl -w kernel.perf_event_paranoid=-1 kernel.kptr_restrict=0)"
            return {
                "turns": turns,
                "ok": False,
                "rc": rc,
                "error": f"perf record failed across {fallback_chain}: {last_stderr[:300]}{hint}",
            }

        # 1. Exclusive (--no-children) report
        rep_self_cmd = [
            perf_bin, "report", "--stdio", "--no-children",
            "--percent-limit", "0.01", "--sort", "dso,symbol",
            "-t", "\t", "-i", str(perf_data),
        ]
        rep_self = subprocess.run(
            rep_self_cmd, capture_output=True, text=True, timeout=180
        )
        parsed_self = parse_perf_report_stdio(rep_self.stdout, has_children=False)

        # 2. Inclusive (--children) report (when call-graph recorded)
        parsed_child: Dict[str, Any] = {"samples": "", "event_count": 0, "rows": []}
        if used_cg != "none":
            rep_child_cmd = [
                perf_bin, "report", "--stdio", "--children",
                "--percent-limit", "0.10", "--sort", "dso,symbol",
                "-t", "\t", "-i", str(perf_data),
            ]
            rep_child = subprocess.run(
                rep_child_cmd, capture_output=True, text=True, timeout=180
            )
            parsed_child = parse_perf_report_stdio(rep_child.stdout, has_children=True)

        agg = aggregate_perf_buckets(parsed_self["rows"], wall_sec=wall_sec)
        top_self = sorted(
            parsed_self["rows"], key=lambda r: float(r["self_pct"]), reverse=True
        )[:15]
        top_children = sorted(
            parsed_child["rows"], key=lambda r: float(r["children_pct"]), reverse=True
        )[:15]

        saved_perf_path: Optional[str] = None
        if keep_perf_data and perf_data.is_file():
            dst = Path("runs") / f"perf_t{turns}_{used_cg}.data"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(perf_data, dst)
            saved_perf_path = str(dst)

        return {
            "turns": turns,
            "actual_turns": actual_turns,
            "ok": True,
            "wall_sec": round(wall_sec, 3),
            "ms_per_turn": round((wall_sec * 1000.0) / max(actual_turns, 1), 2),
            "call_graph": used_cg,
            "freq_hz": freq,
            "samples": parsed_self["samples"],
            "event_count": parsed_self["event_count"],
            "perf_data_path": saved_perf_path,
            "buckets": agg,
            "top_self_symbols": top_self,
            "top_children_symbols": top_children,
        }
    finally:
        shutil.rmtree(gdir, ignore_errors=True)


def run_stage_perf(
    *,
    binary: str,
    perf_turns: Sequence[int],
    seed: int,
    map_script: str,
    freq: int,
    preferred_cg: str,
    logging_on: bool,
    keep_perf_data: bool,
    common: Dict[str, Any],
) -> Dict[str, Any]:
    """Run ``perf`` CPU profiling on T200 and T360 games and print bucket + Amdahl tables."""
    print("\n" + "=" * 88)
    print("STAGE 2: CPU PROFILE (`perf record`) BUCKETS & AMDAHL SPEEDUP CEILINGS")
    print("=" * 88)

    profiles: Dict[str, Any] = {}
    for t in perf_turns:
        label = f"T{t}"
        print(f"  Profiling {label} (seed={seed}, map={map_script}, freq={freq}Hz, cg={preferred_cg}) ...")
        prof = _run_perf_single_game(
            binary=binary,
            turns=t,
            seed=seed,
            map_script=map_script,
            freq=freq,
            preferred_cg=preferred_cg,
            logging_on=logging_on,
            keep_perf_data=keep_perf_data,
            common=common,
        )
        profiles[label] = prof
        if not prof.get("ok"):
            print(f"  [WARN] {label} perf failed: {prof.get('error')}")
            continue

        binfo = prof["buckets"]
        print(
            f"\n  {label} Profile (STRICTLY NON-OVERLAPPING --no-children Self %): "
            f"wall={prof['wall_sec']:.2f}s ({prof['ms_per_turn']:.1f} ms/t) "
            f"| cg={prof['call_graph']} | samples={prof['samples']} "
            f"| raw={binfo['raw_reported_pct']:.1f}% + tail={binfo['residual_tail_pct']:.1f}% = {binfo['total_pct']:.1f}%"
        )
        maj_rows = []
        for bname in MAJOR_BUCKET_ORDER:
            mb = binfo["major_buckets"][bname]
            maj_rows.append(
                [
                    bname,
                    f"{mb['self_pct']:6.2f}%",
                    f"{mb['est_sec']:6.2f}s",
                    f"{mb['amdahl_ceiling']:6.2f}x",
                    f"{mb['amdahl_50pct_cut']:6.2f}x",
                ]
            )
        maj_rows.append(
            [
                "TOTAL (non-overlapping)",
                f"{binfo['total_pct']:6.2f}%",
                f"{prof['wall_sec']:6.2f}s",
                "-",
                "-",
            ]
        )
        print(
            _fmt_table(
                ["Major Bucket (Self)", "Self %", "Est Sec", "Amdahl 1/(1-p)", "If -50% Cut"],
                maj_rows,
                right_align={1, 2, 3, 4},
            )
        )

        # Sub-bucket breakdown (top 18, strictly non-overlapping self %)
        sub_rows = []
        for sb in binfo["sub_buckets"][:18]:
            if sb["self_pct"] < 0.15:
                continue
            sub_rows.append(
                [
                    sb["major_bucket"],
                    sb["sub_bucket"],
                    f"{sb['self_pct']:6.2f}%",
                    f"{sb['est_sec']:6.2f}s",
                    f"{sb['amdahl_ceiling']:6.2f}x",
                ]
            )
        if sub_rows:
            print(f"\n  {label} Sub-Bucket Breakdown (Non-Overlapping Self >= 0.15%):")
            print(
                _fmt_table(
                    ["Category", "Sub-Bucket", "Self %", "Est Sec", "Amdahl 1/(1-p)"],
                    sub_rows,
                    right_align={2, 3, 4},
                )
            )

        # Top 10 self symbols
        top_s_rows = [
            [
                f"{r['self_pct']:5.2f}%",
                r["sub_bucket"],
                r["symbol"][:62],
            ]
            for r in prof["top_self_symbols"][:10]
        ]
        if top_s_rows:
            print(f"\n  {label} Top 10 Exclusive (Self) Symbols:")
            print(_fmt_table(["Self %", "Sub-Bucket", "Symbol"], top_s_rows, right_align={0}))

        # Separate diagnostic table: Inclusive (--children) call roots (OVERLAPPING — sums > 100%)
        top_c_rows = [
            [
                f"{r['children_pct']:5.2f}%",
                f"{r['self_pct']:5.2f}%",
                r["sub_bucket"],
                r["symbol"][:54],
            ]
            for r in prof["top_children_symbols"][:10]
        ]
        if top_c_rows:
            print(
                f"\n  {label} Diagnostic: Top 10 Inclusive (--children) Call Roots "
                f"[OVERLAPPING — call-stack inclusive, DO NOT SUM]:"
            )
            print(
                _fmt_table(
                    ["Incl % (ovlp)", "Self %", "Sub-Bucket", "Symbol"],
                    top_c_rows,
                    right_align={0, 1},
                )
            )

    return {"binary": binary, "profiles": profiles}


# ---------------------------------------------------------------------------
# Stage 3: Seat Comparison (0 NN vs 1 NN vs 3 NN vs 6 NN)
# ---------------------------------------------------------------------------
def _ols_linear_fit(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, float]:
    """Ordinary least squares fit ``y = intercept + slope * x`` with ``R^2``."""
    n = len(xs)
    if n < 2:
        return {"intercept": ys[0] if ys else 0.0, "slope": 0.0, "r2": 0.0}
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if sxx <= 1e-12:
        return {"intercept": my, "slope": 0.0, "r2": 0.0}
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 1.0
    return {"intercept": round(intercept, 4), "slope": round(slope, 4), "r2": round(r2, 4)}


def run_stage_seats(
    *,
    binary: str,
    seat_turns: Sequence[int],
    seat_configs: Sequence[int],
    maps: Sequence[str],
    seeds: Sequence[int],
    logging_on: bool,
    include_minors: bool,
    common: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare 0 / 1 / 3 / 6 NN seats on identical seeds & turns."""
    print("\n" + "=" * 88)
    print("STAGE 3: SEAT SCALING BENCHMARK (0 NN Pure VP vs 1v5 vs 3v3 vs 6 NN)")
    print("=" * 88)

    out_by_turn: Dict[str, Any] = {}
    idx = 0

    for turns in seat_turns:
        t_label = f"T{turns}"
        per_seat: Dict[str, Any] = {}
        print(f"\n  Horizon {t_label} | seeds={len(seeds)} x maps={len(maps)} | logging={'on' if logging_on else 'off'} | minors={'on' if include_minors else 'off'}")

        for k in seat_configs:
            label, mask_str, mask_int = SEAT_MASKS.get(
                k, (f"{k} NN seats", hex((1 << k) - 1) if k > 0 else None, (1 << k) - 1)
            )
            runs: List[Dict[str, Any]] = []
            for map_script in maps:
                for seed in seeds:
                    idx += 1
                    task = {
                        **common,
                        "binary": binary,
                        "tag": f"seat{k}_t{turns}",
                        "idx": idx,
                        "map_script": map_script,
                        "seed": seed,
                        "turns": turns,
                        "nn_mode": "off" if k == 0 else "sample",
                        "nn_mask": mask_str,
                        "mask_int": mask_int,
                        "logging_on": logging_on and (k > 0),
                        "include_minors": include_minors and (k > 0),
                        "run_preparse": False,
                    }
                    runs.append(_run_episode_worker(task))
            ok_runs = [r for r in runs if r["rc"] == 0]
            sims = [float(r["sim_sec"]) for r in ok_runs]
            ms_ts = [(float(r["sim_sec"]) * 1000.0) / max(int(r["actual_turns"]), 1) for r in ok_runs]
            per_seat[str(k)] = {
                "nn_seats": k,
                "label": label,
                "mask": mask_str,
                "n_ok": len(ok_runs),
                "n_total": len(runs),
                "mean_sec": round(_mean(sims), 3),
                "p50_sec": round(_percentile(sims, 50), 3),
                "mean_ms_per_turn": round(_mean(ms_ts), 2),
                "runs": runs,
            }

        # Compute deltas vs 0 NN and linear marginal cost per NN seat
        base_sec = per_seat.get("0", {}).get("mean_sec", 0.0)
        xs = [float(k) for k in seat_configs if per_seat[str(k)]["n_ok"] > 0]
        ys = [float(per_seat[str(k)]["mean_sec"]) for k in seat_configs if per_seat[str(k)]["n_ok"] > 0]
        fit = _ols_linear_fit(xs, ys)

        t1 = per_seat.get("1", {}).get("mean_sec")
        t6 = per_seat.get("6", {}).get("mean_sec")
        marginal_1_to_6 = round((t6 - t1) / 5.0, 4) if (t1 is not None and t6 is not None) else None

        rows = []
        for k in seat_configs:
            st = per_seat[str(k)]
            delta = st["mean_sec"] - base_sec if base_sec > 0 else 0.0
            delta_pct = (delta / base_sec * 100.0) if base_sec > 0 else 0.0
            per_seat_delta = (delta / k) if k > 0 else 0.0
            rows.append(
                [
                    st["label"],
                    f"{st['n_ok']}/{st['n_total']}",
                    f"{st['mean_sec']:6.2f}s",
                    f"{st['mean_ms_per_turn']:6.1f}",
                    f"{delta:+6.2f}s ({delta_pct:+5.1f}%)" if base_sec > 0 else "n/a",
                    f"{per_seat_delta:+6.2f}s/seat" if k > 0 else "-",
                ]
            )
        print(
            _fmt_table(
                ["Seat Config", "OK", "Mean Sim", "ms/turn", "Delta vs 0 NN", "Avg NN/Seat"],
                rows,
                right_align={1, 2, 3, 4, 5},
            )
        )
        print(
            f"  OLS Fit ({t_label}): T(k) = {fit['intercept']:.2f}s + {fit['slope']:+.3f}s * k "
            f"(R^2={fit['r2']:.3f})"
            + (f" | Marginal (6NN-1NN)/5 = {marginal_1_to_6:+.3f}s/seat" if marginal_1_to_6 is not None else "")
        )

        out_by_turn[t_label] = {
            "turns": turns,
            "seats": per_seat,
            "ols_fit": fit,
            "marginal_1_to_6_sec_per_seat": marginal_1_to_6,
        }

    return {"binary": binary, "horizons": out_by_turn}


# ---------------------------------------------------------------------------
# Stage 4: Sustained Concurrent Local-Sink Benchmark & 928-vCPU Reconciliation
# ---------------------------------------------------------------------------
def _harmonic_mix_gpm(gpm_a: float, gpm_b: float, w_a: float) -> float:
    """Exact queueing-capacity fleet rate for episode mix ``w_a`` of A and ``1-w_a`` of B."""
    if gpm_a <= 0 or gpm_b <= 0:
        return 0.0
    w_b = 1.0 - w_a
    denom = (w_a / gpm_a) + (w_b / gpm_b)
    return (1.0 / denom) if denom > 0 else 0.0


def run_stage_concurrency(
    *,
    binary: str,
    conc_levels: Sequence[int],
    conc_turns: Sequence[int],
    log_modes: Sequence[str],
    games_per_level: int,
    waves_per_level: int,
    maps: Sequence[str],
    seed0: int,
    conc_mask: str,
    fleet_vcpus: int,
    observed_fleet_gpm: str,
    common: Dict[str, Any],
) -> Dict[str, Any]:
    """Run sustained concurrent local-sink throughput sweep & 928-vCPU fleet reconciliation."""
    print("\n" + "=" * 88)
    print("STAGE 4: CONCURRENT LOCAL-SINK BENCHMARK & 928-vCPU FLEET RECONCILIATION")
    print("=" * 88)

    host_vcpus = os.cpu_count() or 1
    mask_int = -1 if conc_mask.lower() in ("0xffffffff", "-1", "all") else int(conc_mask, 0)
    results_grid: Dict[str, Any] = {}
    summary_peaks: Dict[Tuple[int, str], Dict[str, Any]] = {}
    global_idx = 0

    for turns in conc_turns:
        for log_mode in log_modes:
            logging_on = log_mode == "on"
            grid_key = f"T{turns}_log_{log_mode}"
            print(
                f"\n  Workload {grid_key} | host_vcpus={host_vcpus} | fleet_target={fleet_vcpus} vCPUs "
                f"| preparser={'COEV1BIN' if (logging_on and _pack_episode_coev1) else 'disabled'}"
            )
            level_results: List[Dict[str, Any]] = []
            base_c1_steady_gpm = 0.0
            base_c1_batch_gpm = 0.0

            for c in conc_levels:
                if games_per_level > 0:
                    n_games = games_per_level
                else:
                    n_games = 3 if c == 1 else max(c, c * max(1, waves_per_level))

                tasks: List[Dict[str, Any]] = []
                for j in range(n_games):
                    global_idx += 1
                    tasks.append(
                        {
                            **common,
                            "binary": binary,
                            "tag": f"c{c}_t{turns}_{log_mode}",
                            "idx": global_idx,
                            "map_script": maps[j % len(maps)],
                            "seed": seed0 + j,
                            "turns": turns,
                            "nn_mode": "sample",
                            "nn_mask": conc_mask,
                            "mask_int": mask_int,
                            "logging_on": logging_on,
                            "include_minors": True,
                            "run_preparse": logging_on,
                        }
                    )

                t_wall0 = time.perf_counter()
                ep_rows: List[Dict[str, Any]] = []
                if c == 1:
                    for tsk in tasks:
                        ep_rows.append(_run_episode_worker(tsk))
                else:
                    with concurrent.futures.ProcessPoolExecutor(max_workers=c) as pool:
                        futs = [pool.submit(_run_episode_worker, tsk) for tsk in tasks]
                        for fut in concurrent.futures.as_completed(futs):
                            ep_rows.append(fut.result())
                wall_sec = max(time.perf_counter() - t_wall0, 1e-6)

                ok_rows = [r for r in ep_rows if r["rc"] == 0]
                n_ok = len(ok_rows)
                sim_secs = [float(r["sim_sec"]) for r in ok_rows]
                parse_secs = [float(r["parse_sec"]) for r in ok_rows]
                tot_secs = [float(r["total_sec"]) for r in ok_rows]
                io_list = [int(r["io_bytes"]) for r in ok_rows]
                coev_list = [int(r["coev1_bytes"]) for r in ok_rows if r["coev1_bytes"] > 0]
                tot_turns = sum(int(r["actual_turns"]) for r in ok_rows)
                tot_io_bytes = sum(io_list)

                mean_sim = _mean(sim_secs)
                mean_parse = _mean(parse_secs)
                mean_tot = _mean(tot_secs)
                batch_gpm = (n_ok / (wall_sec / 60.0)) if n_ok > 0 else 0.0
                steady_gpm = ((60.0 * c) / mean_tot) if (n_ok > 0 and mean_tot > 0) else 0.0
                turns_per_sec = tot_turns / wall_sec

                if c == conc_levels[0]:
                    base_c1_steady_gpm = steady_gpm / max(c, 1)
                    base_c1_batch_gpm = batch_gpm / max(c, 1)

                per_core_eff_steady = (
                    ((steady_gpm / c) / base_c1_steady_gpm * 100.0)
                    if base_c1_steady_gpm > 0
                    else 0.0
                )
                per_core_eff_batch = (
                    ((batch_gpm / c) / base_c1_batch_gpm * 100.0)
                    if base_c1_batch_gpm > 0
                    else 0.0
                )

                # Extrapolate to 928-vCPU fleet using host_vcpus ratio (for saturated host) and per-worker ratio
                host_scale = float(fleet_vcpus) / float(host_vcpus)
                fleet_host_steady_gpm = steady_gpm * host_scale
                fleet_host_batch_gpm = batch_gpm * host_scale

                # Aggregate IO breakdown means
                io_cat_means: Dict[str, float] = {}
                if ok_rows:
                    for cat in ("cvtraj", "ttraj", "dtraj", "ctraj", "etraj", "mtr1", "csv", "other"):
                        io_cat_means[cat] = round(
                            _mean([float(r["io_breakdown"].get(cat, 0)) for r in ok_rows]) / (1024 * 1024),
                            3,
                        )

                rec = {
                    "concurrency": c,
                    "n_games": n_games,
                    "n_ok": n_ok,
                    "wall_sec": round(wall_sec, 3),
                    "batch_gpm": round(batch_gpm, 2),
                    "steady_gpm": round(steady_gpm, 2),
                    "turns_per_sec": round(turns_per_sec, 1),
                    "per_core_eff_steady_pct": round(per_core_eff_steady, 1),
                    "per_core_eff_batch_pct": round(per_core_eff_batch, 1),
                    "sim_sec_mean": round(mean_sim, 3),
                    "sim_sec_p50": round(_percentile(sim_secs, 50), 3),
                    "sim_sec_p95": round(_percentile(sim_secs, 95), 3),
                    "parse_sec_mean": round(mean_parse, 4),
                    "parse_sec_p95": round(_percentile(parse_secs, 95), 4),
                    "parse_share_pct": round((mean_parse / mean_tot * 100.0) if mean_tot > 0 else 0.0, 2),
                    "io_mb_mean": round(_mean(io_list) / (1024 * 1024), 3),
                    "io_mb_per_sec": round((tot_io_bytes / (1024 * 1024)) / wall_sec, 2),
                    "io_breakdown_mb_mean": io_cat_means,
                    "coev1_mb_mean": round(_mean(coev_list) / (1024 * 1024), 3) if coev_list else 0.0,
                    "fleet_928_steady_gpm": round(fleet_host_steady_gpm, 1),
                    "fleet_928_batch_gpm": round(fleet_host_batch_gpm, 1),
                }
                level_results.append(rec)

            # Print concurrency sweep table
            tbl_rows = []
            for r in level_results:
                tbl_rows.append(
                    [
                        str(r["concurrency"]),
                        f"{r['n_ok']}/{r['n_games']}",
                        f"{r['sim_sec_mean']:5.2f}s (p95 {r['sim_sec_p95']:5.2f}s)",
                        f"{r['parse_sec_mean']*1000:5.1f}ms ({r['parse_share_pct']:4.1f}%)",
                        f"{r['io_mb_mean']:5.2f}MB ({r['io_mb_per_sec']:5.1f}MB/s)",
                        f"{r['steady_gpm']:6.1f} ({r['batch_gpm']:5.1f})",
                        f"{r['turns_per_sec']:7.1f}",
                        f"{r['per_core_eff_steady_pct']:5.1f}%",
                        f"{r['fleet_928_steady_gpm']:6.1f}",
                    ]
                )
            print(
                _fmt_table(
                    [
                        "Conc",
                        "OK",
                        "Sim Mean (p95)",
                        "Parse (share)",
                        "SHM I/O (agg)",
                        "Steady (Batch) g/m",
                        "Turns/s",
                        "Core Eff",
                        f"{fleet_vcpus}vCPU g/m",
                    ],
                    tbl_rows,
                    right_align={0, 1, 2, 3, 4, 5, 6, 7, 8},
                )
            )

            peak = max(level_results, key=lambda x: x["steady_gpm"]) if level_results else None
            if peak:
                summary_peaks[(turns, log_mode)] = peak
            results_grid[grid_key] = {
                "turns": turns,
                "logging_on": logging_on,
                "levels": level_results,
                "peak": peak,
            }

    # 928-vCPU Fleet Mix Reconciliation Table (T200 vs T360)
    reconciliation: Dict[str, Any] = {
        "host_vcpus": host_vcpus,
        "fleet_vcpus": fleet_vcpus,
        "observed_fleet_gpm": observed_fleet_gpm,
        "mix_table": [],
    }
    t_short = min(conc_turns)
    t_long = max(conc_turns)
    peak_short_on = summary_peaks.get((t_short, "on"))
    peak_long_on = summary_peaks.get((t_long, "on"))
    peak_short_off = summary_peaks.get((t_short, "off"))
    peak_long_off = summary_peaks.get((t_long, "off"))

    if peak_short_on and peak_long_on:
        print(
            f"\n  {fleet_vcpus}-vCPU Fleet Ceiling Reconciliation "
            f"(Observed Fleet = {observed_fleet_gpm} games/min):"
        )
        gpm_s_on = float(peak_short_on["fleet_928_steady_gpm"])
        gpm_l_on = float(peak_long_on["fleet_928_steady_gpm"])
        gpm_s_off = float(peak_short_off["fleet_928_steady_gpm"]) if peak_short_off else 0.0
        gpm_l_off = float(peak_long_off["fleet_928_steady_gpm"]) if peak_long_off else 0.0

        mix_weights = (1.0, 0.85, 0.70, 0.50, 0.0) if t_short != t_long else (1.0,)
        mix_rows = []
        for w_s in mix_weights:
            w_l = 1.0 - w_s
            lbl = (
                f"{int(round(w_s*100))}% T{t_short} / {int(round(w_l*100))}% T{t_long}"
                if t_short != t_long
                else f"100% T{t_short}"
            )
            ceil_on = _harmonic_mix_gpm(gpm_s_on, gpm_l_on, w_s)
            ceil_off = _harmonic_mix_gpm(gpm_s_off, gpm_l_off, w_s) if (gpm_s_off > 0 and gpm_l_off > 0) else 0.0
            log_tax = ((ceil_off - ceil_on) / ceil_off * 100.0) if ceil_off > 0 else 0.0
            reconciliation["mix_table"].append(
                {
                    "mix": lbl,
                    "fleet_gpm_log_on": round(ceil_on, 1),
                    "fleet_gpm_log_off": round(ceil_off, 1) if ceil_off > 0 else None,
                    "logging_and_parse_tax_pct": round(log_tax, 1) if ceil_off > 0 else None,
                }
            )
            mix_rows.append(
                [
                    lbl,
                    f"{ceil_on:7.1f} g/m",
                    f"{ceil_off:7.1f} g/m" if ceil_off > 0 else "n/a",
                    f"{log_tax:5.1f}%" if ceil_off > 0 else "n/a",
                    observed_fleet_gpm,
                ]
            )
        print(
            _fmt_table(
                ["Workload Mix", "Log ON Ceiling", "Log OFF Ceiling", "Log+Parse Tax", "Observed Fleet"],
                mix_rows,
                right_align={1, 2, 3, 4},
            )
        )

    return {
        "binary": binary,
        "host_vcpus": host_vcpus,
        "fleet_vcpus": fleet_vcpus,
        "grid": results_grid,
        "reconciliation": reconciliation,
    }


# ---------------------------------------------------------------------------
# Dry-Run Verification & Plan Display
# ---------------------------------------------------------------------------
def _run_dry_run_self_check() -> Dict[str, Any]:
    """In-memory sanity check of perf report parser, symbol buckets, and Amdahl math."""
    sample_perf = "\n".join(
        [
            "# Samples: 10K of event 'cycles:u'",
            "# Event count (approx.): 1234567890",
            "  24.50%\tciv5-headless\t[.] CvTacticalAI::FindBestTarget(CvUnit*)",
            "  14.20%\tciv5-headless\t[.] CvDangerPlots::AssignDanger(int, int)",
            "  11.30%\tciv5-headless\t[.] CvAStar::GeneratePath(int, int, int, int)",
            "  18.00%\tciv5-headless\t[.] CvUnit::move(CvPlot&, bool)",
            "   9.50%\tciv5-headless\t[.] CivNN::ForwardMajor(float const*)",
            "   4.50%\tciv5-headless\t[.] CivTacticalNN::ScoreMoves(float const*)",
            "   6.00%\tciv5-headless\t[.] sqlite3VdbeExec",
            "   4.00%\tlibmimalloc.so.2\t[.] mi_malloc",
            "   8.00%\tciv5-headless\t[.] UnknownHelper()",
        ]
    )
    parsed = parse_perf_report_stdio(sample_perf, has_children=False)
    agg = aggregate_perf_buckets(parsed["rows"], wall_sec=20.0)
    assert abs(agg["major_buckets"][BUCKET_VP_PLANNING]["self_pct"] - 50.0) < 1e-6
    assert abs(agg["major_buckets"][BUCKET_VP_PLANNING]["amdahl_ceiling"] - 2.0) < 1e-3
    assert abs(agg["major_buckets"][BUCKET_GAME_RULES]["self_pct"] - 18.0) < 1e-6
    assert abs(agg["major_buckets"][BUCKET_NEURAL]["self_pct"] - 14.0) < 1e-6
    assert abs(agg["major_buckets"][BUCKET_IO_ENGINE]["self_pct"] - 6.0) < 1e-6
    assert abs(agg["major_buckets"][BUCKET_OTHER_RUNTIME]["self_pct"] - 12.0) < 1e-6
    assert abs(agg["total_pct"] - 100.0) < 1e-6
    return {
        "perf_parser_ok": True,
        "non_overlapping_total_pct": agg["total_pct"],
        "amdahl_50pct_ceiling": agg["major_buckets"][BUCKET_VP_PLANNING]["amdahl_ceiling"],
        "buckets_verified": list(agg["major_buckets"].keys()),
    }


def run_dry_run(
    args: argparse.Namespace,
    binaries: Sequence[Tuple[str, str]],
    primary_bin: str,
    weights: Mapping[str, str],
    stages: Sequence[str],
    bands: Sequence[Tuple[int, int]],
    maps: Sequence[str],
    conc_levels: Sequence[int],
    conc_turns: Sequence[int],
    log_modes: Sequence[str],
    seat_turns: Sequence[int],
    seat_configs: Sequence[int],
    perf_turns: Sequence[int],
    effective_db: str,
) -> Dict[str, Any]:
    """Print full resolved execution plan and validate parser/zero-PyTorch environment."""
    self_check = _run_dry_run_self_check()
    host_vcpus = os.cpu_count() or 1
    perf_path = shutil.which("perf")
    mimalloc_ok = bool(args.mimalloc) and os.path.exists(args.mimalloc)

    print("=" * 88)
    print("DRY-RUN PLAN: Civ V Actor Pipeline Profiler & Capacity Benchmark")
    print("=" * 88)
    print(f"  Host          : {platform.node()} ({platform.system()} {platform.machine()}, {host_vcpus} vCPUs)")
    print(f"  Python        : {sys.version.split()[0]} | torch_loaded={sys.modules.get('torch') is not None} (zero-PyTorch safe)")
    print(f"  COEV1BIN pack : {'AVAILABLE' if _pack_episode_coev1 else f'UNAVAILABLE ({_PREPARSER_ERROR})'}")
    print(f"  perf binary   : {perf_path or 'NOT FOUND (expected on Linux actor host)'}")
    print(f"  libmimalloc   : {args.mimalloc} ({'FOUND' if mimalloc_ok else 'not present locally'})")
    print(f"  DB path       : {effective_db} ({'FOUND' if Path(effective_db).exists() else 'not found locally'})")
    print(f"  SHM scratch   : {args.shm_dir}")
    print(f"  Stages        : {', '.join(stages)}")
    print(f"  Maps          : {', '.join(maps)}")
    print(f"  Weights ({len(weights)}/7): {', '.join(f'{k}={Path(v).name}' for k, v in weights.items()) or 'none (pass --weights-dir)'}")
    print("  Binaries      :")
    for name, path in binaries:
        status = "FOUND" if Path(path).is_file() else "missing locally"
        print(f"    - {name:8s}: {path} [{status}]")

    plan_rows: List[List[str]] = []
    if "bands" in stages:
        n_jobs = len(binaries) * len(maps) * args.band_seeds * len({b for _, b in bands})
        plan_rows.append(
            [
                "1. bands",
                f"{n_jobs} runs",
                f"binaries={[b[0] for b in binaries]}, bands={[f'T{a}-{b}' for a, b in bands]}, mode={args.band_mode}",
            ]
        )
    if "perf" in stages:
        plan_rows.append(
            [
                "2. perf",
                f"{len(perf_turns)} profiles",
                f"binary={primary_bin}, turns={list(perf_turns)}, freq={args.perf_freq}Hz, cg={args.perf_call_graph}->fp",
            ]
        )
    if "seats" in stages:
        n_jobs = len(seat_turns) * len(seat_configs) * len(maps) * args.seat_seeds
        plan_rows.append(
            [
                "3. seats",
                f"{n_jobs} runs",
                f"turns={list(seat_turns)}, seats={list(seat_configs)} (0=VP, 1=1v5, 3=3v3, 6=AllNN)",
            ]
        )
    if "concurrency" in stages:
        tot_g = 0
        for c in conc_levels:
            g = args.games_per_level if args.games_per_level > 0 else (3 if c == 1 else max(c, c * args.waves_per_level))
            tot_g += g * len(conc_turns) * len(log_modes)
        plan_rows.append(
            [
                "4. concurrency",
                f"{tot_g} games",
                f"conc={list(conc_levels)}, turns={list(conc_turns)}, log_modes={list(log_modes)}, fleet={args.fleet_vcpus}vCPU",
            ]
        )

    print("\nPlanned Execution Matrix:")
    print(_fmt_table(["Stage", "Workload", "Configuration"], plan_rows))

    sample_cmd = build_headless_cmd(
        primary_bin,
        effective_db,
        Path(args.shm_dir) / "prof_sample",
        map_script=maps[0],
        world_size=args.size,
        game_speed=args.speed,
        handicap=args.handicap,
        players=args.players,
        minors=args.minors,
        seed=args.seed0,
        turns=200,
    )
    print("\nSample civ5-headless invocation:")
    print("  " + " ".join(shlex.quote(x) for x in sample_cmd))
    print(
        f"\nSelf-check: perf_parser_ok={self_check['perf_parser_ok']}, "
        f"Amdahl(50%)={self_check['amdahl_50pct_ceiling']:.2f}x, "
        f"buckets={len(self_check['buckets_verified'])}"
    )

    return {
        "dry_run": True,
        "host": {
            "node": platform.node(),
            "system": platform.system(),
            "machine": platform.machine(),
            "vcpus": host_vcpus,
            "python": sys.version.split()[0],
            "torch_loaded": sys.modules.get("torch") is not None,
            "has_coev1_preparser": _pack_episode_coev1 is not None,
            "perf_path": perf_path,
            "mimalloc_exists": mimalloc_ok,
        },
        "config": {
            "stages": list(stages),
            "binaries": [{"name": n, "path": p, "exists": Path(p).is_file()} for n, p in binaries],
            "primary_binary": primary_bin,
            "weights": dict(weights),
            "db_path": effective_db,
            "shm_dir": args.shm_dir,
            "maps": list(maps),
            "bands": [f"T{a}-{b}" for a, b in bands],
            "perf_turns": list(perf_turns),
            "seat_turns": list(seat_turns),
            "seat_configs": list(seat_configs),
            "concurrency": list(conc_levels),
            "conc_turns": list(conc_turns),
            "log_modes": list(log_modes),
            "fleet_vcpus": args.fleet_vcpus,
        },
        "self_check": self_check,
    }


# ---------------------------------------------------------------------------
# CLI Parsing & Main Entrypoint
# ---------------------------------------------------------------------------
def _parse_int_csv(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_str_csv(raw: str) -> List[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def _parse_bands(raw: str) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for tok in _parse_str_csv(raw):
        cleaned = tok.upper().lstrip("T")
        if "-" not in cleaned:
            raise argparse.ArgumentTypeError(f"Invalid band {tok!r}; expected A-B (e.g. 0-100)")
        a_s, b_s = cleaned.split("-", 1)
        a, b = int(a_s), int(b_s)
        if b <= a or a < 0:
            raise argparse.ArgumentTypeError(f"Invalid band range {tok!r}")
        out.append((a, b))
    return out


def _parse_binaries(raw: Optional[str], fallback_binary: str) -> List[Tuple[str, str]]:
    if not raw:
        p = os.path.expanduser(fallback_binary)
        return [(Path(p).name or "default", p)]
    out: List[Tuple[str, str]] = []
    for item in _parse_str_csv(raw):
        if "=" in item:
            name, path = item.split("=", 1)
            out.append((name.strip(), os.path.expanduser(path.strip())))
        else:
            p = os.path.expanduser(item)
            out.append((Path(p).name, p))
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Zero-PyTorch Civ V Actor Pipeline Profiler & Fleet Capacity Benchmark",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # General / paths
    ap.add_argument(
        "--stages",
        default=",".join(ALL_STAGES),
        help="Comma-separated stages to run: bands,perf,seats,concurrency (or 'all')",
    )
    ap.add_argument("--binary", default=DEFAULT_BIN, help="Primary civ5-headless binary")
    ap.add_argument(
        "--binaries",
        default=None,
        help="Comma-separated name=path list for Stage 1 comparison (e.g. w9d=...,clean=...,w11=...)",
    )
    ap.add_argument("--game-cwd", default=DEFAULT_CWD, help="Working directory containing Civ V assets/data")
    ap.add_argument("--db-path", default=DEFAULT_DB, help="Path to equal.db (auto-staged to /dev/shm/equal.db)")
    ap.add_argument("--weights-dir", default=None, help="Directory with .cvnn brain weights (auto-discovers up to 7 brains)")
    ap.add_argument("--shm-dir", default=DEFAULT_SHM, help="Scratch RAM directory for per-episode artifacts")
    ap.add_argument("--mimalloc", default=DEFAULT_MIMALLOC, help="Path to libmimalloc.so.2 (pass '' to disable)")
    ap.add_argument("--map", default="Pangaea.lua", help="Comma-separated map scripts (e.g. Pangaea.lua,Continents.lua)")
    ap.add_argument("--size", default="WORLDSIZE_SMALL")
    ap.add_argument("--speed", default="GAMESPEED_STANDARD")
    ap.add_argument("--handicap", default="HANDICAP_PRINCE")
    ap.add_argument("--players", type=int, default=6)
    ap.add_argument("--minors", type=int, default=12)
    ap.add_argument("--seed0", type=int, default=970001, help="Base deterministic seed")
    ap.add_argument("--timeout", type=int, default=600, help="Per-episode timeout in seconds")
    ap.add_argument("--out", default=DEFAULT_OUT, help="Structured JSON output path")
    ap.add_argument("--dry-run", action="store_true", help="Validate config & print full execution plan without running games")

    # Stage 1: Turn bands
    ap.add_argument("--bands", default="0-100,100-200,200-320,320-420", help="Turn bands to time")
    ap.add_argument("--band-seeds", type=int, default=3, help="Matched seeds per map for turn-band comparison")
    ap.add_argument("--band-mode", choices=("cumulative", "chain"), default="cumulative")
    ap.add_argument("--band-nn-mode", choices=("sample", "greedy", "off"), default="sample")
    ap.add_argument("--band-logging", choices=("on", "off"), default="off")

    # Stage 2: perf
    ap.add_argument("--perf-turns", default="200,360", help="Comma-separated turn horizons for perf profiling")
    ap.add_argument("--perf-freq", type=int, default=999, help="perf record sampling frequency (Hz)")
    ap.add_argument("--perf-seed", type=int, default=970001)
    ap.add_argument("--perf-call-graph", choices=("dwarf", "fp", "none"), default="dwarf")
    ap.add_argument("--perf-logging", choices=("on", "off"), default="on")
    ap.add_argument("--perf-keep-data", action="store_true", help="Copy perf.data files into runs/ before cleanup")

    # Stage 3: seat comparison
    ap.add_argument("--seat-turns", default="200,360", help="Comma-separated turn horizons for seat comparison")
    ap.add_argument("--seat-seeds", type=int, default=2, help="Matched seeds per map for seat comparison")
    ap.add_argument("--seat-configs", default="0,1,3,6", help="Comma-separated NN seat counts (0=VP, 1=1v5, 3=3v3, 6=All)")
    ap.add_argument("--seat-logging", choices=("on", "off"), default="off")
    ap.add_argument("--seat-include-minors", action="store_true", help="Enable CS/Barbarian NN in >0 seat configs")

    # Stage 4: concurrency local-sink
    ap.add_argument("--concurrency", default="1,16,32,64,96,120", help="Comma-separated concurrency levels")
    ap.add_argument("--conc-turns", default="200,360", help="Comma-separated turn horizons for concurrency benchmark")
    ap.add_argument("--games-per-level", type=int, default=0, help="Fixed games per level (0 = auto: 3 at c=1, c*waves otherwise)")
    ap.add_argument("--waves-per-level", type=int, default=2, help="Waves per concurrency level when --games-per-level=0")
    ap.add_argument("--log-modes", default="on,off", help="Comma-separated logging modes for Stage 4: on,off")
    ap.add_argument("--conc-mask", default="0xFFFFFFFF", help="NN seat mask for Stage 4 concurrency games")
    ap.add_argument("--fleet-vcpus", type=int, default=928, help="Target fleet vCPU count for capacity extrapolation")
    ap.add_argument("--observed-fleet-gpm", default="400-512", help="Observed production fleet games/min range for reconciliation")

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    raw_stages = _parse_str_csv(args.stages)
    stages = list(ALL_STAGES) if "all" in raw_stages else [s for s in raw_stages if s in ALL_STAGES]
    if not stages:
        ap.error(f"No valid stages in --stages={args.stages!r}; expected subset of {ALL_STAGES}")

    binaries = _parse_binaries(args.binaries, args.binary)
    # If --binaries was provided and --binary was left at default, profile the last (newest, e.g. w11) binary
    primary_bin = (
        binaries[-1][1]
        if (args.binaries and args.binary == DEFAULT_BIN)
        else os.path.expanduser(args.binary)
    )
    game_cwd = os.path.expanduser(args.game_cwd)
    if not Path(game_cwd).is_dir() and Path(primary_bin).is_file():
        game_cwd = str(Path(primary_bin).resolve().parent.parent)

    bands = _parse_bands(args.bands)
    maps = _parse_str_csv(args.map)
    perf_turns = _parse_int_csv(args.perf_turns)
    seat_turns = _parse_int_csv(args.seat_turns)
    seat_configs = _parse_int_csv(args.seat_configs)
    conc_levels = _parse_int_csv(args.concurrency)
    conc_turns = _parse_int_csv(args.conc_turns)
    log_modes = [m for m in _parse_str_csv(args.log_modes) if m in ("on", "off")]
    if not log_modes:
        ap.error("--log-modes must include 'on' and/or 'off'")

    # Auto-discover weights if --weights-dir omitted but local w10c_harvest exists
    weights_dir = args.weights_dir
    if not weights_dir:
        for cand in (
            _REPO_ROOT / "weights" / "w10c_harvest",
            _REPO_ROOT / "weights" / "milestones" / "m11_v3_e10c_king19_emp11_th3",
        ):
            if cand.is_dir():
                weights_dir = str(cand)
                break
    weights = discover_weights(weights_dir)
    effective_db = stage_equal_db(args.db_path, game_cwd)

    if args.dry_run:
        report = run_dry_run(
            args,
            binaries=binaries,
            primary_bin=primary_bin,
            weights=weights,
            stages=stages,
            bands=bands,
            maps=maps,
            conc_levels=conc_levels,
            conc_turns=conc_turns,
            log_modes=log_modes,
            seat_turns=seat_turns,
            seat_configs=seat_configs,
            perf_turns=perf_turns,
            effective_db=effective_db,
        )
        # Only write JSON on --dry-run if user explicitly passed --out
        if args.out and args.out != DEFAULT_OUT:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"\nWrote dry-run JSON -> {out_p}")
        return 0

    # Real benchmark execution: validate binaries exist up front
    missing_bins = [(n, p) for n, p in binaries if not Path(p).is_file()]
    if "bands" in stages and missing_bins:
        print(f"ERROR: missing binary(ies) for Stage 1: {missing_bins}", file=sys.stderr)
        return 2
    if any(s in stages for s in ("perf", "seats", "concurrency")) and not Path(primary_bin).is_file():
        print(f"ERROR: primary binary not found: {primary_bin}", file=sys.stderr)
        return 2

    shm_dir = Path(args.shm_dir)
    shm_dir.mkdir(parents=True, exist_ok=True)
    cleanup_orphan_shm(shm_dir)

    common: Dict[str, Any] = {
        "game_cwd": game_cwd,
        "db_path": effective_db,
        "shm_dir": str(shm_dir),
        "mimalloc": args.mimalloc,
        "world_size": args.size,
        "game_speed": args.speed,
        "handicap": args.handicap,
        "players": args.players,
        "minors": args.minors,
        "timeout": args.timeout,
        "weights": weights,
    }

    t_all0 = time.perf_counter()
    report: Dict[str, Any] = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "host": {
            "node": platform.node(),
            "system": platform.system(),
            "machine": platform.machine(),
            "vcpus": os.cpu_count() or 1,
            "python": sys.version.split()[0],
            "has_coev1_preparser": _pack_episode_coev1 is not None,
            "mimalloc": args.mimalloc if (args.mimalloc and os.path.exists(args.mimalloc)) else None,
        },
        "config": {
            "stages": stages,
            "binaries": [{"name": n, "path": p} for n, p in binaries],
            "primary_binary": primary_bin,
            "weights_dir": weights_dir,
            "weights": weights,
            "db_path": effective_db,
            "maps": maps,
            "seed0": args.seed0,
        },
        "results": {},
    }

    if "bands" in stages:
        band_seeds = [args.seed0 + i for i in range(max(1, args.band_seeds))]
        report["results"]["bands"] = run_stage_bands(
            binaries=binaries,
            bands=bands,
            maps=maps,
            seeds=band_seeds,
            band_mode=args.band_mode,
            nn_mode=args.band_nn_mode,
            logging_on=(args.band_logging == "on"),
            common=common,
        )

    if "perf" in stages:
        report["results"]["perf"] = run_stage_perf(
            binary=primary_bin,
            perf_turns=perf_turns,
            seed=args.perf_seed,
            map_script=maps[0],
            freq=args.perf_freq,
            preferred_cg=args.perf_call_graph,
            logging_on=(args.perf_logging == "on"),
            keep_perf_data=bool(args.perf_keep_data),
            common=common,
        )

    if "seats" in stages:
        seat_seeds = [args.seed0 + i for i in range(max(1, args.seat_seeds))]
        report["results"]["seats"] = run_stage_seats(
            binary=primary_bin,
            seat_turns=seat_turns,
            seat_configs=seat_configs,
            maps=maps,
            seeds=seat_seeds,
            logging_on=(args.seat_logging == "on"),
            include_minors=bool(args.seat_include_minors),
            common=common,
        )

    if "concurrency" in stages:
        report["results"]["concurrency"] = run_stage_concurrency(
            binary=primary_bin,
            conc_levels=conc_levels,
            conc_turns=conc_turns,
            log_modes=log_modes,
            games_per_level=args.games_per_level,
            waves_per_level=args.waves_per_level,
            maps=maps,
            seed0=args.seed0 + 1000,
            conc_mask=args.conc_mask,
            fleet_vcpus=args.fleet_vcpus,
            observed_fleet_gpm=args.observed_fleet_gpm,
            common=common,
        )

    report["total_elapsed_sec"] = round(time.perf_counter() - t_all0, 2)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nDone in {report['total_elapsed_sec']:.1f}s. Structured JSON report -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
