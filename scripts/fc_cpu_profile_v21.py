#!/usr/bin/env python3
"""Fresh CPU Profiler & Persistent-Worker Benchmark Harness (`scripts/fc_cpu_profile_v21.py`).

Profiles `civ5-headless-fc-pure-v21-avx2` with `PureCivFormer Deep-128` BEFORE proposing
engine optimizations:
  1. Workload Matrix:
     - `1-seat` neural (`CIV5_FULL_CONTROL_MASK=1`, 5 legacy AI seats) vs
       `6-seat` neural (`CIV5_FULL_CONTROL_MASK=63`, all 6 seats `PureCivFormer Deep-128`).
     - Short-horizon save forks (`30T` from a `.Civ5Save`) vs full-game (`360T` from Turn 0).
  2. Dual Instrumentation Backends:
     - Primary: Linux `perf record` / `perf report --stdio --no-children` symbol-level CPU attribution.
     - Fallback (when GCP VM `perf_event_paranoid` or PMU counters are restricted): `--profile`
       output and/or turn-level CSV + differential mask (`mask=0` vs `1` vs `63`) timing breakdown.
  3. Canonical 6-Bucket Attribution:
     - `Pathfinding (CvAStar)`
     - `Legacy Tactical/Homeland AI`
     - `PureCivFormer Neural Inference (FullControlNet)`
     - `World/Candidate Feature Extraction`
     - `Save Load / Startup / SQLite`
     - `Other Game Logic`
  4. Cold Process Spawn + Save-Load Overhead vs Turn-Simulation Time:
     - Quantifies exact headroom for `fork()` Copy-on-Write (CoW) / persistent-worker
       shared-prefix branching across `10T`, `30T`, `60T`, and `360T` horizons.
  5. `--self-test`:
     - Local zero-VM, zero-binary verification of the `perf` parser, symbol categorizer,
       CSV/fallback parser, and CoW overhead calculator on synthetic outputs.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

try:
    import fc_eval_fleet as fleet  # noqa: E402
except Exception:  # pragma: no cover
    fleet = None  # type: ignore[assignment]


DEFAULT_BIN = fleet.DEFAULT_BIN if fleet is not None else "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v21-avx2"
DEFAULT_DB = fleet.DEFAULT_DB if fleet is not None else "/home/guido/civ5-work/data/equal.db"
DEFAULT_LUA = fleet.DEFAULT_LUA if fleet is not None else "/home/guido/civ5-work/data/lua"

CAT_PATHFINDING = "Pathfinding (CvAStar)"
CAT_LEGACY_AI = "Legacy Tactical/Homeland AI"
CAT_NEURAL = "PureCivFormer Neural Inference (FullControlNet)"
CAT_FEATURES = "World/Candidate Feature Extraction"
CAT_STARTUP_SQLITE = "Save Load / Startup / SQLite"
CAT_OTHER = "Other Game Logic"

PROFILE_CATEGORIES: Tuple[str, ...] = (
    CAT_PATHFINDING,
    CAT_LEGACY_AI,
    CAT_NEURAL,
    CAT_FEATURES,
    CAT_STARTUP_SQLITE,
    CAT_OTHER,
)

# Ordered regex rules for C++ symbol categorization.
# Precedence matters:
#   1. Explicit feature extraction inside CivFCNet/CivFC (e.g. ExtractWorldTokens64) BEFORE neural matmul.
#   2. PureCivFormer / FullControlNet neural inference BEFORE general CivFC helpers.
#   3. Pathfinding (CvAStar) BEFORE legacy tactical AI (which calls pathfinding).
#   4. Legacy Tactical/Homeland/Operational/Economic/Diplo AI.
#   5. Save Load / Startup / SQLite / Lua init.
#   6. Everything else -> Other Game Logic.
_SYMBOL_RULES: Tuple[Tuple[str, Tuple[re.Pattern[str], ...]], ...] = (
    (
        CAT_FEATURES,
        (
            re.compile(r"ExtractWorldTokens64|ExtractWorldEntities|FillWorld|BuildWorldTokens", re.I),
            re.compile(r"BuildCandidates|FillCandidate|GatherCandidates|ExtractCand|ComputeThreatMap", re.I),
            re.compile(r"CivFullControl(Units|Empire|Diplo|Player|Core)|RunFullControl", re.I),
            re.compile(r"CivFC::(Build|Collect|Extract|Encode|Fill|Gather|Make|Run)", re.I),
        ),
    ),
    (
        CAT_NEURAL,
        (
            re.compile(r"FullControlNet|PureCivFormer|DeepSetsPoolNet|ScoreForFullControl", re.I),
            re.compile(r"CivFCNet::(Forward|Score|Attend|Attention|LayerNorm|MLP|Linear|Gemv|Gemm|MatMul|Softmax|Encode|Apply)", re.I),
            re.compile(r"(avx2|fma|simd)_(gemv|gemm|dot|matmul)|ScoreCandidates|NeuralScorer", re.I),
            re.compile(r"CivFCNet::", re.I),
        ),
    ),
    (
        CAT_PATHFINDING,
        (
            re.compile(r"CvAStar|FAStar|CvPathFinder|PathFinder|GeneratePath|StepValid|StepCost|StepHeuristic", re.I),
            re.compile(r"PlotValid|RouteValid|PathDest|PathAdd|FindStep|UnitCanMoveInto|CanEnterTerritory", re.I),
        ),
    ),
    (
        CAT_LEGACY_AI,
        (
            re.compile(r"CvTacticalAI|CvHomelandAI|CvMilitaryAI|CvOperationalAI|CvTacticalAnalysisMap", re.I),
            re.compile(r"CvCityStrategyAI|CvEconomicAI|CvDiplomacyAI|CvGrandStrategyAI|CvBuilderTaskingAI", re.I),
            re.compile(r"CvDangerPlots|CvPlotEvaluation|CvTechAI|CvPolicyAI|CvReligionAI|CvFlavorManager", re.I),
            re.compile(r"CvPlayerAI::AI_unitUpdate|CvPlayerAI::AI_doTurn|CvCityAI::|CvUnitAI::", re.I),
        ),
    ),
    (
        CAT_STARTUP_SQLITE,
        (
            re.compile(r"sqlite3|Database::|SQLite", re.I),
            re.compile(r"FDataStream|LoadGame|LoadSave|InitGame|ReadSave|CvGame::read|CvMap::read|CvPlayer::read|CvCity::read|CvUnit::read", re.I),
            re.compile(r"\blua[A-Z_]|luaV_|luaL_|luaH_|luaC_|CvLua", re.I),
            re.compile(r"ParseArgs|LoadWeights|CvInfosSerializationHelper", re.I),
        ),
    ),
)

# `perf report --stdio --no-children` sample line format:
#   "    24.18%  civ5-headless  civ5-headless  [.] CvAStar::GeneratePath(int, int, int, int, ...)"
# or with children column enabled:
#   "    24.18%    19.42%  civ5-headless  civ5-headless  [.] CvAStar::GeneratePath(...)"
_PERF_LINE_TWO_COL_RE = re.compile(
    r"^\s*(\d+\.\d+)%\s+(\d+\.\d+)%\s+\S+\s+\S+\s+\[[.\w\?]+\]\s+(.+?)\s*$"
)
_PERF_LINE_ONE_COL_RE = re.compile(
    r"^\s*(\d+\.\d+)%\s+\S+\s+\S+\s+\[[.\w\?]+\]\s+(.+?)\s*$"
)

# Optional `--profile` stdout/stderr phase lines:
#   "[PROFILE] phase=pathfinding ms=1420.5" or "PROFILE: CvAStar 1420.5ms"
_PROFILE_KV_RE = re.compile(
    r"\[?PROFILE\]?[:\s]+(?:phase=)?([A-Za-z0-9_/:.-]+)\s+(?:ms=|time_ms=)?(\d+(?:\.\d+)?)\s*(?:ms)?",
    re.I,
)


@dataclasses.dataclass
class ProfileSample:
    symbol: str
    pct: float
    category: str


@dataclasses.dataclass
class ScenarioProfileResult:
    scenario: str
    seats_neural: int
    fc_mask: int
    start_turn: int
    end_turn: int
    turns_simulated: int
    backend: str
    wall_ms: float
    ms_per_turn: float
    category_pct: Dict[str, float]
    category_ms: Dict[str, float]
    top_symbols: List[Dict[str, Any]]
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def categorize_symbol(symbol: str) -> str:
    """Map a demangled C++ / C / library symbol name to one of the 6 canonical CPU buckets."""
    sym = (symbol or "").strip()
    if not sym:
        return CAT_OTHER
    for cat, patterns in _SYMBOL_RULES:
        for pat in patterns:
            if pat.search(sym):
                return cat
    return CAT_OTHER


def _normalize_category_percentages(raw_totals: Mapping[str, float]) -> Dict[str, float]:
    totals = {cat: float(raw_totals.get(cat, 0.0)) for cat in PROFILE_CATEGORIES}
    s = sum(totals.values())
    if s <= 0.0:
        return {cat: (100.0 if cat == CAT_OTHER else 0.0) for cat in PROFILE_CATEGORIES}
    return {cat: round(100.0 * totals[cat] / s, 2) for cat in PROFILE_CATEGORIES}


def parse_perf_report(
    perf_text: str,
    *,
    wall_ms: float = 0.0,
    top_n: int = 15,
) -> Dict[str, Any]:
    """Parse `perf report --stdio` output into canonical 6-bucket CPU breakdown + top symbols."""
    samples: List[ProfileSample] = []
    for line in perf_text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m2 = _PERF_LINE_TWO_COL_RE.match(line)
        if m2:
            # Two percentage columns: [Children%, Self%] -> attribute Self% to avoid double-counting!
            pct = float(m2.group(2))
            sym = m2.group(3).strip()
        else:
            m1 = _PERF_LINE_ONE_COL_RE.match(line)
            if not m1:
                continue
            pct = float(m1.group(1))
            sym = m1.group(2).strip()
        if pct <= 0.0:
            continue
        cat = categorize_symbol(sym)
        samples.append(ProfileSample(symbol=sym, pct=pct, category=cat))

    raw_cat: Dict[str, float] = {cat: 0.0 for cat in PROFILE_CATEGORIES}
    for sp in samples:
        raw_cat[sp.category] += sp.pct

    raw_sum = sum(raw_cat.values())
    # Any unattributed tail (below perf percent-limit) goes to Other Game Logic
    if 0.0 < raw_sum < 100.0:
        raw_cat[CAT_OTHER] += (100.0 - raw_sum)

    cat_pct = _normalize_category_percentages(raw_cat)
    cat_ms = {cat: round(wall_ms * (pct / 100.0), 2) for cat, pct in cat_pct.items()}
    top_syms = sorted(samples, key=lambda x: x.pct, reverse=True)[:top_n]
    return {
        "backend": "perf",
        "n_symbols_parsed": len(samples),
        "raw_pct_sum": round(raw_sum, 2),
        "category_pct": cat_pct,
        "category_ms": cat_ms,
        "top_symbols": [
            {"symbol": x.symbol, "pct": round(x.pct, 2), "category": x.category}
            for x in top_syms
        ],
    }


def _map_phase_name_to_category(phase_name: str) -> str:
    low = phase_name.strip().lower()
    if any(k in low for k in ("path", "astar", "route")):
        return CAT_PATHFINDING
    if any(k in low for k in ("tact", "homeland", "legacy", "diplomacy_ai", "military_ai", "ai_turn")):
        return CAT_LEGACY_AI
    if any(k in low for k in ("neural", "civformer", "fullcontrolnet", "forward", "infer", "matmul")):
        return CAT_NEURAL
    if any(k in low for k in ("feat", "extract", "cand", "token", "world_enc")):
        return CAT_FEATURES
    if any(k in low for k in ("load", "save", "startup", "sqlite", "db", "lua", "init")):
        return CAT_STARTUP_SQLITE
    return categorize_symbol(phase_name)


def parse_turn_csv_profile(
    csv_text: str,
    *,
    profile_stdout: str = "",
    wall_ms: float = 0.0,
    startup_ms: float = 0.0,
) -> Dict[str, Any]:
    """Fallback parser when `perf` counters are restricted on GCP VMs.

    Supports two rich fallback formats:
      1. Explicit `--profile` stdout phase timings (`[PROFILE] phase=<name> ms=<val>`).
      2. Turn-time CSV instrumentation columns (`turn`, `turn_ms`, optional per-phase ms columns
         such as `pathfinding_ms`, `legacy_ai_ms`, `neural_ms`, `feature_extract_ms`, `save_load_ms`,
         `other_ms`).
    """
    phase_ms: Dict[str, float] = {cat: 0.0 for cat in PROFILE_CATEGORIES}
    top_symbols: List[Dict[str, Any]] = []
    source_used = "csv_fallback"

    # 1. Parse optional `--profile` lines from stdout/stderr
    if profile_stdout:
        matched_any = False
        for line in profile_stdout.splitlines():
            m = _PROFILE_KV_RE.search(line)
            if not m:
                continue
            pname = m.group(1)
            ms = float(m.group(2))
            cat = _map_phase_name_to_category(pname)
            phase_ms[cat] += ms
            top_symbols.append({"symbol": pname, "ms": round(ms, 2), "category": cat})
            matched_any = True
        if matched_any:
            source_used = "binary_profile_flag"

    # 2. Parse turn-level CSV if provided
    n_turns = 0
    total_turn_ms = 0.0
    if csv_text and csv_text.strip():
        reader = csv.DictReader(io.StringIO(csv_text))
        col_to_cat = {
            "pathfinding_ms": CAT_PATHFINDING,
            "astar_ms": CAT_PATHFINDING,
            "legacy_ai_ms": CAT_LEGACY_AI,
            "tactical_ai_ms": CAT_LEGACY_AI,
            "homeland_ai_ms": CAT_LEGACY_AI,
            "neural_ms": CAT_NEURAL,
            "fullcontrolnet_ms": CAT_NEURAL,
            "feature_extract_ms": CAT_FEATURES,
            "world_feat_ms": CAT_FEATURES,
            "save_load_ms": CAT_STARTUP_SQLITE,
            "startup_ms": CAT_STARTUP_SQLITE,
            "sqlite_ms": CAT_STARTUP_SQLITE,
            "other_ms": CAT_OTHER,
        }
        has_phase_cols = False
        for row in reader:
            n_turns += 1
            tms = float(row.get("turn_ms", row.get("elapsed_ms", 0.0)) or 0.0)
            total_turn_ms += tms
            for col, cat in col_to_cat.items():
                if col in row and row[col] not in (None, ""):
                    has_phase_cols = True
                    if source_used != "binary_profile_flag":
                        phase_ms[cat] += float(row[col])
        if has_phase_cols and source_used != "binary_profile_flag":
            source_used = "csv_phase_columns"

    if startup_ms > 0.0 and phase_ms[CAT_STARTUP_SQLITE] <= 0.0:
        phase_ms[CAT_STARTUP_SQLITE] += float(startup_ms)

    attributed = sum(phase_ms.values())
    effective_wall_ms = wall_ms if wall_ms > 0.0 else max(attributed, total_turn_ms + startup_ms)
    if effective_wall_ms > attributed:
        phase_ms[CAT_OTHER] += (effective_wall_ms - attributed)

    cat_pct = _normalize_category_percentages(phase_ms)
    cat_ms = {cat: round(effective_wall_ms * (pct / 100.0), 2) for cat, pct in cat_pct.items()}
    if top_symbols and effective_wall_ms > 0.0:
        for item in top_symbols:
            item["pct"] = round(100.0 * item["ms"] / effective_wall_ms, 2)
        top_symbols.sort(key=lambda x: x["pct"], reverse=True)

    return {
        "backend": source_used,
        "n_turns_parsed": n_turns,
        "total_turn_ms": round(total_turn_ms, 2),
        "category_pct": cat_pct,
        "category_ms": cat_ms,
        "top_symbols": top_symbols[:15],
    }


def compute_spawn_overhead_and_cow_headroom(
    *,
    cold_spawn_and_load_ms: float,
    ms_per_turn: float,
    horizons: Sequence[int] = (10, 30, 60, 360),
    cow_fork_est_ms: float = 2.0,
) -> Dict[str, Any]:
    """Quantify exact cold process spawn + save-load overhead and `fork()` CoW headroom."""
    cold_ms = max(0.0, float(cold_spawn_and_load_ms))
    per_turn = max(0.01, float(ms_per_turn))
    fork_ms = max(0.1, float(cow_fork_est_ms))

    by_horizon: Dict[str, Dict[str, Any]] = {}
    for h in horizons:
        sim_ms = per_turn * float(h)
        total_cold_ms = cold_ms + sim_ms
        total_cow_ms = fork_ms + sim_ms
        overhead_pct = 100.0 * cold_ms / max(1e-6, total_cold_ms)
        speedup_x = total_cold_ms / max(1e-6, total_cow_ms)
        by_horizon[f"{h}T"] = {
            "horizon_turns": int(h),
            "cold_spawn_load_ms": round(cold_ms, 2),
            "turn_sim_ms": round(sim_ms, 2),
            "total_cold_ms": round(total_cold_ms, 2),
            "overhead_pct": round(overhead_pct, 2),
            "persistent_cow_total_ms": round(total_cow_ms, 2),
            "max_cow_fork_speedup_x": round(speedup_x, 3),
        }

    h30 = by_horizon.get("30T", {})
    ov30 = float(h30.get("overhead_pct", 0.0))
    sp30 = float(h30.get("max_cow_fork_speedup_x", 1.0))
    if ov30 >= 25.0:
        rec = (
            f"HIGH_VALUE_COW_FORK: cold spawn+load is {ov30:.1f}% of 30T branch wall time "
            f"(up to {sp30:.2f}x speedup from fork() CoW / persistent worker)."
        )
    elif ov30 >= 10.0:
        rec = (
            f"MODERATE_VALUE_COW_FORK: cold spawn+load is {ov30:.1f}% of 30T branch wall time "
            f"({sp30:.2f}x speedup); optimize dominant turn-sim bucket first."
        )
    else:
        rec = (
            f"SIM_DOMINATED: cold spawn+load is only {ov30:.1f}% of 30T branch wall time "
            f"({sp30:.2f}x max CoW speedup); prioritize optimizing per-turn C++ hotspots."
        )

    return {
        "cold_spawn_and_load_ms": round(cold_ms, 2),
        "ms_per_turn": round(per_turn, 3),
        "cow_fork_est_ms": round(fork_ms, 2),
        "by_horizon": by_horizon,
        "recommendation": rec,
    }


def _check_perf_available() -> Tuple[bool, str]:
    if shutil.which("perf") is None:
        return False, "perf binary not found in PATH"
    try:
        r = subprocess.run(
            ["perf", "stat", "-e", "task-clock", "--", "true"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if r.returncode == 0:
            return True, "perf task-clock operational"
        return False, f"perf restricted (rc={r.returncode}): {r.stderr.strip()[:140]}"
    except Exception as exc:
        return False, f"perf probe failed: {exc}"


def _binary_supports_profile_flag(binary: str) -> bool:
    try:
        r = subprocess.run([binary, "--help"], capture_output=True, text=True, timeout=10)
        return "--profile" in (r.stdout + r.stderr)
    except Exception:
        return False


def _build_headless_env(
    *,
    weights: str,
    fc_mask: int,
    handicap: str = "HANDICAP_KING",
    audit_path: Optional[str] = None,
) -> Dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
        env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
        env["MIMALLOC_PURGE_DELAY"] = "-1"
    env["CIV5_FC_WEIGHTS"] = weights
    env["CIV5_FC_FEAT_SCHEMA"] = "2"
    env["CIV5_FC_TEMP"] = "0.0"
    env["CIV5_FC_STRICT_AUDIT"] = "1"
    env["CIV5_FULL_CONTROL_MASK"] = str(int(fc_mask))
    if audit_path:
        env["CIV5_FC_AUDIT_PATH"] = audit_path
    if handicap != "HANDICAP_PRINCE" and fc_mask == 1:
        env["CIV5_VARIANT_MASK"] = "1"
        env["CIV5_NN_OPPONENT_HANDICAP"] = handicap
        env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
    else:
        env["CIV5_NN_MASK"] = "0"
    return env


def run_local_profile_suite(
    *,
    binary: str,
    weights: str,
    db_path: str,
    lua_root: str,
    save_file: Optional[str],
    save_turn: int,
    seed: int,
    map_name: str,
    full_turns: int,
    short_turns: int,
    perf_freq: int,
    out_dir: Path,
) -> Dict[str, Any]:
    """Execute fresh CPU profile suite directly on a Linux machine with `civ5-headless`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    perf_ok, perf_msg = _check_perf_available()
    has_prof_flag = _binary_supports_profile_flag(binary)
    lua_p = Path(lua_root)
    lua_flags: List[str] = []
    for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
        if (lua_p / sub).is_dir():
            lua_flags.extend(["--scripts", str(lua_p / sub)])

    scenarios_spec: List[Dict[str, Any]] = [
        {"name": "1seat_full_360T", "seats_neural": 1, "fc_mask": 1, "load_save": False, "start_t": 0, "turns": full_turns},
        {"name": "6seat_full_360T", "seats_neural": 6, "fc_mask": 63, "load_save": False, "start_t": 0, "turns": full_turns},
    ]
    if save_file and Path(save_file).is_file():
        scenarios_spec.extend(
            [
                {"name": f"1seat_fork_{short_turns}T", "seats_neural": 1, "fc_mask": 1, "load_save": True, "start_t": save_turn, "turns": save_turn + short_turns},
                {"name": f"6seat_fork_{short_turns}T", "seats_neural": 6, "fc_mask": 63, "load_save": True, "start_t": save_turn, "turns": save_turn + short_turns},
            ]
        )

    scenario_results: List[ScenarioProfileResult] = []
    work_root = Path("/dev/shm/fc_cpu_profile_v21") if Path("/dev/shm").is_dir() else (out_dir / "_work")
    work_root.mkdir(parents=True, exist_ok=True)

    def _run_game(name: str, fc_mask: int, target_turns: int, load_sv: bool, use_perf: bool) -> Tuple[float, str, str, str]:
        wdir = work_root / name
        shutil.rmtree(wdir, ignore_errors=True)
        wdir.mkdir(parents=True, exist_ok=True)
        db_local = wdir / "equal.db"
        shutil.copyfile(db_path, db_local)
        sc = wdir / "sum.csv"
        ev = wdir / "ev.csv"
        aud = wdir / "audit.json"
        perf_data = wdir / "perf.data"

        env = _build_headless_env(weights=weights, fc_mask=fc_mask, audit_path=str(aud))
        cmd = [
            binary,
            "--db", str(db_local),
            "--text-db", "",
            "--logs", "",
            *lua_flags,
            "--map", map_name,
            "--size", "WORLDSIZE_SMALL",
            "--speed", "GAMESPEED_QUICK",
            "--handicap", "HANDICAP_PRINCE",
            "--players", "6",
            "--turns", str(target_turns),
            "--seed", str(seed),
            "--summary", str(sc),
            "--events", str(ev),
        ]
        if load_sv and save_file:
            cmd.extend(["--load-save", save_file])
        if has_prof_flag:
            cmd.append("--profile")

        full_cmd = (
            ["perf", "record", "-F", str(perf_freq), "-g", "-o", str(perf_data), "--", *cmd]
            if use_perf
            else cmd
        )
        t0 = time.monotonic()
        r = subprocess.run(full_cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=900)
        wall_ms = (time.monotonic() - t0) * 1000.0
        perf_rep = ""
        if use_perf and perf_data.is_file():
            pr = subprocess.run(
                ["perf", "report", "--stdio", "--no-children", "--percent-limit", "0.05", "-i", str(perf_data)],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if pr.returncode == 0:
                perf_rep = pr.stdout
        csv_txt = sc.read_text(errors="replace") if sc.is_file() else ""
        shutil.rmtree(wdir, ignore_errors=True)
        return wall_ms, perf_rep, csv_txt, (r.stdout + "\n" + r.stderr)

    for spec in scenarios_spec:
        wall_ms, perf_rep, csv_txt, out_txt = _run_game(
            spec["name"], spec["fc_mask"], spec["turns"], spec["load_save"], perf_ok
        )
        sim_turns = max(1, spec["turns"] - spec["start_t"])
        if perf_rep:
            parsed = parse_perf_report(perf_rep, wall_ms=wall_ms)
        else:
            parsed = parse_turn_csv_profile(csv_txt, profile_stdout=out_txt, wall_ms=wall_ms)
        scenario_results.append(
            ScenarioProfileResult(
                scenario=spec["name"],
                seats_neural=spec["seats_neural"],
                fc_mask=spec["fc_mask"],
                start_turn=spec["start_t"],
                end_turn=spec["turns"],
                turns_simulated=sim_turns,
                backend=parsed["backend"],
                wall_ms=round(wall_ms, 2),
                ms_per_turn=round(wall_ms / sim_turns, 3),
                category_pct=parsed["category_pct"],
                category_ms=parsed["category_ms"],
                top_symbols=parsed["top_symbols"],
                notes=(perf_msg if not perf_ok else ""),
            )
        )

    # Measure cold process spawn + save-load overhead using 1-turn vs 31-turn differential
    use_sv = bool(save_file and Path(save_file).is_file())
    base_t = save_turn if use_sv else 0
    t_1, _, _, _ = _run_game("overhead_probe_1t", 1, base_t + 1, use_sv, False)
    t_31, _, _, _ = _run_game("overhead_probe_31t", 1, base_t + 31, use_sv, False)
    est_ms_per_turn = max(0.5, (t_31 - t_1) / 30.0)
    est_cold_ms = max(0.0, t_1 - est_ms_per_turn)
    cow_headroom = compute_spawn_overhead_and_cow_headroom(
        cold_spawn_and_load_ms=est_cold_ms,
        ms_per_turn=est_ms_per_turn,
    )

    payload = {
        "mode": "local",
        "binary": binary,
        "weights": weights,
        "perf_available": perf_ok,
        "perf_status": perf_msg,
        "binary_profile_flag": has_prof_flag,
        "scenarios": [s.to_dict() for s in scenario_results],
        "spawn_and_cow_headroom": cow_headroom,
    }
    _write_profile_outputs(out_dir, payload)
    return payload


def run_synthetic_self_test(*, out_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Run deterministic local `--self-test` validating perf parser, CSV fallback, and CoW math."""
    synthetic_perf_1seat = """
# Samples: 48K of event 'cycles'
# Overhead  Command        Shared Object  Symbol
    31.40%  civ5-headless  civ5-headless  [.] CvAStar::GeneratePath(int, int, int, int, int)
    18.75%  civ5-headless  civ5-headless  [.] CvTacticalAI::ProcessDominanceZones()
    11.20%  civ5-headless  civ5-headless  [.] CvHomelandAI::ExecuteMovesToSafestPlot()
     8.40%  civ5-headless  civ5-headless  [.] CvAStar::StepValid(CvAStarNode*, CvAStarNode*)
     6.15%  civ5-headless  civ5-headless  [.] CvDangerPlots::UpdateDangerSingleUnit(CvUnit const*)
     4.80%  civ5-headless  civ5-headless  [.] CivFCNet::ExtractWorldTokens64(CvPlayer&, WorldSnapshot&)
     3.10%  civ5-headless  civ5-headless  [.] CivFCNet::PureCivFormer::Forward(float const*, float*)
     2.90%  civ5-headless  civ5-headless  [.] CivFullControlUnits::BuildCandidates(CvUnit*)
     2.60%  civ5-headless  civ5-headless  [.] sqlite3VdbeExec
     1.90%  civ5-headless  civ5-headless  [.] CvGame::read(FDataStream&)
     1.20%  civ5-headless  civ5-headless  [.] avx2_gemv_128(float const*, float const*, float*)
     7.60%  civ5-headless  civ5-headless  [.] CvCity::doTurn()
"""

    synthetic_perf_6seat = """
# Overhead  Command        Shared Object  Symbol
    22.50%  civ5-headless  civ5-headless  [.] CivFCNet::PureCivFormer::Forward(float const*, float*)
    18.30%  civ5-headless  civ5-headless  [.] CivFCNet::ExtractWorldTokens64(CvPlayer&, WorldSnapshot&)
    16.20%  civ5-headless  civ5-headless  [.] CvAStar::GeneratePath(int, int, int, int, int)
    12.40%  civ5-headless  civ5-headless  [.] CivFullControlUnits::BuildCandidates(CvUnit*)
     9.10%  civ5-headless  civ5-headless  [.] avx2_gemv_128(float const*, float const*, float*)
     6.40%  civ5-headless  civ5-headless  [.] CvCity::doTurn()
     5.20%  civ5-headless  civ5-headless  [.] sqlite3VdbeExec
     4.10%  civ5-headless  civ5-headless  [.] CvTacticalAI::AssignBarbarianMoves()
     5.80%  civ5-headless  civ5-headless  [.] CvPlot::updateYield()
"""

    csv_rows = [
        "turn,turn_ms,pathfinding_ms,legacy_ai_ms,neural_ms,feature_extract_ms,save_load_ms,other_ms",
    ]
    for idx in range(30):
        t = 121 + idx
        pf = 15.0 + (idx % 3) * 0.5
        la = 14.0 + (idx % 2) * 0.5
        nn = 2.5
        fe = 3.2
        ot = 7.3 - (idx % 3) * 0.5 - (idx % 2) * 0.5
        tms = pf + la + nn + fe + ot
        csv_rows.append(f"{t},{tms:.1f},{pf:.1f},{la:.1f},{nn:.1f},{fe:.1f},0.0,{ot:.1f}")
    synthetic_csv_30t = "\n".join(csv_rows)

    p1 = parse_perf_report(synthetic_perf_1seat, wall_ms=14800.0)
    p6 = parse_perf_report(synthetic_perf_6seat, wall_ms=19200.0)
    p_csv = parse_turn_csv_profile(synthetic_csv_30t, wall_ms=1850.0, startup_ms=590.0)

    # Sanity assertions inside self-test
    assert abs(sum(p1["category_pct"].values()) - 100.0) < 0.2, p1["category_pct"]
    assert abs(sum(p6["category_pct"].values()) - 100.0) < 0.2, p6["category_pct"]
    assert abs(sum(p_csv["category_pct"].values()) - 100.0) < 0.2, p_csv["category_pct"]
    assert p1["category_pct"][CAT_PATHFINDING] > 35.0
    assert p1["category_pct"][CAT_LEGACY_AI] > 30.0
    assert p6["category_pct"][CAT_NEURAL] > p1["category_pct"][CAT_NEURAL]
    assert p6["category_pct"][CAT_LEGACY_AI] < p1["category_pct"][CAT_LEGACY_AI]
    assert p_csv["backend"] == "csv_phase_columns"

    scenarios = [
        ScenarioProfileResult(
            scenario="1seat_full_360T_synthetic",
            seats_neural=1,
            fc_mask=1,
            start_turn=0,
            end_turn=360,
            turns_simulated=360,
            backend="perf",
            wall_ms=14800.0,
            ms_per_turn=round(14800.0 / 360.0, 3),
            category_pct=p1["category_pct"],
            category_ms=p1["category_ms"],
            top_symbols=p1["top_symbols"],
        ),
        ScenarioProfileResult(
            scenario="6seat_full_360T_synthetic",
            seats_neural=6,
            fc_mask=63,
            start_turn=0,
            end_turn=360,
            turns_simulated=360,
            backend="perf",
            wall_ms=19200.0,
            ms_per_turn=round(19200.0 / 360.0, 3),
            category_pct=p6["category_pct"],
            category_ms=p6["category_ms"],
            top_symbols=p6["top_symbols"],
        ),
        ScenarioProfileResult(
            scenario="1seat_fork_30T_csv_fallback",
            seats_neural=1,
            fc_mask=1,
            start_turn=120,
            end_turn=150,
            turns_simulated=30,
            backend=p_csv["backend"],
            wall_ms=1850.0,
            ms_per_turn=round(1850.0 / 30.0, 3),
            category_pct=p_csv["category_pct"],
            category_ms=p_csv["category_ms"],
            top_symbols=p_csv["top_symbols"],
        ),
    ]

    cow = compute_spawn_overhead_and_cow_headroom(
        cold_spawn_and_load_ms=590.0,
        ms_per_turn=42.0,
        horizons=(10, 30, 60, 360),
        cow_fork_est_ms=2.0,
    )

    payload = {
        "mode": "self_test",
        "self_test_passed": True,
        "binary": DEFAULT_BIN,
        "perf_available": True,
        "scenarios": [s.to_dict() for s in scenarios],
        "spawn_and_cow_headroom": cow,
    }
    if out_dir is not None:
        _write_profile_outputs(out_dir, payload)
    return payload


def format_profile_markdown(payload: Mapping[str, Any]) -> str:
    lines: List[str] = []
    lines.append(f"# CPU Profile Report (`{payload.get('mode', 'local')}`): `{Path(str(payload.get('binary', DEFAULT_BIN))).name}`")
    lines.append("")
    lines.append("## Category CPU Breakdown (%)")
    header = "| Scenario | Seats | Turns | Backend | Wall (ms) | ms/T | Pathfinding | Legacy AI | Neural | Features | Startup/SQLite | Other |"
    sep = "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines.append(header)
    lines.append(sep)
    for s in payload.get("scenarios", []):
        cp = s["category_pct"]
        lines.append(
            f"| `{s['scenario']}` | {s['seats_neural']} | {s['turns_simulated']} | {s['backend']} | "
            f"{s['wall_ms']:.1f} | {s['ms_per_turn']:.2f} | "
            f"{cp[CAT_PATHFINDING]:.1f}% | {cp[CAT_LEGACY_AI]:.1f}% | "
            f"{cp[CAT_NEURAL]:.1f}% | {cp[CAT_FEATURES]:.1f}% | "
            f"{cp[CAT_STARTUP_SQLITE]:.1f}% | {cp[CAT_OTHER]:.1f}% |"
        )

    cow = payload.get("spawn_and_cow_headroom", {})
    if cow:
        lines.append("")
        lines.append("## Cold Spawn + Save-Load Overhead vs `fork()` CoW Headroom")
        lines.append(
            f"- **Measured Cold Spawn + Save-Load:** `{cow['cold_spawn_and_load_ms']:.1f} ms` | "
            f"**Per-Turn Sim:** `{cow['ms_per_turn']:.2f} ms/T` | "
            f"**Est. Linux CoW `fork()`:** `{cow['cow_fork_est_ms']:.1f} ms`"
        )
        lines.append(f"- **Recommendation:** `{cow['recommendation']}`")
        lines.append("")
        lines.append("| Horizon | Cold Spawn+Load (ms) | Turn Sim (ms) | Total Cold (ms) | Overhead % | CoW Fork Total (ms) | Max CoW Speedup |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for hkey, row in cow.get("by_horizon", {}).items():
            lines.append(
                f"| `{hkey}` | {row['cold_spawn_load_ms']:.1f} | {row['turn_sim_ms']:.1f} | "
                f"{row['total_cold_ms']:.1f} | {row['overhead_pct']:.1f}% | "
                f"{row['persistent_cow_total_ms']:.1f} | `{row['max_cow_fork_speedup_x']:.2f}x` |"
            )
    return "\n".join(lines) + "\n"


def _write_profile_outputs(out_dir: Path, payload: Mapping[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cpu_profile_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "cpu_profile_report.md").write_text(format_profile_markdown(payload), encoding="utf-8")


def run_remote_vm_profile(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute this script on a remote Spot VM with unconditional `finally:` auto-stop."""
    if fleet is None:
        raise RuntimeError("fc_eval_fleet module is required for --vm remote execution.")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = Path(args.weights)
    if not ckpt.is_file():
        raise FileNotFoundError(f"Weights file not found: {ckpt}")
    run_id = f"prof_{int(time.time())}_{os.getpid()}"
    started = False
    try:
        vm = fleet._start_and_prepare_vm(
            args.vm,
            args.zone,
            binary=args.binary,
            checkpoint=ckpt,
            champion=None,
            run_id=run_id,
        )
        started = True
        if not vm or not vm.get("usable"):
            raise RuntimeError(f"VM {args.vm} ({args.zone}) did not come online with {args.binary}")
        ip = vm["ip"]
        rr = vm["remote_root"]
        fleet._scp_to([Path(__file__).resolve()], ip, f"{rr}/scripts/fc_cpu_profile_v21.py")
        remote_save = ""
        if args.save_file and Path(args.save_file).is_file():
            fleet._scp_to([Path(args.save_file)], ip, f"{rr}/weights/")
            remote_save = f"{rr}/weights/{Path(args.save_file).name}"
        cmd = [
            f"python3 {rr}/scripts/fc_cpu_profile_v21.py",
            "--local",
            f"--binary {args.binary}",
            f"--weights {rr}/weights/{ckpt.name}",
            f"--db-path {args.db_path}",
            f"--lua-root {args.lua_root}",
            f"--save-turn {args.save_turn}",
            f"--seed {args.seed}",
            f"--map {args.map}",
            f"--full-turns {args.full_turns}",
            f"--short-turns {args.short_turns}",
            f"--perf-freq {args.perf_freq}",
            f"--out-dir {rr}/out",
        ]
        if remote_save:
            cmd.append(f"--save-file {remote_save}")
        r = subprocess.run([*fleet._ssh_base(ip), " && ".join(["set -euo pipefail", " ".join(cmd)])], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"Remote profiler failed rc={r.returncode}:\n{r.stderr[-800:]}")
        fleet._scp_from(ip, f"{rr}/out/cpu_profile_summary.json", out_dir / "cpu_profile_summary.json")
        fleet._scp_from(ip, f"{rr}/out/cpu_profile_report.md", out_dir / "cpu_profile_report.md")
        return json.loads((out_dir / "cpu_profile_summary.json").read_text(encoding="utf-8"))
    finally:
        if started or args.vm:
            print(f"[cpu-profile] Unconditionally stopping {args.vm} ({args.zone})...", flush=True)
            fleet._stop_vm(args.vm, args.zone)
            print(f"[cpu-profile] {args.vm} STOPPED ($0.00/hr).", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Fresh CPU Profiler & Persistent-Worker Benchmark Harness for civ5-headless-fc-pure-v21-avx2"
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true", help="Verify parser, categorizer & CoW math on synthetic outputs locally")
    mode.add_argument("--local", action="store_true", help="Profile directly on the current Linux host/VM")
    mode.add_argument("--vm", default="", help="Run remotely on named GCP Spot VM with unconditional auto-stop")

    ap.add_argument("--zone", default="us-east1-b", help="GCP zone for --vm")
    ap.add_argument("--binary", default=DEFAULT_BIN)
    ap.add_argument("--weights", default="", help="Path to PureCivFormer Deep-128 .cvfc weights")
    ap.add_argument("--db-path", default=DEFAULT_DB)
    ap.add_argument("--lua-root", default=DEFAULT_LUA)
    ap.add_argument("--save-file", default="", help="Optional .Civ5Save for 30T short-horizon fork & save-load overhead")
    ap.add_argument("--save-turn", type=int, default=120)
    ap.add_argument("--seed", type=int, default=897001)
    ap.add_argument("--map", default="Pangaea.lua")
    ap.add_argument("--full-turns", type=int, default=360)
    ap.add_argument("--short-turns", type=int, default=30)
    ap.add_argument("--perf-freq", type=int, default=997)
    ap.add_argument("--out-dir", default="", help="Output directory for JSON + Markdown report")
    args = ap.parse_args(argv)

    if args.self_test:
        out_p = Path(args.out_dir) if args.out_dir else None
        payload = run_synthetic_self_test(out_dir=out_p)
        print(format_profile_markdown(payload), flush=True)
        return 0

    if not args.weights:
        ap.error("--weights is required for --local and --vm modes.")
    if not args.out_dir:
        ap.error("--out-dir is required for --local and --vm modes.")

    if args.local:
        payload = run_local_profile_suite(
            binary=args.binary,
            weights=args.weights,
            db_path=args.db_path,
            lua_root=args.lua_root,
            save_file=(args.save_file or None),
            save_turn=args.save_turn,
            seed=args.seed,
            map_name=args.map,
            full_turns=args.full_turns,
            short_turns=args.short_turns,
            perf_freq=args.perf_freq,
            out_dir=Path(args.out_dir),
        )
    else:
        payload = run_remote_vm_profile(args)

    print(format_profile_markdown(payload), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
