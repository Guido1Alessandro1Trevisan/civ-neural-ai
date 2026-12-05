#!/usr/bin/env python3
"""Distributed P0 Advantage-Filtered Teacher Data Collector & Shard Packer (`PureCivFormer` BC).

Generates 10k-15k filtered `M13` + Deity CP teacher games across a GCP CPU fleet and packs
top-40% real-economy, wonder-scrubbed trajectories into compact `~50-100 MB` `BCDataset`
`.fct1` shards ready for `src/civ_ai/civ5/training/pure_civformer_bc.py` on `2x A100`.

Modes:
  1. `--worker`: Run parallel `civ5-headless` teacher workers writing `.fct1` + `_meta.json`
     in `/dev/shm` (RAM disk, zero disk I/O), filtering on the fly using Council 1/2 P0
     economy/wonder hygiene (`t150_wonder_scrub_pass`, `real_vts_no_wonders`, `T100_cities`,
     `T100_improved_plots`), and persisting passing games (or directly packing shards with
     `--pack-shards`).
  2. `--merge`: Aggregate raw `.fct1` + `_meta.json` directories from all CPU VMs, apply
     strict P0 wonder scrubbing + top-40% `real_vts_no_wonders` selection (stratified by
     teacher & map), run `cpp_fct1_files_to_bc_dataset` (100% macro + 15% routine micro +
     100% combat/settler/worker-build), and pack compact `BCDataset` `.fct1` shards via
     `write_fct1_shard(...)`.
  3. `--local-smoke`: Fast 2-game local smoke test (`<10s`) verifying worker orchestration,
     filtering, and shard packing end-to-end.

Usage examples:
  # Local 2-game smoke test (<10s)
  .venv/bin/python scripts/collect_p0_teacher_bc.py --local-smoke

  # GCP CPU VM worker (96 vCPUs, 50% M13 + 50% Deity CP across Pangaea/Continents/Archipelago)
  .venv/bin/python scripts/collect_p0_teacher_bc.py --worker \\
      --binary ./build/civ5-headless --db data/equal.db --lua-root data/lua \\
      --m13-dir weights/M13 --out-dir /mnt/disks/p0_vm0 \\
      --vm-id 0 --games 2500 --workers 92 --m13-ratio 0.50

  # Merge across VMs -> Top-40% filtered ~80 MB BCDataset .fct1 shards
  .venv/bin/python scripts/collect_p0_teacher_bc.py --merge \\
      --input-dirs /mnt/disks/p0_vm0/raw /mnt/disks/p0_vm1/raw \\
      --out-dir data/p0_bc_shards --top-frac 0.40 --target-shard-mb 80
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

SUBSYSTEM_NAMES: Tuple[str, ...] = (
    "SUB_RESEARCH",
    "SUB_CITY_PRODUCTION",
    "SUB_CITY_CITIZENS",
    "SUB_CITY_PURCHASE",
    "SUB_CITY_COMBAT",
    "SUB_CITY_CONQUEST",
    "SUB_POLICY_CIVICS",
    "SUB_RELIGION",
    "SUB_TRADE_ROUTE",
    "SUB_SETTLER_WORKER",
    "SUB_MILITARY_OP",
    "SUB_UNIT_ORDER",
    "SUB_DIPLOMACY_PROACTIVE",
    "SUB_ESPIONAGE_CONGRESS",
    "SUB_GREAT_PEOPLE",
)


def _lazy_bc_imports():
    from civ_ai.civ5.training.fct1_stream_reader import (
        cpp_fct1_files_to_bc_dataset,
        read_cpp_fct1_stream,
    )
    from civ_ai.civ5.training.pure_civformer_bc import (
        DecisionRecord,
        PureCivFormerBCDataset,
        WorldEpochRecord,
        read_fct1_shard,
        write_fct1_shard,
    )
    return (
        cpp_fct1_files_to_bc_dataset,
        read_cpp_fct1_stream,
        DecisionRecord,
        PureCivFormerBCDataset,
        WorldEpochRecord,
        read_fct1_shard,
        write_fct1_shard,
    )

DEFAULT_MAPS: Tuple[str, ...] = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")
MAP_ALIASES: Dict[str, str] = {
    "pangaea": "Pangaea.lua",
    "continents": "Continents.lua",
    "archipelago": "Archipelago.lua",
    "fractal": "Fractal.lua",
    "small_continents": "Small_Continents.lua",
}

# M13 + specialist weight discovery (matches collect_hard_snapshots.py)
M13_BRAIN_SPECS: Tuple[Tuple[str, str, str, Tuple[str, ...]], ...] = (
    (
        "major",
        "CIV5_NN_WEIGHTS",
        "CIV5_NN_MODE",
        ("policy_v3.cvnn", "policy_major_latest.cvnn", "policy_major_ema.cvnn", "major.cvnn"),
    ),
    (
        "tact",
        "CIV5_TACTICAL_NN_WEIGHTS",
        "CIV5_TACTICAL_NN_MODE",
        ("policy_tactical.cvnn", "policy_tactical_latest.cvnn", "policy_tactical_ema.cvnn", "tactical.cvnn"),
    ),
    (
        "diplo",
        "CIV5_DIPLO_NN_WEIGHTS",
        "CIV5_DIPLO_NN_MODE",
        ("policy_diplo.cvnn", "policy_diplo_latest.cvnn", "policy_diplo_ema.cvnn", "diplo.cvnn"),
    ),
    (
        "civics",
        "CIV5_CIVICS_NN_WEIGHTS",
        "CIV5_CIVICS_NN_MODE",
        ("policy_civics.cvnn", "policy_civics_latest.cvnn", "policy_civics_ema.cvnn", "civics.cvnn"),
    ),
    (
        "econ",
        "CIV5_ECON_NN_WEIGHTS",
        "CIV5_ECON_NN_MODE",
        ("policy_econ.cvnn", "policy_econ_latest.cvnn", "econ.cvnn"),
    ),
    (
        "cs",
        "CIV5_CS_NN_WEIGHTS",
        "CIV5_CS_NN_MODE",
        ("policy_citystate.cvnn", "policy_citystate_latest.cvnn", "citystate.cvnn"),
    ),
    (
        "barb",
        "CIV5_BARB_NN_WEIGHTS",
        "CIV5_BARB_NN_MODE",
        ("policy_barbarian.cvnn", "policy_barbarian_latest.cvnn", "barbarian.cvnn"),
    ),
)

M13_MASK_ENV_BY_WEIGHT_ENV: Dict[str, str] = {
    "CIV5_TACTICAL_NN_WEIGHTS": "CIV5_TACTICAL_NN_MASK",
    "CIV5_DIPLO_NN_WEIGHTS": "CIV5_DIPLO_NN_MASK",
    "CIV5_CIVICS_NN_WEIGHTS": "CIV5_CIVICS_NN_MASK",
    "CIV5_ECON_NN_WEIGHTS": "CIV5_ECON_NN_MASK",
    "CIV5_CS_NN_WEIGHTS": "CIV5_CS_NN_MASK",
    "CIV5_BARB_NN_WEIGHTS": "CIV5_BARB_NN_MASK",
}

DEFAULT_LOCAL_BINARY = REPO_ROOT / "build" / "local-headless-arm64" / "civ5-headless"
DEFAULT_LOCAL_DATA_DIR = REPO_ROOT / "build" / "work" / "local-headless-src" / "data"


def _log(*args: Any) -> None:
    print(time.strftime("[%H:%M:%S]"), "[p0-teacher]", *args, file=sys.stderr, flush=True)


def parse_maps(map_spec: str) -> List[str]:
    out: List[str] = []
    for tok in map_spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        low = tok.lower()
        if low in MAP_ALIASES:
            out.append(MAP_ALIASES[low])
        elif tok.endswith(".lua"):
            out.append(tok)
        else:
            out.append(f"{tok}.lua")
    return out or list(DEFAULT_MAPS)


def default_shm_root() -> Path:
    dev_shm = Path("/dev/shm")
    if dev_shm.exists() and dev_shm.is_dir() and os.access(dev_shm, os.W_OK):
        return dev_shm / "p0_teacher_bc"
    return Path(tempfile.gettempdir()) / "p0_teacher_bc"


def discover_m13_env(
    m13_dir: Optional[Path],
    *,
    nn_mode: str = "greedy",
    nn_temp: float = 0.25,
) -> Dict[str, str]:
    """Discover `policy_v3.cvnn` and specialist `.cvnn` weights under `m13_dir`."""
    if m13_dir is None or not m13_dir.exists():
        return {}
    env: Dict[str, str] = {}
    for _key, w_env, m_env, candidates in M13_BRAIN_SPECS:
        for fname in candidates:
            p = m13_dir / fname
            if p.exists() and p.is_file():
                env[w_env] = str(p.resolve())
                env[m_env] = str(nn_mode)
                break
    if env and nn_mode == "sample":
        env["CIV5_NN_TEMP"] = f"{float(nn_temp):.4f}"
    return env


@dataclass(frozen=True)
class TeacherGameJob:
    game_id: str
    vm_id: int
    job_idx: int
    teacher_kind: str  # "m13" or "deity_cp"
    map_script: str
    seed: int
    turns: int
    players: int
    minors: int
    world_size: str
    game_speed: str
    seat0_handicap: str
    opp_handicap: str
    opp_handicap_pct: int
    teacher_mask: int = 1


@dataclass
class TeacherJobOutcome:
    game_id: str
    teacher_kind: str
    map_script: str
    seed: int
    ok: bool
    kept: bool
    drop_reason: str
    returncode: int
    elapsed_s: float
    fct1_path: Optional[str] = None
    meta_path: Optional[str] = None
    fct1_bytes: int = 0
    meta: Optional[Dict[str, Any]] = None
    error: str = ""


def plan_teacher_jobs(
    *,
    num_games: int,
    vm_id: int = 0,
    seed_base: int = 100_000,
    maps: Sequence[str] = DEFAULT_MAPS,
    m13_ratio: float = 0.50,
    turns: int = 350,
    players: int = 6,
    minors: int = 12,
    world_size: str = "WORLDSIZE_SMALL",
    game_speed: str = "GAMESPEED_STANDARD",
    deity_handicap: str = "HANDICAP_PRINCE",
    opp_handicap: str = "HANDICAP_DEITY",
    opp_handicap_pct: int = 100,
) -> List[TeacherGameJob]:
    """Deterministically plan a balanced mix of M13 and Deity CP teacher games across maps."""
    jobs: List[TeacherGameJob] = []
    map_list = list(maps) if maps else list(DEFAULT_MAPS)
    ratio = float(np.clip(m13_ratio, 0.0, 1.0))

    # Deterministic interleaved M13 / Deity CP schedule so partial runs stay balanced
    m13_count = 0
    for idx in range(max(0, int(num_games))):
        want_m13 = (m13_count < int(round((idx + 1) * ratio))) if ratio > 0.0 else False
        if ratio >= 1.0:
            want_m13 = True
        if want_m13:
            teacher_kind = "m13"
            m13_count += 1
        else:
            teacher_kind = "deity_cp"

        map_script = map_list[idx % len(map_list)]
        map_slug = Path(map_script).stem.lower()
        seed = int(seed_base) + int(vm_id) * 100_000 + idx
        game_id = f"vm{vm_id:02d}_{teacher_kind}_{map_slug}_s{seed}"
        jobs.append(
            TeacherGameJob(
                game_id=game_id,
                vm_id=int(vm_id),
                job_idx=idx,
                teacher_kind=teacher_kind,
                map_script=map_script,
                seed=seed,
                turns=int(turns),
                players=int(players),
                minors=int(minors),
                world_size=str(world_size),
                game_speed=str(game_speed),
                seat0_handicap=str(deity_handicap),
                opp_handicap=str(opp_handicap),
                opp_handicap_pct=int(opp_handicap_pct),
            )
        )
    return jobs


def build_teacher_command_and_env(
    job: TeacherGameJob,
    *,
    binary: Path,
    db_path: Path,
    lua_root: Optional[Path],
    work_dir: Path,
    m13_env: Mapping[str, str],
) -> Tuple[List[str], Dict[str, str], Path, Path, Path]:
    """Build sanitized `civ5-headless` command + env for one teacher rollout in RAM disk."""
    fct1_path = work_dir / f"{job.game_id}.fct1"
    meta_path = work_dir / f"{job.game_id}_meta.json"
    summary_csv = work_dir / "summary.csv"
    events_csv = work_dir / "events.csv"
    wars_csv = work_dir / "wars.csv"

    cmd: List[str] = [
        str(binary),
        "--db", str(db_path),
        "--text-db", "",
        "--logs", "",
    ]
    if lua_root is not None and lua_root.exists():
        for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
            sd = lua_root / sub
            if sd.exists() and sd.is_dir():
                cmd.extend(["--scripts", str(sd)])
        if not any((lua_root / sub).exists() for sub in ("1-base", "5-community-patch")):
            cmd.extend(["--scripts", str(lua_root)])

    cmd.extend(
        [
            "--map", job.map_script,
            "--size", job.world_size,
            "--speed", job.game_speed,
            "--handicap", job.seat0_handicap,
            "--players", str(job.players),
            "--minors", str(job.minors),
            "--seed", str(job.seed),
            "--turns", str(job.turns),
            "--summary", str(summary_csv),
            "--events", str(events_csv),
            "--wars", str(wars_csv),
        ]
    )

    # Sanitize all inherited CIV5_* variables so runs are 100% hermetic
    env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
    env["CIV5_FULL_CONTROL_MASK"] = "0"
    env["CIV5_FC_TEACHER_MASK"] = str(int(job.teacher_mask))
    env["CIV5_FC_TEACHER_TAG"] = job.teacher_kind
    env["CIV5_FC_FCT1_PATH"] = str(fct1_path)
    env["CIV5_FC_TEACHER_META_PATH"] = str(meta_path)

    if job.opp_handicap and job.opp_handicap != "HANDICAP_PRINCE" and job.opp_handicap_pct > 0:
        env["CIV5_NN_OPPONENT_HANDICAP"] = job.opp_handicap
        env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = str(int(job.opp_handicap_pct))
        env["CIV5_OPP_HANDICAP"] = job.opp_handicap
        env["CIV5_OPP_HANDICAP_PCT"] = str(int(job.opp_handicap_pct))

    if job.teacher_kind == "m13":
        env["CIV5_NN_MASK"] = str(int(job.teacher_mask))
        env.update(m13_env)
        for w_env, mask_env in M13_MASK_ENV_BY_WEIGHT_ENV.items():
            if w_env in env:
                env[mask_env] = str(int(job.teacher_mask))
    else:
        env["CIV5_NN_MASK"] = "0"

    return cmd, env, fct1_path, meta_path, summary_csv


def _fallback_meta_from_summary(
    summary_csv: Path,
    job: TeacherGameJob,
    seat: int = 0,
) -> Dict[str, Any]:
    """Build P0-compatible metadata dict from `summary.csv` if `_meta.json` was not emitted."""
    t100_cities = 0
    t100_workers = 0
    t100_imp = 0
    t150_wonders = 0
    final_turn = 0
    final_cities = 0
    final_pop = 0
    final_wonders = 0
    final_score = 0
    last_sci = 0.0
    last_prod = 0.0

    if summary_csv.exists():
        with summary_csv.open("r", encoding="utf-8", errors="replace") as fp:
            for row in csv.DictReader(fp):
                pid_raw = row.get("player") or row.get("player_id") or row.get("seat")
                if pid_raw is None:
                    continue
                try:
                    pid = int(float(pid_raw))
                except ValueError:
                    continue
                if pid != seat:
                    continue
                turn = int(float(row.get("turn", 0) or 0))
                cities = int(float(row.get("cities", 0) or 0))
                pop = int(float(row.get("population", row.get("pop", 0)) or 0))
                wonders = int(float(row.get("wonders", 0) or 0))
                score = int(float(row.get("score", 0) or 0))
                sci = float(row.get("science", 0) or 0.0)
                prod = float(row.get("production", 0) or 0.0)
                if turn <= 100:
                    t100_cities = cities
                if turn <= 150:
                    t150_wonders = wonders
                final_turn = turn
                final_cities = cities
                final_pop = pop
                final_wonders = wonders
                final_score = score
                last_sci = sci
                last_prod = prod

    score_no_w = max(0, final_score - 25 * final_wonders)
    # Approximate solvency-gated real_vts_no_wonders fallback
    real_vts = float(score_no_w) * 0.05 + 1.5 * final_cities + 0.4 * final_pop + 0.1 * (last_sci + last_prod)
    return {
        "seat": seat,
        "teacher_tag": job.teacher_kind,
        "map_script": job.map_script,
        "seed": job.seed,
        "final_turn": final_turn,
        "T100_cities": t100_cities,
        "T100_workers": t100_workers,
        "T100_improved_plots": t100_imp,
        "T150_wonders": t150_wonders,
        "t150_wonder_scrub_pass": (t150_wonders <= 2),
        "final_cities": final_cities,
        "final_pop": final_pop,
        "final_wonders": final_wonders,
        "final_score": final_score,
        "final_score_no_wonders": score_no_w,
        "final_victory_id": -1,
        "final_victory_type": "NONE",
        "won": False,
        "real_vts_no_wonders": round(real_vts, 6),
        "meta_source": "summary_csv_fallback",
    }


def passes_p0_floor_filter(
    meta: Mapping[str, Any],
    *,
    scrub_wonders: bool = True,
    min_t100_cities: int = 0,
    min_t100_improved: int = 0,
    min_real_vts: Optional[float] = None,
) -> Tuple[bool, str]:
    """Evaluate fast per-game P0 wonder & real-economy floor gates."""
    if scrub_wonders:
        if meta.get("t150_wonder_scrub_pass") is False:
            return False, f"wonder_scrub(T150={meta.get('T150_wonders')})"
        t150_w = meta.get("T150_wonders")
        if t150_w is not None and int(t150_w) > 2:
            return False, f"wonder_scrub(T150={t150_w})"

    final_turn = int(meta.get("final_turn", 0) or 0)
    if min_t100_cities > 0 and final_turn >= 100:
        c100 = int(meta.get("T100_cities", 0) or 0)
        if c100 < min_t100_cities:
            return False, f"T100_cities({c100}<{min_t100_cities})"

    if min_t100_improved > 0 and final_turn >= 100:
        imp100 = int(meta.get("T100_improved_plots", 0) or 0)
        if imp100 < min_t100_improved:
            return False, f"T100_improved({imp100}<{min_t100_improved})"

    if min_real_vts is not None:
        vts = float(meta.get("real_vts_no_wonders", -1e9))
        if not math.isfinite(vts) or vts < float(min_real_vts):
            return False, f"real_vts({vts:.2f}<{min_real_vts:.2f})"

    return True, "pass"


def run_single_teacher_job(
    job: TeacherGameJob,
    *,
    binary: Path,
    db_path: Path,
    lua_root: Optional[Path],
    shm_root: Path,
    raw_out_dir: Path,
    m13_env: Mapping[str, str],
    timeout_s: float = 240.0,
    scrub_wonders: bool = True,
    min_t100_cities: int = 0,
    min_t100_improved: int = 0,
    min_real_vts: Optional[float] = None,
    resume: bool = True,
) -> TeacherJobOutcome:
    """Execute one `civ5-headless` teacher game in `/dev/shm` and save filtered output."""
    dst_fct1 = raw_out_dir / f"{job.game_id}.fct1"
    dst_meta = raw_out_dir / f"{job.game_id}_meta.json"
    if resume and dst_meta.exists() and dst_fct1.exists() and dst_fct1.stat().st_size > 24:
        try:
            meta = json.loads(dst_meta.read_text(encoding="utf-8"))
            return TeacherJobOutcome(
                game_id=job.game_id,
                teacher_kind=job.teacher_kind,
                map_script=job.map_script,
                seed=job.seed,
                ok=True,
                kept=True,
                drop_reason="resumed",
                returncode=0,
                elapsed_s=0.0,
                fct1_path=str(dst_fct1),
                meta_path=str(dst_meta),
                fct1_bytes=dst_fct1.stat().st_size,
                meta=meta,
            )
        except Exception:
            pass

    job_shm = shm_root / f"job_{job.game_id}_{os.getpid()}_{threading.get_ident()}"
    t0 = time.perf_counter()
    try:
        job_shm.mkdir(parents=True, exist_ok=True)
        cmd, env, fct1_path, meta_path, summary_csv = build_teacher_command_and_env(
            job,
            binary=binary,
            db_path=db_path,
            lua_root=lua_root,
            work_dir=job_shm,
            m13_env=m13_env,
        )
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        elapsed_s = time.perf_counter() - t0
        if proc.returncode != 0:
            err_tail = ((proc.stderr or "") + "\n" + (proc.stdout or ""))[-400:].strip()
            return TeacherJobOutcome(
                game_id=job.game_id,
                teacher_kind=job.teacher_kind,
                map_script=job.map_script,
                seed=job.seed,
                ok=False,
                kept=False,
                drop_reason=f"rc={proc.returncode}",
                returncode=proc.returncode,
                elapsed_s=elapsed_s,
                error=err_tail,
            )

        if meta_path.exists() and meta_path.stat().st_size > 2:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            meta = _fallback_meta_from_summary(summary_csv, job, seat=0)

        meta["game_id"] = job.game_id
        meta["map_script"] = job.map_script
        meta["seed"] = job.seed
        meta.setdefault("teacher_tag", job.teacher_kind)

        has_fct1 = fct1_path.exists() and fct1_path.stat().st_size > 24
        fct1_size = fct1_path.stat().st_size if has_fct1 else 0

        keep, reason = passes_p0_floor_filter(
            meta,
            scrub_wonders=scrub_wonders,
            min_t100_cities=min_t100_cities,
            min_t100_improved=min_t100_improved,
            min_real_vts=min_real_vts,
        )
        if not has_fct1:
            keep = False
            reason = "no_fct1_emitted"

        if keep:
            raw_out_dir.mkdir(parents=True, exist_ok=True)
            tmp_fct1 = raw_out_dir / f".{job.game_id}.fct1.tmp"
            shutil.copy2(fct1_path, tmp_fct1)
            os.replace(tmp_fct1, dst_fct1)

            tmp_meta = raw_out_dir / f".{job.game_id}_meta.json.tmp"
            tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_meta, dst_meta)

        return TeacherJobOutcome(
            game_id=job.game_id,
            teacher_kind=job.teacher_kind,
            map_script=job.map_script,
            seed=job.seed,
            ok=True,
            kept=keep,
            drop_reason=reason,
            returncode=0,
            elapsed_s=elapsed_s,
            fct1_path=str(dst_fct1) if keep else None,
            meta_path=str(dst_meta) if keep else None,
            fct1_bytes=fct1_size,
            meta=meta,
        )
    except subprocess.TimeoutExpired:
        return TeacherJobOutcome(
            game_id=job.game_id,
            teacher_kind=job.teacher_kind,
            map_script=job.map_script,
            seed=job.seed,
            ok=False,
            kept=False,
            drop_reason="timeout",
            returncode=-1,
            elapsed_s=time.perf_counter() - t0,
            error=f"timeout after {timeout_s}s",
        )
    except Exception as exc:
        return TeacherJobOutcome(
            game_id=job.game_id,
            teacher_kind=job.teacher_kind,
            map_script=job.map_script,
            seed=job.seed,
            ok=False,
            kept=False,
            drop_reason="exception",
            returncode=-1,
            elapsed_s=time.perf_counter() - t0,
            error=str(exc),
        )
    finally:
        shutil.rmtree(job_shm, ignore_errors=True)


# ============================================================================
# Top-40% Real-Economy Selector & Compact BCDataset Shard Packer (`--merge`)
# ============================================================================

def discover_fct1_and_meta(input_dirs: Sequence[Path]) -> List[Tuple[Path, Dict[str, Any]]]:
    """Recursively locate `(game.fct1, meta_dict)` pairs across one or more directories."""
    pairs: List[Tuple[Path, Dict[str, Any]]] = []
    seen: set[Path] = set()
    for root in input_dirs:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*.fct1")):
            rp = p.resolve()
            if rp in seen or p.name.startswith("shard_") or p.name.startswith("."):
                continue
            seen.add(rp)
            meta_p = p.with_name(f"{p.stem}_meta.json")
            meta: Dict[str, Any] = {}
            if meta_p.exists() and meta_p.is_file():
                try:
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
            pairs.append((p, meta))
    return pairs


def filter_top_real_economy_games(
    pairs: Sequence[Tuple[Path, Dict[str, Any]]],
    *,
    top_frac: float = 0.40,
    scrub_wonders: bool = True,
    min_t100_cities: int = 0,
    min_t100_improved: int = 0,
    stratify_by_bucket: bool = True,
) -> Tuple[List[Tuple[Path, Dict[str, Any]]], Dict[str, Any]]:
    """Apply Council 1/2 P0 wonder scrub + economy floors + top-`top_frac` `real_vts_no_wonders` selection."""
    eligible: List[Tuple[Path, Dict[str, Any]]] = []
    drop_counts: Dict[str, int] = {}

    for p, meta in pairs:
        ok, reason = passes_p0_floor_filter(
            meta,
            scrub_wonders=scrub_wonders,
            min_t100_cities=min_t100_cities,
            min_t100_improved=min_t100_improved,
        )
        if not ok:
            key = reason.split("(")[0]
            drop_counts[key] = drop_counts.get(key, 0) + 1
            continue
        eligible.append((p, meta))

    frac = float(np.clip(top_frac, 0.0, 1.0))
    if not eligible or frac <= 0.0:
        return [], {
            "total_input_games": len(pairs),
            "eligible_after_floors": len(eligible),
            "selected_games": 0,
            "drop_counts": drop_counts,
        }

    def _score(item: Tuple[Path, Dict[str, Any]]) -> Tuple[float, int, float]:
        m = item[1]
        vts = float(m.get("real_vts_no_wonders", 0.0) or 0.0)
        won = 1 if m.get("won") else 0
        c100 = float(m.get("T100_cities", 0) or 0.0)
        return (vts, won, c100)

    selected: List[Tuple[Path, Dict[str, Any]]] = []
    bucket_stats: Dict[str, Dict[str, Any]] = {}

    if stratify_by_bucket:
        buckets: Dict[str, List[Tuple[Path, Dict[str, Any]]]] = {}
        for item in eligible:
            m = item[1]
            tag = str(m.get("teacher_tag", "teacher"))
            mp = str(m.get("map_script", "unknown"))
            bkey = f"{tag}:{mp}"
            buckets.setdefault(bkey, []).append(item)

        for bkey, items in sorted(buckets.items()):
            items_sorted = sorted(items, key=_score, reverse=True)
            k_keep = max(1, int(math.ceil(len(items_sorted) * frac)))
            kept_b = items_sorted[:k_keep]
            selected.extend(kept_b)
            vts_vals = [float(x[1].get("real_vts_no_wonders", 0.0) or 0.0) for x in kept_b]
            bucket_stats[bkey] = {
                "eligible": len(items_sorted),
                "selected": len(kept_b),
                "min_selected_vts": min(vts_vals) if vts_vals else 0.0,
                "median_selected_vts": float(np.median(vts_vals)) if vts_vals else 0.0,
            }
    else:
        items_sorted = sorted(eligible, key=_score, reverse=True)
        k_keep = max(1, int(math.ceil(len(items_sorted) * frac)))
        selected = items_sorted[:k_keep]

    all_vts = [float(x[1].get("real_vts_no_wonders", 0.0) or 0.0) for x in selected]
    stats = {
        "total_input_games": len(pairs),
        "eligible_after_floors": len(eligible),
        "selected_games": len(selected),
        "top_frac": frac,
        "drop_counts": drop_counts,
        "selected_vts_min": float(min(all_vts)) if all_vts else 0.0,
        "selected_vts_median": float(np.median(all_vts)) if all_vts else 0.0,
        "selected_vts_max": float(max(all_vts)) if all_vts else 0.0,
        "by_bucket": bucket_stats,
    }
    return selected, stats


def _estimate_bcdataset_bytes(epochs: Sequence[WorldEpochRecord], decisions: Sequence[DecisionRecord]) -> int:
    # Accurate size estimator matching write_fct1_shard (without serializing twice):
    #   Epoch: meta(44B) + feat(64*24*2=3072) + type(64) + mask(64) + qr(256) + rel(4096) + aux(256) = 7852B
    #   Decision: meta(12B) + act_feat(32) + act_qr(4) + K*(32+1+1+4 = 38B)
    ep_bytes = len(epochs) * 7852
    dec_bytes = sum(48 + int(d.cand_feat.shape[0]) * 38 for d in decisions)
    return 32 + ep_bytes + dec_bytes


def pack_selected_games_to_bc_shards(
    selected: Sequence[Tuple[Path, Dict[str, Any]]],
    out_dir: Path,
    *,
    target_shard_mb: float = 80.0,
    micro_keep_rate: float = 0.15,
    scrub_wonders: bool = True,
    compress_ext: str = "",
    seed: int = 42,
) -> Dict[str, Any]:
    """Convert selected C++ `.fct1` games into `~50-100 MB` packed `BCDataset` `.fct1` shards."""
    (
        cpp_fct1_files_to_bc_dataset,
        _read_cpp_fct1_stream,
        _DecisionRecord,
        PureCivFormerBCDataset,
        _WorldEpochRecord,
        _read_fct1_shard,
        write_fct1_shard,
    ) = _lazy_bc_imports()
    out_dir.mkdir(parents=True, exist_ok=True)
    target_bytes = max(1_000_000, int(float(target_shard_mb) * 1024 * 1024))
    suffix = f".fct1{compress_ext}" if compress_ext else ".fct1"

    buf_epochs: List[WorldEpochRecord] = []
    buf_decisions: List[DecisionRecord] = []
    buf_games = 0
    buf_est_bytes = 32

    shards_meta: List[Dict[str, Any]] = []
    total_epochs = 0
    total_decisions = 0
    total_bytes = 0
    domain_totals: Dict[str, int] = {name: 0 for name in SUBSYSTEM_NAMES}

    def _flush_shard() -> None:
        nonlocal buf_epochs, buf_decisions, buf_games, buf_est_bytes
        nonlocal total_epochs, total_decisions, total_bytes
        if not buf_decisions:
            return
        shard_idx = len(shards_meta)
        shard_path = out_dir / f"shard_{shard_idx:04d}{suffix}"
        written = write_fct1_shard(shard_path, buf_epochs, buf_decisions)
        ds_tmp = PureCivFormerBCDataset(buf_epochs, buf_decisions)
        d_counts = {SUBSYSTEM_NAMES[s]: c for s, c in ds_tmp.domain_counts().items()}
        for k_name, cnt in d_counts.items():
            domain_totals[k_name] = domain_totals.get(k_name, 0) + cnt
        shards_meta.append(
            {
                "shard_idx": shard_idx,
                "path": str(shard_path),
                "games": buf_games,
                "epochs": len(buf_epochs),
                "decisions": len(buf_decisions),
                "bytes": written,
                "domain_counts": d_counts,
            }
        )
        total_epochs += len(buf_epochs)
        total_decisions += len(buf_decisions)
        total_bytes += written
        buf_epochs = []
        buf_decisions = []
        buf_games = 0
        buf_est_bytes = 32

    t0 = time.perf_counter()
    next_game_id = 0
    for idx, (fct1_path, meta) in enumerate(selected):
        ds = cpp_fct1_files_to_bc_dataset(
            [fct1_path],
            filter_meta_by_path={str(fct1_path): meta},
            micro_keep_rate=micro_keep_rate,
            scrub_wonders=scrub_wonders,
            seed=int(seed) + idx,
            allow_truncated=True,
        )
        if len(ds) == 0:
            continue

        # Re-index game_id globally across shards so train/val splits never collide
        local_gid_map: Dict[int, int] = {}
        ep_offset = len(buf_epochs)
        for ep in ds.epochs:
            gid = local_gid_map.get(ep.game_id)
            if gid is None:
                gid = next_game_id
                local_gid_map[ep.game_id] = gid
                next_game_id += 1
            ep.game_id = gid
            buf_epochs.append(ep)
        for d in ds.decisions:
            d.epoch_idx += ep_offset
            buf_decisions.append(d)

        buf_games += 1
        buf_est_bytes += _estimate_bcdataset_bytes(ds.epochs, ds.decisions)
        if buf_est_bytes >= target_bytes:
            _flush_shard()

    _flush_shard()
    elapsed_s = time.perf_counter() - t0

    return {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "num_shards": len(shards_meta),
        "total_games_packed": sum(s["games"] for s in shards_meta),
        "total_epochs": total_epochs,
        "total_decisions": total_decisions,
        "total_bytes": total_bytes,
        "elapsed_s": round(elapsed_s, 3),
        "throughput_mb_s": round((total_bytes / (1024 * 1024)) / max(elapsed_s, 1e-6), 2),
        "domain_counts": domain_totals,
        "shards": shards_meta,
    }


# ============================================================================
# CLI Modes (`--worker`, `--merge`, `--local-smoke`)
# ============================================================================

def run_worker_mode(args: argparse.Namespace) -> int:
    binary = Path(args.binary)
    db_path = Path(args.db)
    lua_root = Path(args.lua_root) if args.lua_root else None
    out_dir = Path(args.out_dir)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    shm_root = Path(args.shm_dir) if args.shm_dir else default_shm_root()
    shm_root.mkdir(parents=True, exist_ok=True)

    m13_dir = Path(args.m13_dir) if args.m13_dir else None
    m13_env = discover_m13_env(m13_dir, nn_mode=args.m13_mode, nn_temp=args.m13_temp)
    eff_m13_ratio = float(args.m13_ratio) if ("CIV5_NN_WEIGHTS" in m13_env) else 0.0
    if float(args.m13_ratio) > 0.0 and eff_m13_ratio == 0.0:
        _log("M13 weights not found under --m13-dir; running 100% Deity CP teacher games.")

    maps = parse_maps(args.maps)
    jobs = plan_teacher_jobs(
        num_games=args.games,
        vm_id=args.vm_id,
        seed_base=args.seed_base,
        maps=maps,
        m13_ratio=eff_m13_ratio,
        turns=args.turns,
        players=args.players,
        minors=args.minors,
        world_size=args.world_size,
        game_speed=args.game_speed,
        deity_handicap=args.seat0_handicap,
        opp_handicap=args.opp_handicap,
        opp_handicap_pct=args.opp_handicap_pct,
    )

    _log(
        f"worker vm={args.vm_id}: planned {len(jobs)} games "
        f"(m13_ratio={eff_m13_ratio:.2f}, maps={maps}, workers={args.workers}, shm={shm_root})"
    )

    manifest_path = out_dir / f"worker_vm{args.vm_id:02d}_manifest.jsonl"
    t0 = time.perf_counter()
    completed = 0
    kept_n = 0
    failed_n = 0
    total_fct1_bytes = 0
    outcomes: List[TeacherJobOutcome] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        futs = [
            ex.submit(
                run_single_teacher_job,
                job,
                binary=binary,
                db_path=db_path,
                lua_root=lua_root,
                shm_root=shm_root,
                raw_out_dir=raw_dir,
                m13_env=m13_env,
                timeout_s=args.timeout,
                scrub_wonders=not args.no_scrub_wonders,
                min_t100_cities=args.min_t100_cities,
                min_t100_improved=args.min_t100_improved,
                min_real_vts=args.min_real_vts,
                resume=args.resume,
            )
            for job in jobs
        ]
        with manifest_path.open("a", encoding="utf-8") as mf:
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                outcomes.append(res)
                completed += 1
                if not res.ok:
                    failed_n += 1
                elif res.kept:
                    kept_n += 1
                    total_fct1_bytes += res.fct1_bytes
                mf.write(json.dumps(asdict(res)) + "\n")
                mf.flush()
                if completed % max(1, min(20, len(jobs))) == 0 or completed == len(jobs):
                    dt_s = time.perf_counter() - t0
                    _log(
                        f"progress {completed}/{len(jobs)} "
                        f"kept={kept_n} failed={failed_n} "
                        f"raw_mb={total_fct1_bytes / (1024 * 1024):.1f} "
                        f"rate={completed / max(dt_s, 1e-3):.2f} games/s"
                    )

    if args.pack_shards:
        pairs = discover_fct1_and_meta([raw_dir])
        selected, fstats = filter_top_real_economy_games(
            pairs,
            top_frac=args.top_frac,
            scrub_wonders=not args.no_scrub_wonders,
            min_t100_cities=args.min_t100_cities,
            min_t100_improved=args.min_t100_improved,
            stratify_by_bucket=not args.no_stratify,
        )
        pack_res = pack_selected_games_to_bc_shards(
            selected,
            out_dir / "shards",
            target_shard_mb=args.target_shard_mb,
            micro_keep_rate=args.micro_keep_rate,
            scrub_wonders=not args.no_scrub_wonders,
            compress_ext=args.compress_ext,
            seed=args.seed_base + args.vm_id,
        )
        (out_dir / "shards" / "p0_bc_manifest.json").write_text(
            json.dumps({"filter": fstats, "pack": pack_res}, indent=2) + "\n", encoding="utf-8"
        )
        _log(
            f"packed {pack_res['num_shards']} shard(s), "
            f"{pack_res['total_decisions']:,} decisions ({pack_res['total_bytes'] / (1024 * 1024):.2f} MB)"
        )

    return 0 if failed_n < len(jobs) or len(jobs) == 0 else 1


def run_merge_mode(args: argparse.Namespace) -> int:
    in_dirs = [Path(p) for p in args.input_dirs]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = discover_fct1_and_meta(in_dirs)
    _log(f"merge: discovered {len(pairs)} raw .fct1 games across {len(in_dirs)} dir(s)")

    selected, filter_stats = filter_top_real_economy_games(
        pairs,
        top_frac=args.top_frac,
        scrub_wonders=not args.no_scrub_wonders,
        min_t100_cities=args.min_t100_cities,
        min_t100_improved=args.min_t100_improved,
        stratify_by_bucket=not args.no_stratify,
    )
    _log(
        f"merge: selected {len(selected)}/{len(pairs)} games "
        f"(eligible={filter_stats['eligible_after_floors']}, top_frac={args.top_frac:.2f})"
    )

    pack_stats = pack_selected_games_to_bc_shards(
        selected,
        out_dir,
        target_shard_mb=args.target_shard_mb,
        micro_keep_rate=args.micro_keep_rate,
        scrub_wonders=not args.no_scrub_wonders,
        compress_ext=args.compress_ext,
        seed=args.seed_base,
    )

    manifest = {"filter": filter_stats, "pack": pack_stats}
    manifest_path = out_dir / "p0_bc_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    _log(
        f"merge complete: {pack_stats['num_shards']} shards, "
        f"{pack_stats['total_epochs']:,} epochs, {pack_stats['total_decisions']:,} decisions, "
        f"{pack_stats['total_bytes'] / (1024 * 1024):.2f} MB "
        f"({pack_stats['throughput_mb_s']:.1f} MB/s) -> {manifest_path}"
    )
    return 0


def run_local_smoke(args: argparse.Namespace) -> int:
    """Fast 2-game local smoke test (<10s) exercising worker + merge + shard verification."""
    t0 = time.perf_counter()
    binary = Path(args.binary) if args.binary else DEFAULT_LOCAL_BINARY
    data_dir = Path(args.lua_root).parent if args.lua_root else DEFAULT_LOCAL_DATA_DIR
    db_path = Path(args.db) if args.db else (data_dir / "equal.db")
    lua_root = Path(args.lua_root) if args.lua_root else (data_dir / "lua")

    if not binary.exists():
        _log(f"ERROR: local civ5-headless binary not found at {binary}")
        return 1
    if not db_path.exists():
        _log(f"ERROR: local equal.db not found at {db_path}")
        return 1

    smoke_root = Path(args.out_dir) if args.out_dir else (default_shm_root() / f"smoke_{os.getpid()}")
    raw_dir = smoke_root / "raw"
    shards_dir = smoke_root / "shards"
    shm_root = smoke_root / "shm"
    raw_dir.mkdir(parents=True, exist_ok=True)
    shm_root.mkdir(parents=True, exist_ok=True)

    m13_dir = Path(args.m13_dir) if args.m13_dir else None
    m13_env = discover_m13_env(m13_dir, nn_mode=args.m13_mode, nn_temp=args.m13_temp)
    eff_ratio = 0.5 if ("CIV5_NN_WEIGHTS" in m13_env) else 0.0

    jobs = plan_teacher_jobs(
        num_games=2,
        vm_id=0,
        seed_base=7770,
        maps=("Pangaea.lua", "Continents.lua"),
        m13_ratio=eff_ratio,
        turns=min(int(args.turns), 20) if args.turns else 20,
        players=4,
        minors=6,
        world_size="WORLDSIZE_TINY",
        game_speed="GAMESPEED_QUICK",
        deity_handicap="HANDICAP_PRINCE",
        opp_handicap="HANDICAP_PRINCE",
        opp_handicap_pct=100,
    )

    _log(f"local-smoke: launching 2 games in parallel ({binary.name}, turns={jobs[0].turns})")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [
            ex.submit(
                run_single_teacher_job,
                job,
                binary=binary,
                db_path=db_path,
                lua_root=lua_root,
                shm_root=shm_root,
                raw_out_dir=raw_dir,
                m13_env=m13_env,
                timeout_s=60.0,
                scrub_wonders=False,
                min_t100_cities=0,
                min_t100_improved=0,
                resume=False,
            )
            for job in jobs
        ]
        results = [f.result() for f in futs]

    ok_games = sum(1 for r in results if r.ok)
    fct1_games = sum(1 for r in results if r.kept and r.fct1_path)
    for r in results:
        _log(
            f"  game={r.game_id} ok={r.ok} kept={r.kept} reason={r.drop_reason} "
            f"elapsed={r.elapsed_s:.2f}s fct1_bytes={r.fct1_bytes}"
        )

    pairs = discover_fct1_and_meta([raw_dir])
    if pairs:
        selected, fstats = filter_top_real_economy_games(pairs, top_frac=1.0, scrub_wonders=False)
        pack_stats = pack_selected_games_to_bc_shards(
            selected,
            shards_dir,
            target_shard_mb=50.0,
            micro_keep_rate=args.micro_keep_rate,
            scrub_wonders=False,
        )
        # Round-trip verify every packed shard via read_fct1_shard
        _, _, _, _, _, read_fct1_shard, _ = _lazy_bc_imports()
        for sh in pack_stats["shards"]:
            eps, decs = read_fct1_shard(sh["path"])
            assert len(eps) == sh["epochs"] and len(decs) == sh["decisions"]
        _log(
            f"local-smoke shards verified: {pack_stats['num_shards']} shard(s), "
            f"{pack_stats['total_epochs']} epochs, {pack_stats['total_decisions']} decisions"
        )
    else:
        _log(
            "local-smoke note: civ5-headless completed cleanly, no FCT1 frames emitted "
            "(rebuild binary with CIV5_FC_FCT1_PATH teacher bridge to emit live .fct1 streams)."
        )

    wall_s = time.perf_counter() - t0
    _log(f"local-smoke DONE in {wall_s:.2f}s (ok={ok_games}/2, fct1_emitted={fct1_games}/2)")
    return 0 if ok_games == 2 else 1


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Distributed P0 Teacher Data Collector & BCDataset Shard Packer")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--worker", action="store_true", help="Run parallel civ5-headless teacher workers")
    mode.add_argument("--merge", action="store_true", help="Filter top-40% real-economy games and pack BCDataset shards")
    mode.add_argument("--local-smoke", action="store_true", help="Run 2-game local smoke test (<10s)")

    # Binary & asset paths
    p.add_argument("--binary", default=str(DEFAULT_LOCAL_BINARY), help="Path to civ5-headless binary")
    p.add_argument("--db", default=str(DEFAULT_LOCAL_DATA_DIR / "equal.db"), help="Path to equal.db")
    p.add_argument("--lua-root", default=str(DEFAULT_LOCAL_DATA_DIR / "lua"), help="Path to Lua scripts root")
    p.add_argument("--m13-dir", default="", help="Directory containing M13 policy_v3.cvnn + specialist weights")
    p.add_argument("--m13-mode", default="greedy", choices=("greedy", "sample"))
    p.add_argument("--m13-temp", type=float, default=0.25)

    # Worker scheduling & game parameters
    p.add_argument("--out-dir", default="", help="Output directory (worker raw/ or merge shards/)")
    p.add_argument("--shm-dir", default="", help="RAM disk scratch dir (default: /dev/shm/p0_teacher_bc)")
    p.add_argument("--vm-id", type=int, default=0, help="Unique VM index for disjoint seed partitioning")
    p.add_argument("--seed-base", type=int, default=100_000)
    p.add_argument("--games", type=int, default=200, help="Games to collect on this worker")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    p.add_argument("--m13-ratio", type=float, default=0.50, help="Fraction of M13 vs Deity CP teacher games")
    p.add_argument("--maps", default="Pangaea.lua,Continents.lua,Archipelago.lua")
    p.add_argument("--turns", type=int, default=350)
    p.add_argument("--players", type=int, default=6)
    p.add_argument("--minors", type=int, default=12)
    p.add_argument("--world-size", default="WORLDSIZE_SMALL")
    p.add_argument("--game-speed", default="GAMESPEED_STANDARD")
    p.add_argument("--seat0-handicap", default="HANDICAP_PRINCE")
    p.add_argument("--opp-handicap", default="HANDICAP_DEITY")
    p.add_argument("--opp-handicap-pct", type=int, default=100)
    p.add_argument("--timeout", type=float, default=240.0)
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--pack-shards", action="store_true", help="Also pack filtered shards at end of --worker run")

    # P0 filtering & merge shard packing
    p.add_argument("--input-dirs", nargs="+", default=[], help="Raw .fct1 directories for --merge")
    p.add_argument("--top-frac", type=float, default=0.40, help="Keep top-K fraction by real_vts_no_wonders")
    p.add_argument("--min-t100-cities", type=int, default=3, help="Minimum T100_cities floor (0 disables)")
    p.add_argument("--min-t100-improved", type=int, default=4, help="Minimum T100_improved_plots floor (0 disables)")
    p.add_argument("--min-real-vts", type=float, default=None, help="Optional hard floor on real_vts_no_wonders")
    p.add_argument("--no-scrub-wonders", action="store_true", help="Disable T150_wonders <= 2 wonder-hoard scrub")
    p.add_argument("--no-stratify", action="store_true", help="Disable per-(teacher,map) stratified top-frac filter")
    p.add_argument("--micro-keep-rate", type=float, default=0.15, help="Routine micro keep probability (default 0.15)")
    p.add_argument("--target-shard-mb", type=float, default=80.0, help="Target shard size in MB (50-100 MB)")
    p.add_argument("--compress-ext", default="", choices=("", ".zst", ".gz"), help="Optional shard compression")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.local_smoke:
        return run_local_smoke(args)
    if args.worker:
        if not args.out_dir:
            args.out_dir = str(REPO_ROOT / "runs" / f"p0_teacher_vm{args.vm_id:02d}")
        return run_worker_mode(args)
    if args.merge:
        if not args.input_dirs:
            raise SystemExit("--merge requires at least one directory via --input-dirs")
        if not args.out_dir:
            args.out_dir = str(REPO_ROOT / "runs" / "p0_bc_shards")
        return run_merge_mode(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
