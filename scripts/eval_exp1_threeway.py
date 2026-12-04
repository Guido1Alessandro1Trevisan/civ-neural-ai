#!/usr/bin/env python3
"""Exp1 Post-Pilot 3-Way Matched Multi-VM Certified Evaluator (M10 vs Arm A vs Arm B).

Runs a strictly matched 3-arm evaluation (`M10`, `ArmA`, `ArmB`) on
`civ5-headless-v3-pgo-avx2-clean` with `CIV5_W11_ECON_FIXES=0`,
`CIV5_WAR_BRIBE_NN_ENABLE=0`, and `CIV5_NN_CITY_FOCUS_ENABLE=0`.

5 strictly separated blocks (36 independent fresh matched seeds each =
12 seeds x 3 maps `Pangaea.lua`, `Continents.lua`, `Archipelago.lua`,
rotating 1 NN seat `0..5` per seed, base seed `950001`):

  1. `Ancient_Solo1v5_Fair_T600`    (PRIMARY — `--era ERA_ANCIENT`, `--turns 600`, Fair Prince)   108g
  2. `Ancient_Solo1v5_King100_T600` (SECONDARY — `--era ERA_ANCIENT`, `--turns 600`, King:100)    108g
  3. `Ancient_Solo1v5_Emp100_T600`  (SECONDARY — `--era ERA_ANCIENT`, `--turns 600`, Emperor:100) 108g
  4. `Ren_Solo1v5_Fair_T300`        (LATER-ERA — `--era ERA_RENAISSANCE`, `--turns 300`, Fair)    108g
  5. `Ren_Solo1v5_King100_T300`     (LATER-ERA — `--era ERA_RENAISSANCE`, `--turns 300`, King:100)108g
  -----------------------------------------------------------------------------------------------
  TOTAL = 540 games across all 3 arms (180 games/arm).

Scientific Guarantees:
  1. Reuses canonical `parse_terminal_game_record`, `CIV5_*` env sanitization,
     LPT sharding (T600 strictly before T300), `/dev/shm` + `libmimalloc.so.2`,
     and `civ_ai.civ5.eval.stats_ci` map-seed clustered bootstrap & exact McNemar.
  2. 100% Accounting (`scheduled == counted`) per block and per arm across all
     4 terminal statuses (`engine_victory`, `time_victory`, `external_cutoff`,
     `missing`), reporting median `end_turn` and victory-type breakdown.
  3. Strictly separate block reporting — NEVER pools Ancient with Later-Era!
     Reports `n_seeds=36` and map-seed clustered 95% CIs for all 3 pairwise
     comparisons (`Arm A - M10`, `Arm B - M10`, `Arm B - Arm A`) on `TrueVic%`,
     `Cond TrueVic%`, `VTS%`, and `Score%` on EVERY named block.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# Ensure sibling `scripts/eval_gate1_rebaseline.py` is importable regardless of CWD
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import eval_gate1_rebaseline as eg1  # noqa: E402

# Re-export canonical constants & helpers from eval_gate1_rebaseline
OUTCOME_STATUSES = eg1.OUTCOME_STATUSES
DEFAULT_LINUX_MIMALLOC = eg1.DEFAULT_LINUX_MIMALLOC
DEFAULT_DB = eg1.DEFAULT_DB
DEFAULT_GAME_CWD = eg1.DEFAULT_GAME_CWD
DEFAULT_SIZE = eg1.DEFAULT_SIZE
DEFAULT_SPEED = eg1.DEFAULT_SPEED
DEFAULT_HANDICAP = eg1.DEFAULT_HANDICAP
DEFAULT_PLAYERS = eg1.DEFAULT_PLAYERS
DEFAULT_BIN_CLEAN = eg1.DEFAULT_BIN_CLEAN
MAPS = eg1.MAPS
VICTORY_ID_MAP = eg1.VICTORY_ID_MAP

ArmSpec = eg1.ArmSpec
build_clean_game_env = eg1.build_clean_game_env
estimate_job_cost = eg1.estimate_job_cost
lpt_shard_jobs = eg1.lpt_shard_jobs
parse_terminal_game_record = eg1.parse_terminal_game_record

SUITE_NAME = "exp1_threeway"
SHARD_KIND = "exp1_threeway_shard"
MERGED_KIND = "exp1_threeway_merged_report"

# Fresh disjoint seed range (between gate1/exp1_eval <870k and w10c >=960k)
DEFAULT_SEED0 = 950001
DEFAULT_TIMEOUT_SEC = 900

ARM_ROLES: Tuple[str, ...] = ("M10", "A", "B")
PAIRWISE_COMPARISONS: Tuple[Tuple[str, str, str], ...] = (
    ("arma_minus_m10", "M10", "A"),
    ("armb_minus_m10", "M10", "B"),
    ("armb_minus_arma", "A", "B"),
)


# ---------------------------------------------------------------------------
# Block Specifications (5 Strictly Separated Blocks = 540 Total Games)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ThreeWayBlockSpec:
    name: str
    tier: str  # "primary", "secondary", "later_era"
    start_era: str  # "ERA_ANCIENT" or "ERA_RENAISSANCE"
    max_turns: int
    seeds_per_map: int = 12
    opp_handicap: Optional[str] = None
    handicap_pct: Optional[int] = None
    mode: str = "solo1v5"

    @property
    def games_per_arm(self) -> int:
        return self.seeds_per_map * len(MAPS)

    @property
    def expected_total_games(self) -> int:
        return len(ARM_ROLES) * self.games_per_arm

    @property
    def clusters_per_arm(self) -> int:
        return self.seeds_per_map * len(MAPS)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "tier": self.tier,
            "mode": self.mode,
            "start_era": self.start_era,
            "max_turns": self.max_turns,
            "seeds_per_map": self.seeds_per_map,
            "opp_handicap": self.opp_handicap,
            "handicap_pct": self.handicap_pct,
            "games_per_arm": self.games_per_arm,
            "expected_total_games": self.expected_total_games,
            "clusters_per_arm": self.clusters_per_arm,
        }


THREEWAY_BLOCKS: Tuple[ThreeWayBlockSpec, ...] = (
    # 1. PRIMARY — Ancient Fair Prince T600 (36 seeds x 3 arms = 108g)
    ThreeWayBlockSpec(
        name="Ancient_Solo1v5_Fair_T600",
        tier="primary",
        start_era="ERA_ANCIENT",
        max_turns=600,
        seeds_per_map=12,
        opp_handicap=None,
        handicap_pct=None,
    ),
    # 2. SECONDARY — Ancient King:100 T600 (36 seeds x 3 arms = 108g)
    ThreeWayBlockSpec(
        name="Ancient_Solo1v5_King100_T600",
        tier="secondary",
        start_era="ERA_ANCIENT",
        max_turns=600,
        seeds_per_map=12,
        opp_handicap="HANDICAP_KING",
        handicap_pct=100,
    ),
    # 3. SECONDARY — Ancient Emperor:100 T600 (36 seeds x 3 arms = 108g)
    ThreeWayBlockSpec(
        name="Ancient_Solo1v5_Emp100_T600",
        tier="secondary",
        start_era="ERA_ANCIENT",
        max_turns=600,
        seeds_per_map=12,
        opp_handicap="HANDICAP_EMPEROR",
        handicap_pct=100,
    ),
    # 4. LATER-ERA CONVERSION — Renaissance Fair Prince T300 (36 seeds x 3 arms = 108g)
    ThreeWayBlockSpec(
        name="Ren_Solo1v5_Fair_T300",
        tier="later_era",
        start_era="ERA_RENAISSANCE",
        max_turns=300,
        seeds_per_map=12,
        opp_handicap=None,
        handicap_pct=None,
    ),
    # 5. LATER-ERA CONVERSION — Renaissance King:100 T300 (36 seeds x 3 arms = 108g)
    ThreeWayBlockSpec(
        name="Ren_Solo1v5_King100_T300",
        tier="later_era",
        start_era="ERA_RENAISSANCE",
        max_turns=300,
        seeds_per_map=12,
        opp_handicap="HANDICAP_KING",
        handicap_pct=100,
    ),
)


# ---------------------------------------------------------------------------
# Canonical CLI Construction & 3-Arm Matched Job Expansion
# ---------------------------------------------------------------------------
def build_civ5_cmd(
    *,
    binary: str,
    db_path: str,
    map_script: str,
    seed: int,
    max_turns: int,
    start_era: str,
    summary_path: str,
    events_path: str,
) -> List[str]:
    """Build exact canonical `civ5-headless` CLI invocation with `--handicap HANDICAP_PRINCE` and `--era`."""
    cmd = eg1.build_civ5_cmd(
        binary=binary,
        db_path=db_path,
        map_script=map_script,
        seed=seed,
        max_turns=max_turns,
        summary_path=summary_path,
        events_path=events_path,
    )
    era_val = str(start_era or "ERA_ANCIENT").strip()
    h_idx = cmd.index("--handicap")
    cmd[h_idx + 2 : h_idx + 2] = ["--era", era_val]
    return cmd


def build_threeway_jobs(
    *,
    blocks: Sequence[ThreeWayBlockSpec],
    arms: Mapping[str, ArmSpec],
    seed0: int = DEFAULT_SEED0,
) -> List[Dict[str, Any]]:
    """Expand the 3-arm matched matrix into one flat deterministic job list.

    All 3 arms (`M10`, `A`, `B`) receive the EXACT SAME
    `(block, start_era, max_turns, map_script, seed, seat_swap, nn_mask, opp_handicap)`
    so all 3 pairwise comparisons (`A-M10`, `B-M10`, `B-A`) are strictly paired.
    """
    for role in ARM_ROLES:
        if role not in arms:
            raise ValueError(f"Missing required arm role {role!r}; got {tuple(arms.keys())}")
    ordered_arms = [arms[r] for r in ARM_ROLES]

    base_seed = int(seed0)
    jobs: List[Dict[str, Any]] = []

    for bi, blk in enumerate(blocks):
        blk_seed_base = base_seed + bi * 1000
        norm_opp = eg1._normalize_handicap(blk.opp_handicap)
        for mi, (map_label, map_script) in enumerate(MAPS):
            for s_idx in range(blk.seeds_per_map):
                seed = blk_seed_base + mi * 100 + s_idx
                pair_key = f"s{seed}_{map_label.lower()}"
                # Rotate 1 NN seat 0..5 evenly across the 12 seeds per map (2x per seat per map)
                seat = s_idx % DEFAULT_PLAYERS
                seat_swap = f"seat{seat}"
                nn_mask = f"0x{1 << seat:02x}"

                for arm in ordered_arms:
                    # Enforce W11_ECON_FIXES=0, WAR_BRIBE=0, CITY_FOCUS=0 on all arms
                    env = build_clean_game_env(
                        arm=arm,
                        mask=nn_mask,
                        opp_handicap=blk.opp_handicap,
                        handicap_pct=blk.handicap_pct,
                    )
                    job_id = f"{SUITE_NAME}__{blk.name}__{pair_key}__{seat_swap}__{arm.role}_{arm.name}"
                    jobs.append(
                        {
                            "job_id": job_id,
                            "suite": SUITE_NAME,
                            "block": blk.name,
                            "tier": blk.tier,
                            "mode": blk.mode,
                            "start_era": blk.start_era,
                            "arm_role": arm.role,
                            "arm_name": arm.name,
                            "map_label": map_label,
                            "map_script": map_script,
                            "seed": int(seed),
                            "pair_key": pair_key,
                            "seat_swap": seat_swap,
                            "nn_mask": nn_mask,
                            "max_turns": int(blk.max_turns),
                            "opp_handicap": norm_opp or DEFAULT_HANDICAP,
                            "handicap_pct": int(blk.handicap_pct) if norm_opp else 0,
                            "est_cost": estimate_job_cost(
                                blk.max_turns, blk.opp_handicap, map_script, blk.mode
                            ),
                            "env": env,
                        }
                    )
    return jobs


# ---------------------------------------------------------------------------
# Strict Invariant Verification (Symmetry, Seed Disjointness, Env Hygiene)
# ---------------------------------------------------------------------------
def verify_jobs_invariants(
    jobs: Sequence[Dict[str, Any]],
    *,
    blocks: Sequence[ThreeWayBlockSpec],
    arms: Mapping[str, ArmSpec],
) -> None:
    """Assert all scientific, 3-way symmetry, era, handicap, and env invariants."""
    expected_total = sum(b.expected_total_games for b in blocks)
    assert len(jobs) == expected_total, f"Job count mismatch: {len(jobs)} != {expected_total}"

    seen_ids: set = set()
    by_block_arm: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    seeds_by_block: Dict[str, set] = {}
    blocks_by_name = {b.name: b for b in blocks}

    for j in jobs:
        jid = j["job_id"]
        assert jid not in seen_ids, f"Duplicate job_id: {jid}"
        seen_ids.add(jid)
        assert j["arm_role"] in ARM_ROLES, f"Unexpected arm_role: {j['arm_role']!r}"
        blk = blocks_by_name[j["block"]]
        assert j["start_era"] == blk.start_era
        assert int(j["max_turns"]) == int(blk.max_turns)

        by_block_arm.setdefault((j["block"], j["arm_role"]), []).append(j)
        seeds_by_block.setdefault(j["block"], set()).add((j["map_script"], int(j["seed"])))

        env = j["env"]
        assert env["CIV5_NN_MODE"] == "greedy"
        assert env["CIV5_NN_TEMP"] == "0.0"
        assert env["CIV5_NN_MASK"] == j["nn_mask"]
        assert env["CIV5_VARIANT_MASK"] == j["nn_mask"]
        assert env["CIV5_W11_ECON_FIXES"] == "0", f"CIV5_W11_ECON_FIXES must be 0 in {jid}"
        assert env["CIV5_WAR_BRIBE_NN_ENABLE"] == "0", f"CIV5_WAR_BRIBE_NN_ENABLE must be 0 in {jid}"
        assert env["CIV5_NN_CITY_FOCUS_ENABLE"] == "0", f"CIV5_NN_CITY_FOCUS_ENABLE must be 0 in {jid}"
        assert env["CIV5_NN_WEIGHTS"] == str(arms[j["arm_role"]].major)

        # Strict handicap hygiene: Fair MUST unset CIV5_NN_OPPONENT_HANDICAP
        if int(j["handicap_pct"]) > 0:
            assert env["CIV5_NN_OPPONENT_HANDICAP"] == j["opp_handicap"]
            assert env["CIV5_NN_OPPONENT_HANDICAP_PCT"] == "100"
        else:
            assert "CIV5_NN_OPPONENT_HANDICAP" not in env, f"Fair job must UNSET CIV5_NN_OPPONENT_HANDICAP: {jid}"
            assert "CIV5_NN_OPPONENT_HANDICAP_PCT" not in env, f"Fair job must UNSET CIV5_NN_OPPONENT_HANDICAP_PCT: {jid}"

        # Canonical CLI check: HANDICAP_PRINCE + explicit --era + --turns
        cmd = build_civ5_cmd(
            binary="civ5-headless",
            db_path=DEFAULT_DB,
            map_script=j["map_script"],
            seed=j["seed"],
            max_turns=j["max_turns"],
            start_era=j["start_era"],
            summary_path="summary.csv",
            events_path="events.csv",
        )
        assert cmd[cmd.index("--handicap") + 1] == "HANDICAP_PRINCE"
        assert cmd[cmd.index("--era") + 1] == blk.start_era
        assert cmd[cmd.index("--turns") + 1] == str(blk.max_turns)

    # Exact 3-way pairing in every block + balanced 6-seat rotation + disjoint cross-block seeds
    all_block_seeds: set = set()
    for blk in blocks:
        ref_keys: Optional[List[Tuple[str, int, str, str, str, int]]] = None
        for role in ARM_ROLES:
            j_arm = by_block_arm.get((blk.name, role), [])
            assert len(j_arm) == blk.games_per_arm, f"{blk.name} {role}: {len(j_arm)} != {blk.games_per_arm}"
            keys = [
                (j["map_script"], int(j["seed"]), j["seat_swap"], j["nn_mask"], j["start_era"], int(j["max_turns"]))
                for j in j_arm
            ]
            if ref_keys is None:
                ref_keys = keys
                # Verify all 6 solo seats appear equally often (6x each across 36 seeds)
                seat_counts: Dict[str, int] = {}
                for j in j_arm:
                    seat_counts[j["seat_swap"]] = seat_counts.get(j["seat_swap"], 0) + 1
                assert len(seat_counts) == DEFAULT_PLAYERS
                assert len(set(seat_counts.values())) == 1, f"Unbalanced solo seats in {blk.name}: {seat_counts}"
            else:
                assert keys == ref_keys, f"3-way seed/seat mismatch in {blk.name} for arm {role}"

        b_seeds = seeds_by_block[blk.name]
        assert len(b_seeds) == blk.clusters_per_arm, f"{blk.name}: expected {blk.clusters_per_arm} unique seeds"
        assert all_block_seeds.isdisjoint(b_seeds), f"Cross-block seed overlap in {blk.name}"
        all_block_seeds |= b_seeds


# ---------------------------------------------------------------------------
# Per-VM Shard Execution (Pure Stdlib, /dev/shm + libmimalloc.so.2)
# ---------------------------------------------------------------------------
def run_shard(
    *,
    all_jobs: Sequence[Dict[str, Any]],
    shard_idx: int,
    num_shards: int,
    blocks: Sequence[ThreeWayBlockSpec],
    arms: Mapping[str, ArmSpec],
    binary: str,
    db_path: str,
    workers: int,
    shm_root: Optional[Path],
    game_cwd: Optional[str],
    timeout: int,
    out_json: Path,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute LPT shard `shard_idx` of `num_shards` in parallel and emit 1 record per job."""
    if not (0 <= int(shard_idx) < int(num_shards)):
        raise ValueError(f"shard_idx={shard_idx} out of range for num_shards={num_shards}")

    shards = lpt_shard_jobs(all_jobs, num_shards)
    shard_jobs = shards[int(shard_idx)]

    auto_shm = False
    if shm_root is None:
        if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
            shm_root = Path(f"/dev/shm/exp1_3way_{os.getpid()}_s{shard_idx}")
        else:
            shm_root = Path(tempfile.mkdtemp(prefix=f"exp1_3way_s{shard_idx}_"))
        auto_shm = True
    shm_root.mkdir(parents=True, exist_ok=True)

    t_start = time.monotonic()
    resolved_bin = eg1._expand_path(binary)
    resolved_cwd = eg1._expand_path(game_cwd) if game_cwd else None
    mimalloc_path = DEFAULT_LINUX_MIMALLOC if os.path.exists(DEFAULT_LINUX_MIMALLOC) else None

    # Stage equal.db once into shm_root to eliminate N-way SQLite read contention
    staged_db = db_path
    try:
        src_db = Path(eg1._expand_path(db_path))
        if not src_db.is_absolute() and resolved_cwd:
            src_db = Path(resolved_cwd) / src_db
        if src_db.is_file() and not str(src_db).startswith("/dev/shm/"):
            dst_db = shm_root / src_db.name
            if not dst_db.exists() or dst_db.stat().st_size != src_db.stat().st_size:
                shutil.copy2(src_db, dst_db)
            staged_db = str(dst_db)
    except OSError:
        staged_db = db_path

    # Strip ALL inherited CIV5_* variables from parent shell for leak-free execution
    base_env = {k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}
    if mimalloc_path:
        prev_preload = base_env.get("LD_PRELOAD", "")
        base_env["LD_PRELOAD"] = f"{mimalloc_path}:{prev_preload}" if prev_preload else mimalloc_path
        base_env.setdefault("MIMALLOC_ALLOW_LARGE_OS_PAGES", "1")
        base_env.setdefault("MIMALLOC_PURGE_DELAY", "-1")

    def _run_one(job: Dict[str, Any]) -> Dict[str, Any]:
        safe_dir = re.sub(r"[^A-Za-z0-9._-]+", "_", str(job["job_id"]))
        gdir = shm_root / safe_dir
        gdir.mkdir(parents=True, exist_ok=True)
        summary_p = gdir / "summary.csv"
        events_p = gdir / "events.csv"
        stdout_p = gdir / "stdout.txt"
        stderr_p = gdir / "stderr.txt"

        env = eg1._prepare_subprocess_env(base_env, job.get("env") or {})
        cmd = build_civ5_cmd(
            binary=resolved_bin,
            db_path=staged_db,
            map_script=str(job["map_script"]),
            seed=int(job["seed"]),
            max_turns=int(job["max_turns"]),
            start_era=str(job["start_era"]),
            summary_path=str(summary_p),
            events_path=str(events_p),
        )
        job_timeout = max(1, int(timeout))
        t0 = time.monotonic()
        rc = -1
        err_tail = ""
        try:
            with open(stdout_p, "w", encoding="utf-8") as fout, open(
                stderr_p, "w", encoding="utf-8"
            ) as ferr:
                proc = subprocess.run(
                    cmd,
                    env=env,
                    cwd=resolved_cwd,
                    stdout=fout,
                    stderr=ferr,
                    timeout=job_timeout,
                    check=False,
                )
                rc = int(proc.returncode)
        except subprocess.TimeoutExpired:
            rc = 124
            err_tail = f"TIMEOUT after {job_timeout}s"
        except Exception as exc:
            rc = -2
            err_tail = str(exc)

        dt = time.monotonic() - t0
        if rc != 0 and not err_tail and stderr_p.is_file():
            try:
                err_tail = stderr_p.read_text(encoding="utf-8", errors="replace")[-300:].strip()
            except Exception:
                pass
        rec = parse_terminal_game_record(
            job=job,
            summary_path=summary_p,
            events_path=events_p,
            stdout_path=stdout_p,
            rc=rc,
            wall_sec=dt,
            error=err_tail,
        )
        rec["start_era"] = str(job["start_era"])
        rec["opp_handicap"] = str(job["opp_handicap"])
        rec["handicap_pct"] = int(job["handicap_pct"])
        shutil.rmtree(gdir, ignore_errors=True)
        return rec

    print(
        f"[eval_exp1_3way] shard {shard_idx}/{num_shards}: "
        f"running {len(shard_jobs)}/{len(all_jobs)} games (workers={workers}, timeout={timeout}s, "
        f"mimalloc={mimalloc_path or 'none'})...",
        flush=True,
    )
    records: List[Dict[str, Any]] = []
    status_counts = {s: 0 for s in OUTCOME_STATUSES}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = [ex.submit(_run_one, j) for j in shard_jobs]
        for done_i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rec = fut.result()
            records.append(rec)
            st = rec["outcome_status"]
            status_counts[st] = status_counts.get(st, 0) + 1
            if done_i % max(1, min(16, len(shard_jobs))) == 0 or done_i == len(shard_jobs):
                print(
                    f"[eval_exp1_3way] shard {shard_idx}: {done_i}/{len(shard_jobs)} "
                    f"(eng={status_counts['engine_victory']}, time={status_counts['time_victory']}, "
                    f"cut={status_counts['external_cutoff']}, miss={status_counts['missing']}, "
                    f"elapsed={time.monotonic() - t_start:.1f}s)",
                    flush=True,
                )

    if auto_shm:
        shutil.rmtree(shm_root, ignore_errors=True)

    records.sort(key=lambda r: str(r["job_id"]))
    wall_total = round(time.monotonic() - t_start, 3)

    arm_names = {r: arms[r].name for r in ARM_ROLES}
    payload: Dict[str, Any] = {
        "kind": SHARD_KIND,
        "schema_version": 1,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "suite": SUITE_NAME,
        "shard_idx": int(shard_idx),
        "num_shards": int(num_shards),
        "expected_total_jobs": len(all_jobs),
        "scheduled_shard_jobs": len(shard_jobs),
        "counted_shard_jobs": len(records),
        "scheduled_job_ids": [str(j["job_id"]) for j in shard_jobs],
        "arm_roles": list(ARM_ROLES),
        "arm_names": arm_names,
        "blocks": [b.to_dict() for b in blocks],
        "status_counts": status_counts,
        "wall_sec": wall_total,
        "meta": {
            "binary": binary,
            "db": db_path,
            "game_cwd": game_cwd,
            "workers": int(workers),
            "timeout": int(timeout),
            "mimalloc": mimalloc_path or "none",
            **(extra_meta or {}),
        },
        "records": records,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_json.with_suffix(out_json.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_json)
    print(
        f"[eval_exp1_3way] shard {shard_idx} wrote {out_json} ({len(records)} records in {wall_total:.1f}s)",
        flush=True,
    )
    return payload


# ---------------------------------------------------------------------------
# Merge + 100% Accounting + 3-Way Pairwise Clustered CIs (Strictly Per Block)
# ---------------------------------------------------------------------------
def _median_field(rows: Sequence[Mapping[str, Any]], key: str) -> Optional[float]:
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    if not vals:
        return None
    return round(float(statistics.median(vals)), 2)


def _mean_field(rows: Sequence[Mapping[str, Any]], key: str) -> Optional[float]:
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    if not vals:
        return None
    return round(sum(vals) / len(vals), 2)


def _tv_uncond(r: Mapping[str, Any]) -> Optional[float]:
    """Unconditional TrueVic%: NN engine victories divided by all valid starts."""
    if r.get("outcome_status") == "missing":
        return None
    return 1.0 if (r.get("outcome_status") == "engine_victory" and bool(r.get("nn_won_true_vic"))) else 0.0


def _tv_cond(r: Mapping[str, Any]) -> Optional[float]:
    """Conditional TrueVic%: NN engine victories divided by completed engine victories."""
    if r.get("outcome_status") != "engine_victory":
        return None
    return 1.0 if bool(r.get("nn_won_true_vic")) else 0.0


def _vts_val(r: Mapping[str, Any]) -> Optional[float]:
    if r.get("outcome_status") == "missing" or r.get("nn_won_vts") is None:
        return None
    return 1.0 if bool(r.get("nn_won_vts")) else 0.0


def _score_val(r: Mapping[str, Any]) -> Optional[float]:
    if r.get("outcome_status") == "missing" or r.get("nn_won_score") is None:
        return None
    return 1.0 if bool(r.get("nn_won_score")) else 0.0


METRIC_SPECS: Tuple[Tuple[str, str, Any], ...] = (
    ("true_victory", "TrueVic%", _tv_uncond),
    ("true_victory_conditional", "Cond TrueVic%", _tv_cond),
    ("vts", "VTS%", _vts_val),
    ("score", "Score%", _score_val),
)


def _arm_clustered_metric(
    *,
    stats_ci: Any,
    recs: Sequence[Mapping[str, Any]],
    metric_fn: Any,
    n_boot: int,
    alpha: float,
    rng_seed: int,
) -> Dict[str, Any]:
    by_seed: Dict[str, List[float]] = {}
    for r in sorted(recs, key=lambda x: (str(x["pair_key"]), str(x["seat_swap"]))):
        val = metric_fn(r)
        if val is not None:
            by_seed.setdefault(str(r["pair_key"]), []).append(float(val))
    mean, lo, hi, n_games, n_seeds = stats_ci.clustered_bootstrap_ci(
        by_seed, n_boot=n_boot, alpha=alpha, rng_seed=rng_seed
    )
    wins = int(round(sum(sum(vs) for vs in by_seed.values()))) if n_games > 0 else 0
    return {
        "mean": mean,
        "ci_lo": lo,
        "ci_hi": hi,
        "wins": wins,
        "n_games": n_games,
        "n_seeds": n_seeds,
        "formatted": stats_ci.format_metric_ci(mean, lo, hi, as_pct=True),
    }


def _summarize_threeway_block(
    *,
    stats_ci: Any,
    recs_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    arm_names: Mapping[str, str],
    expected_per_arm: int,
    n_boot: int,
    alpha: float,
    rng_seed: int,
) -> Dict[str, Any]:
    """Summarize 100% accounting, per-arm clustered CIs, and all 3 pairwise comparisons for ONE block."""
    by_arm_acc: Dict[str, Any] = {}
    by_arm_metrics: Dict[str, Dict[str, Any]] = {}
    by_arm_victories: Dict[str, Dict[str, int]] = {}
    by_arm_diag: Dict[str, Dict[str, Any]] = {}
    status_total = {s: 0 for s in OUTCOME_STATUSES}
    valid_seed_sets: List[set] = []

    for role in ARM_ROLES:
        recs = list(recs_by_arm.get(role, ()))
        st = eg1._count_statuses(recs)
        for k in OUTCOME_STATUSES:
            status_total[k] += st[k]
        valid = [r for r in recs if r.get("outcome_status") != "missing"]
        eng_recs = [r for r in recs if r.get("outcome_status") == "engine_victory"]
        valid_seeds = {str(r["pair_key"]) for r in valid}
        valid_seed_sets.append(valid_seeds)

        by_arm_acc[role] = {
            "arm_name": arm_names[role],
            "scheduled": int(expected_per_arm),
            "counted": len(recs),
            "exact_match": len(recs) == int(expected_per_arm),
            "valid_starts": len(valid),
            "n_seeds_valid": len(valid_seeds),
            "status_counts": st,
            "median_end_turn": _median_field(valid, "end_turn"),
            "mean_end_turn": _mean_field(valid, "end_turn"),
            "median_end_turn_engine_vic": _median_field(eng_recs, "end_turn"),
            "mean_wall_sec": _mean_field(valid, "wall_sec"),
        }
        by_arm_victories[role] = eg1._count_victories(recs)
        by_arm_diag[role] = {
            "c100_nn": _mean_field(valid, "c100_nn"),
            "w100_nn": _mean_field(valid, "w100_nn"),
            "p100_nn": _mean_field(valid, "p100_nn"),
            "won_nn": _mean_field(valid, "won_nn"),
            "nn_caps": _mean_field(valid, "nn_caps"),
            "nn_lost": _mean_field(valid, "nn_lost"),
        }
        by_arm_metrics[role] = {
            m_key: _arm_clustered_metric(
                stats_ci=stats_ci,
                recs=recs,
                metric_fn=m_fn,
                n_boot=n_boot,
                alpha=alpha,
                rng_seed=rng_seed,
            )
            for m_key, _m_lbl, m_fn in METRIC_SPECS
        }

    # All 3 pairwise comparisons: Arm A - M10, Arm B - M10, Arm B - Arm A
    pairwise_out: Dict[str, Any] = {}
    for cmp_key, base_role, cand_role in PAIRWISE_COMPARISONS:
        base_recs = recs_by_arm.get(base_role, ())
        cand_recs = recs_by_arm.get(cand_role, ())
        cmp_metrics: Dict[str, Any] = {}
        for m_key, _m_lbl, m_fn in METRIC_SPECS:
            cmp_res = eg1._compare_paired_metric(
                stats_ci=stats_ci,
                recs_a=base_recs,
                recs_b=cand_recs,
                metric_fn=m_fn,
                cluster_fn=lambda r: str(r["pair_key"]),
                n_boot=n_boot,
                alpha=alpha,
                rng_seed=rng_seed,
            )
            cmp_metrics[m_key] = {
                "baseline": cmp_res["arm_a"],
                "candidate": cmp_res["arm_b"],
                "delta": cmp_res["delta_b_minus_a"],
            }
        pairwise_out[cmp_key] = {
            "label": f"{arm_names[cand_role]} - {arm_names[base_role]}",
            "baseline_role": base_role,
            "baseline_name": arm_names[base_role],
            "candidate_role": cand_role,
            "candidate_name": arm_names[cand_role],
            "metrics": cmp_metrics,
        }

    matched_all3 = set.intersection(*valid_seed_sets) if valid_seed_sets else set()
    counted_total = sum(by_arm_acc[r]["counted"] for r in ARM_ROLES)
    scheduled_total = len(ARM_ROLES) * int(expected_per_arm)
    all_arms_match = all(by_arm_acc[r]["exact_match"] for r in ARM_ROLES)

    return {
        "accounting": {
            "scheduled_per_arm": int(expected_per_arm),
            "scheduled_total": int(scheduled_total),
            "counted_total": int(counted_total),
            "exact_match": bool(all_arms_match and counted_total == scheduled_total),
            "n_seeds_expected": int(expected_per_arm),
            "n_seeds_matched_all3": len(matched_all3),
            "status_total": status_total,
            "by_arm": by_arm_acc,
        },
        "arms": by_arm_metrics,
        "pairwise": pairwise_out,
        "victory_breakdown": by_arm_victories,
        "diagnostics": by_arm_diag,
    }


def merge_shard_payloads(
    payloads: Sequence[Mapping[str, Any]],
    *,
    n_boot: int = 5000,
    alpha: float = 0.05,
    rng_seed: int = 42,
) -> Dict[str, Any]:
    """Merge 3-way shard JSONs, enforce 100% accounting, and compute strictly separated per-block stats."""
    if not payloads:
        raise ValueError("No shard payloads provided to merge")
    stats_ci = eg1._import_stats_ci()

    first = payloads[0]
    suite = str(first.get("suite", SUITE_NAME))
    num_shards = int(first.get("num_shards", len(payloads)))
    expected_total_jobs = int(first.get("expected_total_jobs", 0))
    raw_arm_names = dict(first.get("arm_names") or {})
    arm_names = {
        "M10": str(raw_arm_names.get("M10", "M10")),
        "A": str(raw_arm_names.get("A", "ArmA")),
        "B": str(raw_arm_names.get("B", "ArmB")),
    }
    raw_blocks = list(first.get("blocks") or [])

    seen_shards: set = set()
    scheduled_ids: set = set()
    records_by_id: Dict[str, Dict[str, Any]] = {}
    duplicate_job_ids: List[str] = []

    for p in payloads:
        if str(p.get("suite", suite)) != suite:
            raise ValueError(f"Mixed suites in merge dir: {suite!r} vs {p.get('suite')!r}")
        if int(p.get("num_shards", num_shards)) != num_shards:
            raise ValueError(
                f"Mismatched num_shards in merge dir: {num_shards} vs {p.get('num_shards')}"
            )
        p_names = p.get("arm_names")
        if isinstance(p_names, Mapping):
            for role in ARM_ROLES:
                if role in p_names and str(p_names[role]) != arm_names[role]:
                    raise ValueError(
                        f"Mismatched arm name for {role}: {arm_names[role]!r} vs {p_names[role]!r}"
                    )
        seen_shards.add(int(p.get("shard_idx", -1)))
        for jid in p.get("scheduled_job_ids") or []:
            scheduled_ids.add(str(jid))
        for rec in p.get("records") or []:
            jid = str(rec["job_id"])
            if jid in records_by_id:
                duplicate_job_ids.append(jid)
                if (
                    records_by_id[jid].get("outcome_status") == "missing"
                    and rec.get("outcome_status") != "missing"
                ):
                    records_by_id[jid] = dict(rec)
            else:
                records_by_id[jid] = dict(rec)

    missing_shards = sorted(set(range(num_shards)) - seen_shards)
    all_records = [records_by_id[k] for k in sorted(records_by_id.keys())]
    unaccounted_scheduled_ids = sorted(scheduled_ids - set(records_by_id.keys()))

    block_order: List[Dict[str, Any]] = []
    if raw_blocks:
        block_order = raw_blocks
    else:
        seen_b: Dict[str, Dict[str, Any]] = {}
        for r in all_records:
            bn = str(r["block"])
            if bn not in seen_b:
                seen_b[bn] = {
                    "name": bn,
                    "tier": str(r.get("tier", "primary")),
                    "mode": str(r.get("mode", "solo1v5")),
                    "start_era": str(r.get("start_era", "ERA_ANCIENT")),
                    "max_turns": int(r.get("max_turns", 0)),
                    "games_per_arm": 0,
                }
        for bn, meta_b in seen_b.items():
            cnts = [sum(1 for r in all_records if r["block"] == bn and r["arm_role"] == role) for role in ARM_ROLES]
            meta_b["games_per_arm"] = max(cnts) if cnts else 0
        block_order = list(seen_b.values())

    if expected_total_jobs <= 0:
        expected_total_jobs = sum(int(b.get("games_per_arm", 0)) * len(ARM_ROLES) for b in block_order)

    # Strictly separate per-block summaries (NEVER pool Ancient with Later-Era!)
    blocks_out: Dict[str, Any] = {}
    for bmeta in block_order:
        bname = str(bmeta["name"])
        g_per_arm = int(bmeta.get("games_per_arm", 0))
        recs_by_arm = {
            role: [r for r in all_records if r["block"] == bname and r["arm_role"] == role]
            for role in ARM_ROLES
        }
        blk_summary = _summarize_threeway_block(
            stats_ci=stats_ci,
            recs_by_arm=recs_by_arm,
            arm_names=arm_names,
            expected_per_arm=g_per_arm,
            n_boot=n_boot,
            alpha=alpha,
            rng_seed=rng_seed,
        )
        blk_summary["meta"] = dict(bmeta)
        blocks_out[bname] = blk_summary

    grand_status = eg1._count_statuses(all_records)
    grand_by_arm: Dict[str, Dict[str, int]] = {}
    for role in ARM_ROLES:
        role_recs = [r for r in all_records if r["arm_role"] == role]
        grand_by_arm[role] = {
            "scheduled": sum(int(b.get("games_per_arm", 0)) for b in block_order),
            "counted": len(role_recs),
            **eg1._count_statuses(role_recs),
        }

    all_blocks_match = all(b["accounting"]["exact_match"] for b in blocks_out.values())
    accounting_100pct = (
        len(missing_shards) == 0
        and len(unaccounted_scheduled_ids) == 0
        and len(all_records) == expected_total_jobs
        and sum(grand_status.values()) == expected_total_jobs
        and all_blocks_match
    )

    report: Dict[str, Any] = {
        "kind": MERGED_KIND,
        "schema_version": 1,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "suite": suite,
        "arm_roles": list(ARM_ROLES),
        "arm_names": arm_names,
        "cross_era_pooling": False,
        "n_boot": int(n_boot),
        "alpha": float(alpha),
        "rng_seed": int(rng_seed),
        "accounting": {
            "num_shards_expected": num_shards,
            "num_shards_loaded": len(seen_shards),
            "missing_shards": missing_shards,
            "scheduled_total": expected_total_jobs,
            "counted_total": len(all_records),
            "duplicate_job_ids": sorted(set(duplicate_job_ids)),
            "unaccounted_job_ids": unaccounted_scheduled_ids,
            "status_counts": grand_status,
            "by_arm": grand_by_arm,
            "accounting_100pct": bool(accounting_100pct),
            "zero_missing": bool(grand_status["missing"] == 0),
        },
        "blocks": blocks_out,
    }
    return eg1._sanitize_json(report)


def load_and_merge_dir(
    merge_dir: Path,
    *,
    n_boot: int = 5000,
    alpha: float = 0.05,
    rng_seed: int = 42,
) -> Dict[str, Any]:
    """Load all 3-way shard JSON files from `merge_dir` and produce the certified report."""
    if not merge_dir.is_dir():
        raise FileNotFoundError(f"--merge-dir does not exist: {merge_dir}")
    payloads: List[Dict[str, Any]] = []
    for jf in sorted(merge_dir.glob("*.json")):
        data = json.loads(jf.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("kind") == SHARD_KIND:
            payloads.append(data)
    if not payloads:
        raise ValueError(f"No shard JSON files (kind=={SHARD_KIND!r}) found in {merge_dir}")
    return merge_shard_payloads(payloads, n_boot=n_boot, alpha=alpha, rng_seed=rng_seed)


def _fmt_turn(val: Optional[float]) -> str:
    if val is None or not math.isfinite(float(val)):
        return "n/a"
    return f"{float(val):.1f}"


def render_merge_report(report: Mapping[str, Any]) -> str:
    """Render concise Markdown report: 100% Accounting + Per-Block 3-Way Clustered CIs."""
    acc = report["accounting"]
    sc = acc["status_counts"]
    arm_names = report["arm_names"]
    m10_lbl = arm_names["M10"]
    a_lbl = arm_names["A"]
    b_lbl = arm_names["B"]

    status_badge = "PASS (100% scheduled == counted)" if acc["accounting_100pct"] else "FAIL (ACCOUNTING MISMATCH)"
    miss_note = "0 missing" if acc["zero_missing"] else f"WARNING: {sc['missing']} missing/crashed games"

    lines: List[str] = [
        "# Exp1 3-Way Matched Post-Pilot Certified Evaluation Report",
        "",
        f"- **Arms:** `{m10_lbl}` (M10 baseline) vs `{a_lbl}` (Arm A) vs `{b_lbl}` (Arm B)",
        f"- **Generated:** {report.get('timestamp', '')}",
        f"- **Accounting:** **{status_badge}** — `{acc['counted_total']}/{acc['scheduled_total']}` games "
        f"across `{acc['num_shards_loaded']}/{acc['num_shards_expected']}` shards ({miss_note})",
        f"- **Terminal Breakdown:** `engine_victory={sc['engine_victory']}` | "
        f"`time_victory={sc['time_victory']}` | `external_cutoff={sc['external_cutoff']}` | `missing={sc['missing']}`",
        f"- **Stats:** {report.get('n_boot', 5000)} map-seed clustered bootstrap reps "
        f"(alpha={report.get('alpha', 0.05)}), exact two-sided McNemar test on matched `(map, seed, seat)` pairs. "
        "**Strictly separated blocks — Ancient and Later-Era are NEVER pooled.**",
        "",
        "## 1. 100% Accounting, Median End Turn & Victory Breakdown (Per Block x Arm)",
        "",
        "| Block | Era | Turns | Arm | Sched | Counted | EngVic | TimeVic | ExtCut | Missing | Med EndTurn | Victory Breakdown | Check |",
        "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :---: |",
    ]

    for bname, bdata in report.get("blocks", {}).items():
        bmeta = bdata.get("meta") or {}
        era = str(bmeta.get("start_era", ""))
        turns = int(bmeta.get("max_turns", 0))
        ba = bdata["accounting"]
        for role in ARM_ROLES:
            aa = ba["by_arm"][role]
            ast = aa["status_counts"]
            vb = ", ".join(
                f"{k}:{v}" for k, v in sorted((bdata["victory_breakdown"].get(role) or {}).items())
            ) or "-"
            chk = "OK" if aa["exact_match"] else "MISMATCH"
            lines.append(
                f"| `{bname}` | `{era}` | {turns} | `{aa['arm_name']}` | "
                f"{aa['scheduled']} | {aa['counted']} | {ast['engine_victory']} | "
                f"{ast['time_victory']} | {ast['external_cutoff']} | {ast['missing']} | "
                f"{_fmt_turn(aa['median_end_turn'])} | {vb} | {chk} |"
            )

    lines.append(
        f"| **TOTAL** | ALL (unpooled) | - | ALL 3 ARMS | **{acc['scheduled_total']}** | "
        f"**{acc['counted_total']}** | **{sc['engine_victory']}** | **{sc['time_victory']}** | "
        f"**{sc['external_cutoff']}** | **{sc['missing']}** | - | - | "
        f"**{'OK' if acc['accounting_100pct'] else 'FAIL'}** |"
    )

    lines += [
        "",
        "## 2. Per-Arm Win Rates (Map-Seed Clustered 95% CIs, Strictly Per Named Block)",
        "",
        f"| Block | Tier | Metric | n_seeds | {m10_lbl} [95% CI] | {a_lbl} [95% CI] | {b_lbl} [95% CI] |",
        "| :--- | :--- | :--- | ---: | :---: | :---: | :---: |",
    ]
    for bname, bdata in report.get("blocks", {}).items():
        tier = str((bdata.get("meta") or {}).get("tier", "")).upper()
        n_seeds_matched = bdata["accounting"]["n_seeds_matched_all3"]
        for m_key, m_lbl, _m_fn in METRIC_SPECS:
            m_m10 = bdata["arms"]["M10"][m_key]
            m_a = bdata["arms"]["A"][m_key]
            m_b = bdata["arms"]["B"][m_key]
            if m_key == "true_victory_conditional":
                s_col = f"{m_m10['n_seeds']}/{m_a['n_seeds']}/{m_b['n_seeds']}"
                f_m10 = f"{m_m10['formatted']} ({m_m10['wins']}/{m_m10['n_games']})"
                f_a = f"{m_a['formatted']} ({m_a['wins']}/{m_a['n_games']})"
                f_b = f"{m_b['formatted']} ({m_b['wins']}/{m_b['n_games']})"
            else:
                s_col = str(n_seeds_matched)
                f_m10 = m_m10["formatted"]
                f_a = m_a["formatted"]
                f_b = m_b["formatted"]
            lines.append(
                f"| `{bname}` | {tier} | {m_lbl} | {s_col} | {f_m10} | {f_a} | {f_b} |"
            )

    lines += [
        "",
        "## 3. Pairwise Comparisons (Map-Seed Clustered 95% CIs & Exact McNemar — Every Named Block Separately)",
        "",
        "| Block | Comparison | Metric | n_seeds | Baseline [95% CI] | Candidate [95% CI] | Delta [95% CI] | Pairs (n01/n10) | McNemar p | Sig |",
        "| :--- | :--- | :--- | ---: | :---: | :---: | :---: | :---: | ---: | :---: |",
    ]
    for bname, bdata in report.get("blocks", {}).items():
        for cmp_key, _base_r, _cand_r in PAIRWISE_COMPARISONS:
            cdata = bdata["pairwise"][cmp_key]
            cmp_lbl = cdata["label"]
            for m_key, m_lbl, _m_fn in METRIC_SPECS:
                mblk = cdata["metrics"][m_key]
                d = mblk["delta"]
                sig_flags: List[str] = []
                if d.get("significant_ci"):
                    sig_flags.append("CI*")
                if d.get("significant_mcnemar"):
                    sig_flags.append("p*")
                sig_s = "+".join(sig_flags) if sig_flags else "-"
                lines.append(
                    f"| `{bname}` | `{cmp_lbl}` | {m_lbl} | {d['n_seeds']} | "
                    f"{mblk['baseline']['formatted']} | {mblk['candidate']['formatted']} | "
                    f"{d['formatted']} | {d['n_pairs']} ({d['n01']}/{d['n10']}) | "
                    f"{eg1._fmt_p(d['mcnemar_p'])} | {sig_s} |"
                )

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Dry-Run Self-Verification (Zero Binary Execution, Full 540-Game Smoke Check)
# ---------------------------------------------------------------------------
def run_dry_run(
    *,
    blocks: Sequence[ThreeWayBlockSpec],
    arms: Mapping[str, ArmSpec],
    binary: str,
    db_path: str,
    seed0: int,
    timeout: int,
    num_shards: int,
) -> int:
    jobs = build_threeway_jobs(blocks=blocks, arms=arms, seed0=seed0)
    verify_jobs_invariants(jobs, blocks=blocks, arms=arms)

    n_shards = max(1, int(num_shards))
    shards = lpt_shard_jobs(jobs, n_shards)
    assert sum(len(s) for s in shards) == len(jobs)

    # Verify T600 strictly scheduled before T300 inside every shard
    for si, sj in enumerate(shards):
        seen_t300 = False
        for j in sj:
            if int(j["max_turns"]) <= 300:
                seen_t300 = True
            elif seen_t300 and int(j["max_turns"]) >= 600:
                raise AssertionError(f"Shard {si} scheduled T600 after T300!")

    print("=" * 92)
    print("EXP1 3-WAY MATCHED EVALUATOR — DRY-RUN VERIFICATION")
    print("=" * 92)
    print(f"Binary       : {binary}")
    print(f"DB           : {db_path}")
    print(f"Base Seed    : {seed0}")
    print(f"Timeout      : {timeout}s")
    for role in ARM_ROLES:
        a = arms[role]
        print(f"Arm {role:<3}      : {a.name} | major={a.major} | spec_dir={a.spec_dir or 'none'} | econ_fixes={a.w11_econ_fixes}")
    print(f"Blocks       : {len(blocks)} | Total Scheduled Games: {len(jobs)} ({len(jobs) // len(ARM_ROLES)}/arm)")
    print()
    print("| Block | Tier | Era | Turns | Seeds/Arm | Total (3 Arms) | Opponent | Masks |")
    print("| :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |")
    for blk in blocks:
        opp = f"{blk.opp_handicap}:{blk.handicap_pct}%" if blk.opp_handicap else "Fair (UNSET opp handicap)"
        print(
            f"| `{blk.name}` | {blk.tier.upper()} | `{blk.start_era}` | {blk.max_turns} | "
            f"{blk.games_per_arm} | {blk.expected_total_games} | {opp} | 0x01..0x20 (rotating) |"
        )
    print()
    print(f"LPT Shard Balance ({n_shards} shards, T600 strictly before T300):")
    for si, sj in enumerate(shards):
        t600 = sum(1 for j in sj if int(j["max_turns"]) == 600)
        t300 = sum(1 for j in sj if int(j["max_turns"]) == 300)
        cost = sum(float(j["est_cost"]) for j in sj)
        print(f"  - shard {si}: {len(sj)} games (T600={t600}, T300={t300}), est_cost={cost:.0f}")
    print()

    # Sample canonical CLI & env vars (Ancient Fair, Ancient Handicap, Ren Fair, Ren Handicap)
    print("Sample Canonical CLI & CIV5_* Env Vars:")
    shown: set = set()
    for j in jobs:
        tag = (j["start_era"], "handicap" if j["handicap_pct"] > 0 else "fair", j["arm_role"])
        if tag in shown or j["arm_role"] != "M10":
            continue
        shown.add(tag)
        cmd = build_civ5_cmd(
            binary=binary,
            db_path=db_path,
            map_script=j["map_script"],
            seed=j["seed"],
            max_turns=j["max_turns"],
            start_era=j["start_era"],
            summary_path=f"/dev/shm/exp1_3way/{j['job_id']}/summary.csv",
            events_path=f"/dev/shm/exp1_3way/{j['job_id']}/events.csv",
        )
        print(f"\n  [{j['block']} | {j['start_era']} | {tag[1]} | Arm {j['arm_role']}={j['arm_name']}]")
        print(f"    CMD: {' '.join(shlex.quote(c) for c in cmd)}")
        for k in sorted(j["env"].keys()):
            print(f"    ENV: {k}={j['env'][k]}")

    # In-memory synthetic 3-arm multi-shard merge + stats_ci smoke check
    arm_names = {r: arms[r].name for r in ARM_ROLES}
    synth_payloads: List[Dict[str, Any]] = []
    for si, sj in enumerate(shards):
        recs: List[Dict[str, Any]] = []
        for idx, j in enumerate(sj):
            mask_int = int(j["nn_mask"], 0)
            nn_pid = [p for p in range(DEFAULT_PLAYERS) if (mask_int >> p) & 1][0]
            opp_pid = [p for p in range(DEFAULT_PLAYERS) if not ((mask_int >> p) & 1)][0]
            role = j["arm_role"]
            h_val = (int(j["seed"]) + idx) % 10
            if h_val < 7:
                status = "engine_victory"
                win_thresh = {"M10": 3, "A": 5, "B": 6}[role]
                nn_win = h_val < win_thresh
                wp = nn_pid if nn_win else opp_pid
                vid = 1 if (h_val % 2 == 0) else 2
                vtype = VICTORY_ID_MAP[vid]
                tv_w = nn_win
                vts_w = nn_win
                sc_w = nn_win
                et = int(j["max_turns"]) - (80 if int(j["max_turns"]) == 600 else 45) + (h_val * 5)
            elif h_val == 7:
                status = "time_victory"
                wp = nn_pid if role != "M10" else opp_pid
                vid = 0
                vtype = "Time"
                tv_w = False
                vts_w = role != "M10"
                sc_w = role != "M10"
                et = int(j["max_turns"])
            else:
                status = "external_cutoff"
                wp = -1
                vid = -1
                vtype = "ExternalCutoff"
                tv_w = False
                vts_w = (role == "B") or (role == "A" and h_val == 8)
                sc_w = vts_w
                et = int(j["max_turns"])

            recs.append(
                {
                    "job_id": j["job_id"],
                    "suite": j["suite"],
                    "block": j["block"],
                    "tier": j["tier"],
                    "mode": j["mode"],
                    "start_era": j["start_era"],
                    "arm_role": role,
                    "arm_name": j["arm_name"],
                    "map_label": j["map_label"],
                    "map_script": j["map_script"],
                    "seed": j["seed"],
                    "pair_key": j["pair_key"],
                    "seat_swap": j["seat_swap"],
                    "nn_mask": j["nn_mask"],
                    "mask": j["nn_mask"],
                    "max_turns": j["max_turns"],
                    "outcome_status": status,
                    "winner_team": wp,
                    "winner_player": wp,
                    "victory_id": vid,
                    "victory_type": vtype,
                    "victory_source": "events.csv" if status != "external_cutoff" else "none",
                    "nn_won_true_vic": tv_w,
                    "nn_won_vts": vts_w,
                    "nn_won_score": sc_w,
                    "vts_valid": True,
                    "vts_winner_pid": nn_pid if vts_w else opp_pid,
                    "score_winner_pid": nn_pid if sc_w else opp_pid,
                    "true_victory_winner_pid": wp if status == "engine_victory" else -1,
                    "end_turn": et,
                    "wall_sec": 2.0,
                    "rc": 0,
                    "error": "",
                    "c100_nn": 4.0,
                    "c100_opp": 3.5,
                    "w100_nn": 2.5,
                    "w100_opp": 2.2,
                    "p100_nn": 35.0,
                    "p100_opp": 31.0,
                    "won_nn": 1.5,
                    "won_opp": 1.2,
                    "nn_caps": 1,
                    "nn_lost": 0,
                }
            )
        synth_payloads.append(
            {
                "kind": SHARD_KIND,
                "suite": SUITE_NAME,
                "shard_idx": si,
                "num_shards": n_shards,
                "expected_total_jobs": len(jobs),
                "scheduled_shard_jobs": len(sj),
                "counted_shard_jobs": len(recs),
                "scheduled_job_ids": [j["job_id"] for j in sj],
                "arm_roles": list(ARM_ROLES),
                "arm_names": arm_names,
                "blocks": [b.to_dict() for b in blocks],
                "records": recs,
            }
        )

    merged = merge_shard_payloads(synth_payloads, n_boot=300, alpha=0.05, rng_seed=42)
    assert merged["accounting"]["accounting_100pct"] is True
    assert merged["accounting"]["counted_total"] == len(jobs)
    assert merged["cross_era_pooling"] is False
    for blk in blocks:
        b_rep = merged["blocks"][blk.name]
        assert b_rep["accounting"]["n_seeds_matched_all3"] == blk.clusters_per_arm
        assert set(b_rep["pairwise"].keys()) == {"arma_minus_m10", "armb_minus_m10", "armb_minus_arma"}
    assert json.dumps(merged, allow_nan=False)
    md = render_merge_report(merged)
    print("\n" + "-" * 92)
    print("Synthetic 3-Arm Multi-Shard Merge + stats_ci Clustered CI / McNemar Smoke Check: PASS")
    print("-" * 92)
    print(md)
    print("[dry-run] ALL CHECKS PASSED (0 games executed).")
    return 0


# ---------------------------------------------------------------------------
# CLI Argument Parsing
# ---------------------------------------------------------------------------
def _select_blocks(blocks_arg: str) -> List[ThreeWayBlockSpec]:
    if not blocks_arg.strip():
        return list(THREEWAY_BLOCKS)
    wanted = [s.strip() for s in blocks_arg.split(",") if s.strip()]
    by_name = {b.name: b for b in THREEWAY_BLOCKS}
    unknown = [s for s in wanted if s not in by_name]
    if unknown:
        raise SystemExit(
            f"ERROR: unknown block(s) {unknown}; valid: {', '.join(by_name.keys())}"
        )
    return [by_name[s] for s in wanted]


def _build_arms_from_args(args: argparse.Namespace) -> Dict[str, ArmSpec]:
    m10_spec = args.m10_spec_dir if args.m10_spec_dir is not None else "~/civ5-work/eval_exp1_3way/m10/spec"
    arma_spec = args.arma_spec_dir if args.arma_spec_dir is not None else "~/civ5-work/eval_exp1_3way/arma/spec"
    armb_spec = args.armb_spec_dir if args.armb_spec_dir is not None else "~/civ5-work/eval_exp1_3way/armb/spec"

    return {
        "M10": ArmSpec(
            role="M10",
            name=args.m10_name or "M10",
            major=args.m10_major or "~/civ5-work/eval_exp1_3way/m10/policy_major_ema.cvnn",
            spec_dir=m10_spec,
            w11_econ_fixes=0,
        ),
        "A": ArmSpec(
            role="A",
            name=args.arma_name or "ArmA",
            major=args.arma_major or "~/civ5-work/eval_exp1_3way/arma/policy_major_ema.cvnn",
            spec_dir=arma_spec,
            w11_econ_fixes=0,
        ),
        "B": ArmSpec(
            role="B",
            name=args.armb_name or "ArmB",
            major=args.armb_major or "~/civ5-work/eval_exp1_3way/armb/policy_major_ema.cvnn",
            spec_dir=armb_spec,
            w11_econ_fixes=0,
        ),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="eval_exp1_threeway.py",
        description="Exp1 3-Way Matched Multi-VM Post-Pilot Evaluator (M10 vs Arm A vs Arm B, 540 games).",
    )
    ap.add_argument(
        "--blocks",
        type=str,
        default="",
        help="Optional comma-separated subset of block names to run.",
    )
    ap.add_argument(
        "--binary",
        type=str,
        default=DEFAULT_BIN_CLEAN,
        help=f"Path to civ5-headless binary (default: {DEFAULT_BIN_CLEAN}).",
    )
    ap.add_argument("--db", type=str, default=DEFAULT_DB, help=f"Path to equal.db (default: {DEFAULT_DB}).")
    ap.add_argument("--game-cwd", type=str, default=DEFAULT_GAME_CWD, help=f"Working dir for civ5-headless (default: {DEFAULT_GAME_CWD}).")
    ap.add_argument("--seed0", type=int, default=DEFAULT_SEED0, help=f"Base seed (default: {DEFAULT_SEED0}).")

    # Exact 3-arm weights & specialist dirs
    ap.add_argument("--m10-name", type=str, default="M10", help="Display label for M10 baseline arm.")
    ap.add_argument("--m10-major", type=str, default=None, help="Path to M10 Major .cvnn.")
    ap.add_argument("--m10-spec-dir", type=str, default=None, help="Path to M10 specialist directory ('' to disable).")

    ap.add_argument("--arma-name", type=str, default="ArmA", help="Display label for Arm A.")
    ap.add_argument("--arma-major", type=str, default=None, help="Path to Arm A Major .cvnn.")
    ap.add_argument("--arma-spec-dir", type=str, default=None, help="Path to Arm A specialist directory ('' to disable).")

    ap.add_argument("--armb-name", type=str, default="ArmB", help="Display label for Arm B.")
    ap.add_argument("--armb-major", type=str, default=None, help="Path to Arm B Major .cvnn.")
    ap.add_argument("--armb-spec-dir", type=str, default=None, help="Path to Arm B specialist directory ('' to disable).")

    # Multi-VM LPT Sharding & Execution
    ap.add_argument("--shard-idx", type=int, default=0, help="0-based shard index for this VM (default: 0).")
    ap.add_argument("--num-shards", type=int, default=1, help="Total number of LPT shards (default: 1).")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8, help="Parallel civ5-headless workers per VM.")
    ap.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_SEC,
        help=f"Per-game timeout in seconds (default: {DEFAULT_TIMEOUT_SEC}s for T600 games).",
    )
    ap.add_argument("--shm-root", type=str, default=None, help="Optional temp/shm root for per-game files.")
    ap.add_argument("--out-json", type=str, default=None, help="Output JSON path (shard JSON or merged report JSON).")
    ap.add_argument("--out-md", type=str, default=None, help="Optional output Markdown report path in --merge-dir mode.")

    # Merge & Dry-Run Modes
    ap.add_argument("--merge-dir", type=str, default=None, help="Directory of shard JSONs to merge and analyze.")
    ap.add_argument("--n-boot", type=int, default=5000, help="Map-seed clustered bootstrap replicates (default: 5000).")
    ap.add_argument("--alpha", type=float, default=0.05, help="Two-sided CI alpha (default: 0.05 -> 95%% CI).")
    ap.add_argument("--rng-seed", type=int, default=42, help="Bootstrap RNG seed (default: 42).")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify exact 540-game counts, env vars, --era flags, LPT sharding, and synthetic stats_ci merge without running civ5-headless.",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    # 1. Merge & Statistical Report Mode
    if args.merge_dir:
        report = load_and_merge_dir(
            Path(args.merge_dir),
            n_boot=args.n_boot,
            alpha=args.alpha,
            rng_seed=args.rng_seed,
        )
        md = render_merge_report(report)
        print(md)
        if args.out_json:
            out_p = Path(args.out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(f"[eval_exp1_3way] Wrote merged JSON -> {out_p}")
        if args.out_md:
            md_p = Path(args.out_md)
            md_p.parent.mkdir(parents=True, exist_ok=True)
            md_p.write_text(md, encoding="utf-8")
            print(f"[eval_exp1_3way] Wrote merged Markdown -> {md_p}")
        return 0 if report["accounting"]["accounting_100pct"] else 2

    blocks = _select_blocks(args.blocks)
    arms = _build_arms_from_args(args)

    # 2. Dry-Run Verification Mode
    if args.dry_run:
        return run_dry_run(
            blocks=blocks,
            arms=arms,
            binary=args.binary,
            db_path=args.db,
            seed0=args.seed0,
            timeout=args.timeout,
            num_shards=args.num_shards if args.num_shards > 1 else 9,
        )

    # 3. Multi-VM Shard Execution Mode
    if not args.out_json:
        ap.error("--out-json is required when executing a shard (or pass --dry-run / --merge-dir)")
    all_jobs = build_threeway_jobs(blocks=blocks, arms=arms, seed0=args.seed0)
    verify_jobs_invariants(all_jobs, blocks=blocks, arms=arms)
    shm_root = Path(args.shm_root) if args.shm_root else None
    run_shard(
        all_jobs=all_jobs,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
        blocks=blocks,
        arms=arms,
        binary=args.binary,
        db_path=args.db,
        workers=args.workers,
        shm_root=shm_root,
        game_cwd=args.game_cwd,
        timeout=args.timeout,
        out_json=Path(args.out_json),
        extra_meta={"seed0": int(args.seed0)},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
