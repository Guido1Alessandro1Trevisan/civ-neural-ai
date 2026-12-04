#!/usr/bin/env python3
"""Parallel `.civ5snap` Mid-Game & Endgame Snapshot-Bank Collector.

Harvests diverse mid-game and late-game `.civ5snap` roots across CPU cores via
`civ5-headless --save-turn / --save-out`, classifies each captured snapshot into
`prewar` / `active_war` / `crisis` / `endgame` (or filters `eliminated`) from
its `summary.csv` & `wars.csv`, tags T160-T240 roots for true-victory rollouts
(`true_victory_rollout: true, horizon_turns: 260, max_turns: 450`), and writes a
`save_pool_manifest.json` directly compatible with
`CoEvLearnerServer._load_save_pool_manifest()`.

Default matrix:
  - Turns:     60, 100, 140, 180, 220, 280
  - Handicaps: PRINCE:100 (Fair anchor), KING:100, EMPEROR:100, IMMORTAL:100, DEITY:100
  - Maps:      Pangaea.lua, Continents.lua, Archipelago.lua

Usage examples:
  # Preview planned matrix without running civ5-headless
  .venv/bin/python scripts/collect_hard_snapshots.py --out-dir runs/snap_bank --dry-run

  # Collect across all CPU cores (independent jobs, resumable)
  .venv/bin/python scripts/collect_hard_snapshots.py \\
      --binary ./build/civ5-headless --db data/equal.db \\
      --weights-dir weights/W10_CHAMP --out-dir /dev/shm/snap_bank \\
      --seeds-per-combo 2 --workers 64 --resume

  # Fast chained mode (0->60->100->140->180->220->280 per chain, ~3.5x fewer turns)
  .venv/bin/python scripts/collect_hard_snapshots.py \\
      --binary ./build/civ5-headless --db data/equal.db \\
      --out-dir /dev/shm/snap_bank --chain-turns --seeds-per-combo 4
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


DEFAULT_TURNS: Tuple[int, ...] = (60, 100, 140, 180, 220, 280)
DEFAULT_HANDICAPS: Tuple[str, ...] = (
    "PRINCE:100",
    "KING:100",
    "EMPEROR:100",
    "IMMORTAL:100",
    "DEITY:100",
)
DEFAULT_MAPS: Tuple[str, ...] = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")

MAP_ALIASES: Dict[str, str] = {
    "pangaea": "Pangaea.lua",
    "continents": "Continents.lua",
    "archipelago": "Archipelago.lua",
    "fractal": "Fractal.lua",
    "small_continents": "Small_Continents.lua",
    "communitas": "Communitas.lua",
}

TRUE_VICTORY_TURN_MIN = 160
TRUE_VICTORY_TURN_MAX = 240
TRUE_VICTORY_HORIZON_TURNS = 260
TRUE_VICTORY_MAX_TURNS = 450

DEFAULT_SHORT_HORIZON_TURNS = 80
DEFAULT_SHORT_MAX_TURNS = 280

VALID_BUCKETS: Tuple[str, ...] = ("prewar", "active_war", "crisis", "endgame")

# Optional 7-brain weight filenames discovered automatically under --weights-dir
BRAIN_WEIGHT_FILES: Tuple[Tuple[str, str, str, Tuple[str, ...]], ...] = (
    ("major", "CIV5_NN_WEIGHTS", "CIV5_NN_MODE", ("policy_v3.cvnn", "major.cvnn", "policy_major.cvnn")),
    ("tact", "CIV5_TACTICAL_NN_WEIGHTS", "CIV5_TACTICAL_NN_MODE", ("policy_tactical.cvnn", "tactical.cvnn")),
    ("diplo", "CIV5_DIPLO_NN_WEIGHTS", "CIV5_DIPLO_NN_MODE", ("policy_diplo.cvnn", "diplo.cvnn")),
    ("civics", "CIV5_CIVICS_NN_WEIGHTS", "CIV5_CIVICS_NN_MODE", ("policy_civics.cvnn", "civics.cvnn")),
    ("econ", "CIV5_ECON_NN_WEIGHTS", "CIV5_ECON_NN_MODE", ("policy_econ.cvnn", "econ.cvnn")),
    ("cs", "CIV5_CS_NN_WEIGHTS", "CIV5_CS_NN_MODE", ("policy_citystate.cvnn", "citystate.cvnn")),
    ("barb", "CIV5_BARB_NN_WEIGHTS", "CIV5_BARB_NN_MODE", ("policy_barbarian.cvnn", "barbarian.cvnn")),
)


@dataclass(frozen=True)
class HandicapSpec:
    """Normalized handicap rung (e.g., `KING:100` -> `HANDICAP_KING`, 100%, `king100`)."""

    raw: str
    handicap: str  # e.g. HANDICAP_KING
    pct: int
    slug: str  # e.g. king100

    @property
    def is_fair(self) -> bool:
        return self.handicap == "HANDICAP_PRINCE" or self.pct <= 0


@dataclass(frozen=True)
class SnapshotJob:
    """Single `civ5-headless` snapshot-capture job."""

    root_id: str
    handicap_spec: HandicapSpec
    map_script: str
    seed: int
    save_turn: int
    run_dir: Path
    snapshot_path: Path
    summary_csv: Path
    wars_csv: Path
    events_csv: Path
    nn_mask: str
    players: int
    minors: int
    world_size: str
    game_speed: str
    nn_player: int = 0
    load_save: Optional[Path] = None


@dataclass(frozen=True)
class ClassifiedSnapshot:
    """Parsed & classified state of one captured `.civ5snap` root."""

    root_id: str
    snapshot_path: str
    save_turn: int
    map_script: str
    seed: int
    bucket: str  # "prewar" | "active_war" | "crisis" | "endgame" | "eliminated"
    nn_cities: int
    nn_military: int
    max_opp_military: int
    active_wars: int
    nn_score: int
    max_opp_score: int
    nn_techs: int
    max_opp_techs: int
    nn_era: int
    max_opp_era: int
    alive_majors: int
    min_warscore: float
    recent_city_loss: bool


@dataclass
class JobResult:
    job: SnapshotJob
    ok: bool
    skipped_existing: bool
    elapsed_s: float
    returncode: int = 0
    error: str = ""
    classified: Optional[ClassifiedSnapshot] = None
    sha256: str = ""
    size_bytes: int = 0


def parse_handicap_spec(raw: str) -> HandicapSpec:
    """Parse `KING:100`, `HANDICAP_DEITY:100`, `PRINCE:100`, or `EMPEROR` into a HandicapSpec."""
    s = str(raw).strip()
    if not s:
        raise ValueError("Empty handicap spec")
    if ":" in s:
        name_part, pct_part = s.split(":", 1)
        pct = int(pct_part.strip())
    else:
        name_part, pct = s, 100
    pct = max(0, min(100, pct))
    upper = name_part.strip().upper()
    if not upper.startswith("HANDICAP_"):
        upper = f"HANDICAP_{upper}"
    short = upper[len("HANDICAP_"):].lower()
    canonical_raw = f"{short.upper()}:{pct}"
    slug = f"{short}{pct}"
    return HandicapSpec(raw=canonical_raw, handicap=upper, pct=pct, slug=slug)


def parse_handicaps(spec_list: str) -> List[HandicapSpec]:
    parts = [p.strip() for p in spec_list.split(",") if p.strip()]
    if not parts:
        raise ValueError("At least one handicap spec is required")
    return [parse_handicap_spec(p) for p in parts]


def parse_turns(turn_list: str) -> List[int]:
    turns: List[int] = []
    for tok in turn_list.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok.upper().startswith("T"):
            tok = tok[1:]
        t = int(tok)
        if t <= 0:
            raise ValueError(f"Snapshot turn must be > 0, got {t}")
        turns.append(t)
    if not turns:
        raise ValueError("At least one snapshot turn is required")
    return sorted(set(turns))


def parse_maps(map_list: str) -> List[str]:
    out: List[str] = []
    for tok in map_list.split(","):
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
    if not out:
        raise ValueError("At least one map script is required")
    return out


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None:
        return default
    s = str(val).strip()
    if not s:
        return default
    try:
        return int(float(s))
    except (ValueError, TypeError):
        return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    s = str(val).strip()
    if not s:
        return default
    try:
        return float(s)
    except (ValueError, TypeError):
        return default


def _sha256_file(path: Path) -> Tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 16)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def _first_set_bit(mask_str: str) -> int:
    """Return lowest set player bit index from a mask string (e.g. '0x1' -> 0, '0x15' -> 0, '-1' -> 0)."""
    val = int(str(mask_str).strip(), 0)
    if val <= 0:
        return 0
    for bit in range(64):
        if (val >> bit) & 1:
            return bit
    return 0


def classify_snapshot_state(
    summary_csv: Path | str,
    wars_csv: Optional[Path | str],
    snapshot_path: Path | str,
    root_id: str,
    snapshot_turn: int,
    map_script: str,
    seed: int,
    nn_player: int = 0,
    events_csv: Optional[Path | str] = None,
) -> ClassifiedSnapshot:
    """Classify a captured Turn-N `.civ5snap` into `prewar`, `active_war`, `crisis`, `endgame`, or `eliminated`.

    Reads `summary.csv` and `wars.csv` (plus optional `events.csv` for capture/raze
    detection). Also detects recent city loss directly from `summary.csv`'s trailing
    15-turn city count history so classification stays accurate even when `events.csv`
    is omitted.
    """
    summary_p = Path(summary_csv)
    if not summary_p.exists() or not summary_p.is_file():
        return ClassifiedSnapshot(
            root_id=root_id,
            snapshot_path=str(snapshot_path),
            save_turn=snapshot_turn,
            map_script=map_script,
            seed=seed,
            bucket="eliminated",
            nn_cities=0,
            nn_military=0,
            max_opp_military=0,
            active_wars=0,
            nn_score=0,
            max_opp_score=0,
            nn_techs=0,
            max_opp_techs=0,
            nn_era=0,
            max_opp_era=0,
            alive_majors=0,
            min_warscore=0.0,
            recent_city_loss=False,
        )

    nn_row: Optional[Dict[str, str]] = None
    opp_rows: List[Dict[str, str]] = []
    nn_recent_max_cities = 0

    with summary_p.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            t = _safe_int(row.get("turn"), -1)
            pid = _safe_int(row.get("player"), -1)
            if pid == nn_player and (snapshot_turn - 15) <= t <= snapshot_turn:
                c = _safe_int(row.get("cities"), 0)
                if c > nn_recent_max_cities:
                    nn_recent_max_cities = c
            if t != snapshot_turn:
                continue
            if pid == nn_player:
                nn_row = row
            elif _safe_int(row.get("alive"), 1) == 1:
                opp_rows.append(row)

    max_opp_mil = max((_safe_int(r.get("military_might"), 0) for r in opp_rows), default=0)
    max_opp_score = max((_safe_int(r.get("score"), 0) for r in opp_rows), default=0)
    max_opp_techs = max((_safe_int(r.get("techs"), 0) for r in opp_rows), default=0)
    max_opp_era = max((_safe_int(r.get("era"), 0) for r in opp_rows), default=0)

    if (
        nn_row is None
        or _safe_int(nn_row.get("alive"), 0) == 0
        or _safe_int(nn_row.get("cities"), 0) <= 0
    ):
        return ClassifiedSnapshot(
            root_id=root_id,
            snapshot_path=str(snapshot_path),
            save_turn=snapshot_turn,
            map_script=map_script,
            seed=seed,
            bucket="eliminated",
            nn_cities=0,
            nn_military=0,
            max_opp_military=max_opp_mil,
            active_wars=0,
            nn_score=0,
            max_opp_score=max_opp_score,
            nn_techs=0,
            max_opp_techs=max_opp_techs,
            nn_era=0,
            max_opp_era=max_opp_era,
            alive_majors=len(opp_rows),
            min_warscore=0.0,
            recent_city_loss=False,
        )

    nn_cities = _safe_int(nn_row.get("cities"), 0)
    nn_mil = _safe_int(nn_row.get("military_might"), 0)
    nn_score = _safe_int(nn_row.get("score"), 0)
    nn_techs = _safe_int(nn_row.get("techs"), 0)
    nn_era = _safe_int(nn_row.get("era"), 0)
    alive_majors = 1 + len(opp_rows)
    active_wars = _safe_int(nn_row.get("wars"), 0)
    min_warscore = 0.0
    have_warscore = False

    if wars_csv:
        wars_p = Path(wars_csv)
        if wars_p.exists() and wars_p.is_file():
            war_pairs = 0
            with wars_p.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    if _safe_int(row.get("turn"), -1) != snapshot_turn:
                        continue
                    pa = _safe_int(row.get("a"), -1)
                    pb = _safe_int(row.get("b"), -1)
                    if pa == nn_player:
                        war_pairs += 1
                        ws = _safe_float(row.get("a_warscore"), 0.0)
                        min_warscore = ws if not have_warscore else min(min_warscore, ws)
                        have_warscore = True
                    elif pb == nn_player:
                        war_pairs += 1
                        ws = _safe_float(row.get("b_warscore"), 0.0)
                        min_warscore = ws if not have_warscore else min(min_warscore, ws)
                        have_warscore = True
            active_wars = max(active_wars, war_pairs)

    recent_city_loss = nn_recent_max_cities > nn_cities
    if not recent_city_loss and events_csv:
        ev_p = Path(events_csv)
        if ev_p.exists() and ev_p.is_file():
            with ev_p.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    t = _safe_int(row.get("turn"), -1)
                    if (snapshot_turn - 15) <= t <= snapshot_turn:
                        etype = (row.get("type") or "").strip().lower()
                        if etype in ("capture", "city_capture", "raze") and _safe_int(row.get("b"), -1) == nn_player:
                            recent_city_loss = True
                            break

    max_techs = max(nn_techs, max_opp_techs)
    max_era = max(nn_era, max_opp_era)

    # Classification hierarchy:
    #   1. crisis: recent city loss, losing warscore (<= -25), outnumbered at war (<0.75x),
    #      or multi-front war while behind top military.
    #   2. endgame: late-game victory race (T240+ regardless of war if not in crisis, or
    #      T200+ / Industrial+ era / >=45 techs at peace).
    #   3. active_war: engaged in at least one active war (not in crisis/endgame).
    #   4. prewar: peaceful early/mid-game buildup.
    outnumbered_at_war = active_wars > 0 and max_opp_mil > 0 and nn_mil < int(0.75 * max_opp_mil)
    losing_warscore = active_wars > 0 and have_warscore and min_warscore <= -25.0
    multifront_behind = active_wars >= 2 and max_opp_mil > 0 and nn_mil < max_opp_mil

    if recent_city_loss or outnumbered_at_war or losing_warscore or multifront_behind:
        bucket = "crisis"
    elif (
        snapshot_turn >= 240
        or (active_wars == 0 and (snapshot_turn >= 200 or max_techs >= 45 or max_era >= 5))
    ):
        bucket = "endgame"
    elif active_wars > 0:
        bucket = "active_war"
    else:
        bucket = "prewar"

    return ClassifiedSnapshot(
        root_id=root_id,
        snapshot_path=str(snapshot_path),
        save_turn=snapshot_turn,
        map_script=map_script,
        seed=seed,
        bucket=bucket,
        nn_cities=nn_cities,
        nn_military=nn_mil,
        max_opp_military=max_opp_mil,
        active_wars=active_wars,
        nn_score=nn_score,
        max_opp_score=max_opp_score,
        nn_techs=nn_techs,
        max_opp_techs=max_opp_techs,
        nn_era=nn_era,
        max_opp_era=max_opp_era,
        alive_majors=alive_majors,
        min_warscore=round(min_warscore, 2),
        recent_city_loss=recent_city_loss,
    )


def rollout_policy_for_turn(
    save_turn: int,
    *,
    short_horizon_turns: int = DEFAULT_SHORT_HORIZON_TURNS,
    short_max_turns: int = DEFAULT_SHORT_MAX_TURNS,
) -> Dict[str, Any]:
    """Return rollout horizon metadata; T160-T240 roots get true-victory rollout tags."""
    if TRUE_VICTORY_TURN_MIN <= save_turn <= TRUE_VICTORY_TURN_MAX:
        return {
            "true_victory_rollout": True,
            "horizon_turns": TRUE_VICTORY_HORIZON_TURNS,
            "max_turns": TRUE_VICTORY_MAX_TURNS,
        }
    return {
        "true_victory_rollout": False,
        "horizon_turns": int(short_horizon_turns),
        "max_turns": max(int(short_max_turns), int(save_turn) + int(short_horizon_turns)),
    }


def build_manifest_entry(
    classified: ClassifiedSnapshot,
    handicap_spec: HandicapSpec,
    *,
    nn_mask: str,
    players: int,
    world_size: str,
    game_speed: str,
    sha256: str = "",
    size_bytes: int = 0,
    manifest_dir: Optional[Path] = None,
    relative_paths: bool = False,
    short_horizon_turns: int = DEFAULT_SHORT_HORIZON_TURNS,
    short_max_turns: int = DEFAULT_SHORT_MAX_TURNS,
) -> Dict[str, Any]:
    """Build one `roots[]` record matching `coev_learner_server.py:_load_save_pool_manifest`."""
    snap_str = classified.snapshot_path
    if relative_paths and manifest_dir is not None:
        try:
            snap_str = str(Path(classified.snapshot_path).resolve().relative_to(manifest_dir.resolve()))
        except ValueError:
            snap_str = str(Path(classified.snapshot_path).resolve())

    major_mask_int = int(str(nn_mask).strip(), 0)
    rollout = rollout_policy_for_turn(
        classified.save_turn,
        short_horizon_turns=short_horizon_turns,
        short_max_turns=short_max_turns,
    )

    return {
        "root_id": classified.root_id,
        "snapshot_path": snap_str,
        "turn": int(classified.save_turn),
        "save_turn": int(classified.save_turn),
        "map_script": classified.map_script,
        "seed": int(classified.seed),
        "bucket": classified.bucket,
        "nn_cities": int(classified.nn_cities),
        "nn_military": int(classified.nn_military),
        "max_opp_military": int(classified.max_opp_military),
        "active_wars": int(classified.active_wars),
        "handicap": "HANDICAP_PRINCE",
        "opponent_handicap": handicap_spec.handicap,
        "handicap_pct": int(handicap_spec.pct),
        "opponent_handicap_pct": int(handicap_spec.pct),
        "handicap_spec": handicap_spec.raw,
        "players": int(players),
        "num_civs": int(players),
        "size": world_size,
        "speed": game_speed,
        "nn_mask": nn_mask,
        "major_mask": major_mask_int,
        "true_victory_rollout": bool(rollout["true_victory_rollout"]),
        "horizon_turns": int(rollout["horizon_turns"]),
        "max_turns": int(rollout["max_turns"]),
        "sha256": sha256,
        "size_bytes": int(size_bytes),
        "nn_score": int(classified.nn_score),
        "max_opp_score": int(classified.max_opp_score),
        "nn_techs": int(classified.nn_techs),
        "max_opp_techs": int(classified.max_opp_techs),
        "nn_era": int(classified.nn_era),
        "max_opp_era": int(classified.max_opp_era),
        "alive_majors": int(classified.alive_majors),
        "min_warscore": float(classified.min_warscore),
        "recent_city_loss": bool(classified.recent_city_loss),
    }


def build_manifest(
    results: Sequence[JobResult],
    *,
    manifest_dir: Path,
    config_meta: Mapping[str, Any],
    relative_paths: bool = False,
    include_eliminated: bool = False,
    short_horizon_turns: int = DEFAULT_SHORT_HORIZON_TURNS,
    short_max_turns: int = DEFAULT_SHORT_MAX_TURNS,
) -> Dict[str, Any]:
    """Assemble the complete `save_pool_manifest.json` payload with summary statistics."""
    roots: List[Dict[str, Any]] = []
    by_bucket: Dict[str, int] = {b: 0 for b in VALID_BUCKETS}
    by_handicap: Dict[str, int] = {}
    by_turn: Dict[str, int] = {}
    eliminated_count = 0
    failed_count = 0
    succeeded_count = 0
    true_victory_count = 0

    for res in results:
        if not res.ok or res.classified is None:
            failed_count += 1
            continue
        succeeded_count += 1
        cls = res.classified
        if cls.bucket == "eliminated":
            eliminated_count += 1
            if not include_eliminated:
                continue

        entry = build_manifest_entry(
            cls,
            res.job.handicap_spec,
            nn_mask=res.job.nn_mask,
            players=res.job.players,
            world_size=res.job.world_size,
            game_speed=res.job.game_speed,
            sha256=res.sha256,
            size_bytes=res.size_bytes,
            manifest_dir=manifest_dir,
            relative_paths=relative_paths,
            short_horizon_turns=short_horizon_turns,
            short_max_turns=short_max_turns,
        )
        roots.append(entry)
        if cls.bucket != "eliminated":
            by_bucket[cls.bucket] = by_bucket.get(cls.bucket, 0) + 1
            by_handicap[res.job.handicap_spec.raw] = by_handicap.get(res.job.handicap_spec.raw, 0) + 1
            t_key = f"T{cls.save_turn}"
            by_turn[t_key] = by_turn.get(t_key, 0) + 1
            if entry["true_victory_rollout"]:
                true_victory_count += 1

    roots.sort(key=lambda r: (r["handicap_spec"], r["save_turn"], r["map_script"], r["seed"], r["root_id"]))

    return {
        "schema_version": 1,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "config": dict(config_meta),
        "counts": {
            "total_jobs": len(results),
            "succeeded": succeeded_count,
            "valid_roots": sum(1 for r in roots if r["bucket"] != "eliminated"),
            "eliminated": eliminated_count,
            "failed": failed_count,
            "true_victory_roots": true_victory_count,
            "by_bucket": by_bucket,
            "by_handicap": by_handicap,
            "by_turn": by_turn,
        },
        "roots": roots,
    }


def plan_snapshot_jobs(
    *,
    out_dir: Path,
    handicaps: Sequence[HandicapSpec],
    maps: Sequence[str],
    turns: Sequence[int],
    seeds: Sequence[int],
    players: int = 6,
    minors: int = 12,
    world_size: str = "WORLDSIZE_SMALL",
    game_speed: str = "GAMESPEED_STANDARD",
    nn_mask: str = "0x1",
    fair_nn_mask: str = "-1",
    distinct_seed_per_turn: bool = False,
    chain_turns: bool = False,
) -> List[List[SnapshotJob]]:
    """Plan capture jobs grouped into sequential chains (length 1 unless `chain_turns=True`).

    Each returned chain is executed sequentially on one worker; distinct chains run
    in parallel across all CPU cores.
    """
    sorted_turns = sorted(set(int(t) for t in turns))
    chains: List[List[SnapshotJob]] = []

    for h_idx, hspec in enumerate(handicaps):
        eff_mask = fair_nn_mask if hspec.is_fair else nn_mask
        nn_player = _first_set_bit(eff_mask)
        for m_idx, map_script in enumerate(maps):
            map_slug = Path(map_script).stem.lower()
            for s_idx, base_seed in enumerate(seeds):
                if chain_turns:
                    chain: List[SnapshotJob] = []
                    prev_snap: Optional[Path] = None
                    for save_turn in sorted_turns:
                        root_id = f"{hspec.slug}_{map_slug}_s{base_seed}_t{save_turn}"
                        run_dir = out_dir / hspec.slug / f"t{save_turn}" / root_id
                        snap_path = run_dir / f"{root_id}.civ5snap"
                        job = SnapshotJob(
                            root_id=root_id,
                            handicap_spec=hspec,
                            map_script=map_script,
                            seed=int(base_seed),
                            save_turn=save_turn,
                            run_dir=run_dir,
                            snapshot_path=snap_path,
                            summary_csv=run_dir / "summary.csv",
                            wars_csv=run_dir / "wars.csv",
                            events_csv=run_dir / "events.csv",
                            nn_mask=eff_mask,
                            players=players,
                            minors=minors,
                            world_size=world_size,
                            game_speed=game_speed,
                            nn_player=nn_player,
                            load_save=prev_snap,
                        )
                        chain.append(job)
                        prev_snap = snap_path
                    chains.append(chain)
                else:
                    for t_idx, save_turn in enumerate(sorted_turns):
                        seed_val = (
                            int(base_seed) + t_idx * 997 + h_idx * 17 + m_idx * 3
                            if distinct_seed_per_turn
                            else int(base_seed)
                        )
                        root_id = f"{hspec.slug}_{map_slug}_s{seed_val}_t{save_turn}"
                        run_dir = out_dir / hspec.slug / f"t{save_turn}" / root_id
                        snap_path = run_dir / f"{root_id}.civ5snap"
                        job = SnapshotJob(
                            root_id=root_id,
                            handicap_spec=hspec,
                            map_script=map_script,
                            seed=seed_val,
                            save_turn=save_turn,
                            run_dir=run_dir,
                            snapshot_path=snap_path,
                            summary_csv=run_dir / "summary.csv",
                            wars_csv=run_dir / "wars.csv",
                            events_csv=run_dir / "events.csv",
                            nn_mask=eff_mask,
                            players=players,
                            minors=minors,
                            world_size=world_size,
                            game_speed=game_speed,
                            nn_player=nn_player,
                            load_save=None,
                        )
                        chains.append([job])
    return chains


def discover_brain_env(
    *,
    weights_dir: Optional[Path] = None,
    explicit_weights: Optional[Mapping[str, Optional[str]]] = None,
    nn_mode: str = "greedy",
    temp: float = 0.25,
) -> Dict[str, str]:
    """Build base neural-policy environment variables from `--weights-dir` and explicit flags."""
    env: Dict[str, str] = {}
    explicit = explicit_weights or {}
    for brain_key, w_env, m_env, candidates in BRAIN_WEIGHT_FILES:
        chosen: Optional[Path] = None
        if explicit.get(brain_key):
            p = Path(str(explicit[brain_key]))
            if p.exists():
                chosen = p.resolve()
        elif weights_dir is not None and weights_dir.exists():
            for fname in candidates:
                cand = weights_dir / fname
                if cand.exists() and cand.is_file():
                    chosen = cand.resolve()
                    break
        if chosen is not None:
            env[w_env] = str(chosen)
            env[m_env] = nn_mode
    if env and nn_mode == "sample":
        env["CIV5_NN_TEMP"] = f"{temp:.4f}"
    return env


def build_headless_command(
    job: SnapshotJob,
    *,
    binary: str,
    db_path: str,
    scripts_dir: Optional[str] = None,
    text_db: str = "",
) -> List[str]:
    """Construct the exact `civ5-headless` CLI invocation for a SnapshotJob."""
    cmd: List[str] = [
        binary,
        "--db", db_path,
        "--text-db", text_db,
        "--map", job.map_script,
        "--size", job.world_size,
        "--speed", job.game_speed,
        "--handicap", "HANDICAP_PRINCE",
        "--players", str(job.players),
        "--minors", str(job.minors),
        "--seed", str(job.seed),
        "--turns", str(job.save_turn + 1),
        "--save-turn", str(job.save_turn),
        "--save-out", str(job.snapshot_path),
        "--summary", str(job.summary_csv),
        "--wars", str(job.wars_csv),
        "--events", str(job.events_csv),
        "--logs", "",
    ]
    if scripts_dir:
        cmd.extend(["--scripts", scripts_dir])
    if job.load_save is not None:
        cmd.extend(["--load-save", str(job.load_save)])
    return cmd


def build_job_env(
    job: SnapshotJob,
    base_nn_env: Mapping[str, str],
) -> Dict[str, str]:
    """Build subprocess environment for a SnapshotJob (inherits OS env + NN weights + handicap)."""
    env = dict(os.environ)
    env.update(base_nn_env)
    env["CIV5_NN_MASK"] = job.nn_mask
    if "CIV5_TACTICAL_NN_WEIGHTS" in env:
        env["CIV5_TACTICAL_NN_MASK"] = job.nn_mask
    if "CIV5_DIPLO_NN_WEIGHTS" in env:
        env["CIV5_DIPLO_NN_MASK"] = job.nn_mask
    if "CIV5_CIVICS_NN_WEIGHTS" in env:
        env["CIV5_CIVICS_NN_MASK"] = job.nn_mask
    if "CIV5_ECON_NN_WEIGHTS" in env:
        env["CIV5_ECON_NN_MASK"] = job.nn_mask
    if not job.handicap_spec.is_fair:
        env["CIV5_NN_OPPONENT_HANDICAP"] = job.handicap_spec.handicap
        env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = str(job.handicap_spec.pct)
    else:
        env.pop("CIV5_NN_OPPONENT_HANDICAP", None)
        env.pop("CIV5_NN_OPPONENT_HANDICAP_PCT", None)
    return env


def run_snapshot_chain(
    chain: Sequence[SnapshotJob],
    *,
    binary: str,
    db_path: str,
    scripts_dir: Optional[str],
    base_nn_env: Mapping[str, str],
    cwd: Optional[str],
    timeout_s: float,
    resume: bool,
    rebuild_only: bool,
    min_snap_bytes: int = 1024,
) -> List[JobResult]:
    """Execute one sequential chain (length 1 in independent mode, or T60->...->T280 in chained mode)."""
    out: List[JobResult] = []
    chain_broken = False

    for job in chain:
        t0 = time.monotonic()
        if chain_broken:
            out.append(
                JobResult(
                    job=job,
                    ok=False,
                    skipped_existing=False,
                    elapsed_s=0.0,
                    returncode=-1,
                    error="upstream chained snapshot failed or player eliminated",
                )
            )
            continue

        snap_exists = (
            job.snapshot_path.exists()
            and job.snapshot_path.is_file()
            and job.snapshot_path.stat().st_size >= min_snap_bytes
            and job.summary_csv.exists()
        )
        if (resume or rebuild_only) and snap_exists:
            sha, sz = _sha256_file(job.snapshot_path)
            cls = classify_snapshot_state(
                job.summary_csv,
                job.wars_csv if job.wars_csv.exists() else None,
                job.snapshot_path,
                job.root_id,
                job.save_turn,
                job.map_script,
                job.seed,
                nn_player=job.nn_player,
                events_csv=job.events_csv if job.events_csv.exists() else None,
            )
            if cls.bucket == "eliminated":
                chain_broken = True
            out.append(
                JobResult(
                    job=job,
                    ok=True,
                    skipped_existing=True,
                    elapsed_s=time.monotonic() - t0,
                    returncode=0,
                    classified=cls,
                    sha256=sha,
                    size_bytes=sz,
                )
            )
            continue

        if rebuild_only:
            chain_broken = True
            out.append(
                JobResult(
                    job=job,
                    ok=False,
                    skipped_existing=False,
                    elapsed_s=time.monotonic() - t0,
                    returncode=-1,
                    error="snapshot missing in --rebuild-manifest-only mode",
                )
            )
            continue

        if job.load_save is not None and not job.load_save.exists():
            chain_broken = True
            out.append(
                JobResult(
                    job=job,
                    ok=False,
                    skipped_existing=False,
                    elapsed_s=time.monotonic() - t0,
                    returncode=-1,
                    error=f"missing chained load_save: {job.load_save}",
                )
            )
            continue

        job.run_dir.mkdir(parents=True, exist_ok=True)
        cmd = build_headless_command(
            job,
            binary=binary,
            db_path=db_path,
            scripts_dir=scripts_dir,
        )
        env = build_job_env(job, base_nn_env)

        try:
            proc = subprocess.run(
                cmd,
                cwd=cwd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            chain_broken = True
            out.append(
                JobResult(
                    job=job,
                    ok=False,
                    skipped_existing=False,
                    elapsed_s=time.monotonic() - t0,
                    returncode=-9,
                    error=f"timeout after {timeout_s:.0f}s",
                )
            )
            continue
        except OSError as exc:
            chain_broken = True
            out.append(
                JobResult(
                    job=job,
                    ok=False,
                    skipped_existing=False,
                    elapsed_s=time.monotonic() - t0,
                    returncode=-1,
                    error=f"os error: {exc}",
                )
            )
            continue

        elapsed = time.monotonic() - t0
        if proc.returncode != 0:
            chain_broken = True
            err_tail = (proc.stderr or proc.stdout or "").strip().splitlines()
            err_msg = err_tail[-1] if err_tail else f"exit code {proc.returncode}"
            out.append(
                JobResult(
                    job=job,
                    ok=False,
                    skipped_existing=False,
                    elapsed_s=elapsed,
                    returncode=proc.returncode,
                    error=err_msg,
                )
            )
            continue

        if not job.snapshot_path.exists() or job.snapshot_path.stat().st_size < min_snap_bytes:
            # Game may have finished early by true victory before save_turn
            chain_broken = True
            out.append(
                JobResult(
                    job=job,
                    ok=False,
                    skipped_existing=False,
                    elapsed_s=elapsed,
                    returncode=0,
                    error=f"snapshot not written (game likely ended before T{job.save_turn})",
                )
            )
            continue

        sha, sz = _sha256_file(job.snapshot_path)
        cls = classify_snapshot_state(
            job.summary_csv,
            job.wars_csv if job.wars_csv.exists() else None,
            job.snapshot_path,
            job.root_id,
            job.save_turn,
            job.map_script,
            job.seed,
            nn_player=job.nn_player,
            events_csv=job.events_csv if job.events_csv.exists() else None,
        )
        if cls.bucket == "eliminated":
            chain_broken = True
        out.append(
            JobResult(
                job=job,
                ok=True,
                skipped_existing=False,
                elapsed_s=elapsed,
                returncode=0,
                classified=cls,
                sha256=sha,
                size_bytes=sz,
            )
        )

    return out


def write_manifest_atomic(manifest: Mapping[str, Any], manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, manifest_path)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Fast parallel `.civ5snap` snapshot-bank collector for Civ 5 Neural AI save-forking."
    )
    p.add_argument("--binary", default="./build/civ5-headless", help="Path to civ5-headless binary")
    p.add_argument("--db", default="data/equal.db", help="Path to equal.db / Civ5DebugDatabase.db")
    p.add_argument("--scripts-dir", default="", help="Optional --scripts directory passed to civ5-headless")
    p.add_argument("--cwd", default="", help="Optional working directory for civ5-headless")
    p.add_argument("--out-dir", default="runs/hard_snapshots", help="Directory for captured .civ5snap files and manifest")
    p.add_argument(
        "--manifest-out",
        default="",
        help="Output manifest path (default: <out-dir>/save_pool_manifest.json)",
    )
    p.add_argument(
        "--turns",
        default=",".join(str(t) for t in DEFAULT_TURNS),
        help="Comma-separated snapshot turns (default: 60,100,140,180,220,280)",
    )
    p.add_argument(
        "--handicaps",
        default=",".join(DEFAULT_HANDICAPS),
        help="Comma-separated HANDICAP:PCT specs (default: PRINCE:100,KING:100,EMPEROR:100,IMMORTAL:100,DEITY:100)",
    )
    p.add_argument(
        "--maps",
        default=",".join(DEFAULT_MAPS),
        help="Comma-separated map scripts or aliases (default: Pangaea.lua,Continents.lua,Archipelago.lua)",
    )
    p.add_argument("--seeds-per-combo", type=int, default=2, help="Number of seeds per (handicap, map) combo (default: 2)")
    p.add_argument("--seed-start", type=int, default=1001, help="First seed when --seeds is omitted (default: 1001)")
    p.add_argument("--seeds", default="", help="Explicit comma-separated seed list (overrides --seeds-per-combo)")
    p.add_argument(
        "--distinct-seed-per-turn",
        action="store_true",
        help="Offset seed per turn in independent mode for extra map/state diversity",
    )
    p.add_argument(
        "--chain-turns",
        action="store_true",
        help="Chain T60->T100->...->T280 via --load-save per (handicap, map, seed) (~3.5x faster)",
    )
    p.add_argument("--players", type=int, default=6, help="Number of major civs (default: 6)")
    p.add_argument("--minors", type=int, default=12, help="Number of city-states (default: 12)")
    p.add_argument("--size", default="WORLDSIZE_SMALL", help="World size enum (default: WORLDSIZE_SMALL)")
    p.add_argument("--speed", default="GAMESPEED_STANDARD", help="Game speed enum (default: GAMESPEED_STANDARD)")
    p.add_argument("--nn-mask", default="0x1", help="Bitmask of NN seats for handicap brackets (default: 0x1)")
    p.add_argument("--fair-nn-mask", default="-1", help="Bitmask of NN seats for PRINCE:100 Fair anchor (default: -1)")
    p.add_argument("--weights-dir", default="", help="Optional directory containing champion .cvnn weights")
    p.add_argument("--major-weights", default="", help="Explicit major .cvnn override")
    p.add_argument("--tact-weights", default="", help="Explicit tactical .cvnn override")
    p.add_argument("--diplo-weights", default="", help="Explicit diplo .cvnn override")
    p.add_argument("--civics-weights", default="", help="Explicit civics .cvnn override")
    p.add_argument("--econ-weights", default="", help="Explicit econ .cvnn override")
    p.add_argument("--cs-weights", default="", help="Explicit city-state .cvnn override")
    p.add_argument("--barb-weights", default="", help="Explicit barbarian .cvnn override")
    p.add_argument("--nn-mode", choices=("greedy", "sample"), default="greedy", help="NN mode during capture (default: greedy)")
    p.add_argument("--temp", type=float, default=0.25, help="Sampling temp when --nn-mode sample (default: 0.25)")
    p.add_argument("--workers", type=int, default=0, help="Parallel worker count (default: CPU count)")
    p.add_argument("--timeout-s", type=float, default=600.0, help="Per-game subprocess timeout in seconds (default: 600)")
    p.add_argument("--short-horizon-turns", type=int, default=DEFAULT_SHORT_HORIZON_TURNS, help="Horizon for non-T160..240 roots")
    p.add_argument("--short-max-turns", type=int, default=DEFAULT_SHORT_MAX_TURNS, help="Max turns for non-T160..240 roots")
    p.add_argument("--min-snap-bytes", type=int, default=1024, help="Minimum valid .civ5snap byte size (default: 1024)")
    p.add_argument("--resume", action="store_true", help="Reuse existing captured .civ5snap + summary.csv files")
    p.add_argument("--rebuild-manifest-only", action="store_true", help="Only re-classify existing snapshots and rewrite manifest")
    p.add_argument("--relative-paths", action="store_true", help="Store snapshot_path relative to manifest directory")
    p.add_argument("--include-eliminated", action="store_true", help="Keep eliminated entries in manifest JSON")
    p.add_argument("--dry-run", action="store_true", help="Print planned capture matrix and exit without running")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    turns = parse_turns(args.turns)
    handicaps = parse_handicaps(args.handicaps)
    maps = parse_maps(args.maps)
    if args.seeds.strip():
        seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    else:
        seeds = [args.seed_start + i for i in range(max(1, int(args.seeds_per_combo)))]

    out_dir = Path(args.out_dir).resolve()
    manifest_path = Path(args.manifest_out).resolve() if args.manifest_out.strip() else (out_dir / "save_pool_manifest.json")
    workers = int(args.workers) if int(args.workers) > 0 else (os.cpu_count() or 4)

    chains = plan_snapshot_jobs(
        out_dir=out_dir,
        handicaps=handicaps,
        maps=maps,
        turns=turns,
        seeds=seeds,
        players=args.players,
        minors=args.minors,
        world_size=args.size,
        game_speed=args.speed,
        nn_mask=args.nn_mask,
        fair_nn_mask=args.fair_nn_mask,
        distinct_seed_per_turn=bool(args.distinct_seed_per_turn),
        chain_turns=bool(args.chain_turns),
    )
    total_jobs = sum(len(c) for c in chains)

    base_nn_env = discover_brain_env(
        weights_dir=Path(args.weights_dir) if args.weights_dir.strip() else None,
        explicit_weights={
            "major": args.major_weights or None,
            "tact": args.tact_weights or None,
            "diplo": args.diplo_weights or None,
            "civics": args.civics_weights or None,
            "econ": args.econ_weights or None,
            "cs": args.cs_weights or None,
            "barb": args.barb_weights or None,
        },
        nn_mode=args.nn_mode,
        temp=args.temp,
    )

    if args.dry_run:
        sample_job = chains[0][0]
        sample_cmd = build_headless_command(
            sample_job,
            binary=args.binary,
            db_path=args.db,
            scripts_dir=args.scripts_dir or None,
        )
        preview = {
            "total_jobs": total_jobs,
            "parallel_chains": len(chains),
            "workers": min(workers, len(chains)),
            "chain_turns": bool(args.chain_turns),
            "handicaps": [h.raw for h in handicaps],
            "turns": turns,
            "true_victory_turns": [t for t in turns if TRUE_VICTORY_TURN_MIN <= t <= TRUE_VICTORY_TURN_MAX],
            "maps": maps,
            "seeds": seeds,
            "out_dir": str(out_dir),
            "manifest_out": str(manifest_path),
            "nn_env_keys": sorted(base_nn_env.keys()),
            "sample_command": sample_cmd,
        }
        print(json.dumps(preview, indent=2))
        return 0

    if not args.rebuild_manifest_only and not Path(args.binary).exists():
        print(f"[collect_hard_snapshots] ERROR: binary not found: {args.binary}", file=sys.stderr)
        return 2

    t_start = time.monotonic()
    eff_workers = max(1, min(workers, len(chains)))
    print(
        f"[collect_hard_snapshots] Launching {total_jobs} snapshot jobs "
        f"({len(chains)} chains, workers={eff_workers}, chain_turns={args.chain_turns}) -> {out_dir}",
        flush=True,
    )

    all_results: List[JobResult] = []
    completed_jobs = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as pool:
        futs = [
            pool.submit(
                run_snapshot_chain,
                chain,
                binary=args.binary,
                db_path=args.db,
                scripts_dir=args.scripts_dir or None,
                base_nn_env=base_nn_env,
                cwd=args.cwd or None,
                timeout_s=float(args.timeout_s),
                resume=bool(args.resume),
                rebuild_only=bool(args.rebuild_manifest_only),
                min_snap_bytes=int(args.min_snap_bytes),
            )
            for chain in chains
        ]
        for fut in concurrent.futures.as_completed(futs):
            chain_res = fut.result()
            all_results.extend(chain_res)
            completed_jobs += len(chain_res)
            ok_cnt = sum(1 for r in all_results if r.ok)
            fail_cnt = sum(1 for r in all_results if not r.ok)
            if completed_jobs == total_jobs or completed_jobs % max(1, total_jobs // 10) == 0:
                print(
                    f"[collect_hard_snapshots] progress {completed_jobs}/{total_jobs} "
                    f"(ok={ok_cnt}, fail={fail_cnt}, elapsed={time.monotonic() - t_start:.1f}s)",
                    flush=True,
                )

    config_meta = {
        "binary": args.binary,
        "db": args.db,
        "turns": turns,
        "handicaps": [h.raw for h in handicaps],
        "maps": maps,
        "seeds": seeds,
        "players": args.players,
        "minors": args.minors,
        "size": args.size,
        "speed": args.speed,
        "nn_mask": args.nn_mask,
        "fair_nn_mask": args.fair_nn_mask,
        "chain_turns": bool(args.chain_turns),
        "true_victory_turn_range": [TRUE_VICTORY_TURN_MIN, TRUE_VICTORY_TURN_MAX],
        "true_victory_horizon_turns": TRUE_VICTORY_HORIZON_TURNS,
        "true_victory_max_turns": TRUE_VICTORY_MAX_TURNS,
    }
    manifest = build_manifest(
        all_results,
        manifest_dir=manifest_path.parent,
        config_meta=config_meta,
        relative_paths=bool(args.relative_paths),
        include_eliminated=bool(args.include_eliminated),
        short_horizon_turns=int(args.short_horizon_turns),
        short_max_turns=int(args.short_max_turns),
    )
    write_manifest_atomic(manifest, manifest_path)

    counts = manifest["counts"]
    print(
        f"[collect_hard_snapshots] DONE in {time.monotonic() - t_start:.1f}s -> {manifest_path}\n"
        f"  valid_roots={counts['valid_roots']} (true_victory={counts['true_victory_roots']}, "
        f"eliminated={counts['eliminated']}, failed={counts['failed']})\n"
        f"  by_bucket={counts['by_bucket']}\n"
        f"  by_handicap={counts['by_handicap']}\n"
        f"  by_turn={counts['by_turn']}",
        flush=True,
    )
    return 0 if counts["valid_roots"] > 0 or total_jobs == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
