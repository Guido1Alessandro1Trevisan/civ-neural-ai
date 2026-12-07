#!/usr/bin/env python3
"""Equal-Budget 2-Arm Discovery Wave Orchestrator (`scripts/run_discovery_wave_equal_budget.py`).

Implements the exact experiment specified in `docs/DISCOVERY_WAVE_BRIEF_2026_12_07.md`:
  - Arm 1 (`baseline_recipe`): Standard RL/shaping rollouts + GPU PPO/AdaptiveKL update from
    frozen `Arm D` (`cf_trade_plus_sci_safe_c6.cvfc`) on the same save + Turn-0 mix.
  - Arm 2 (`fow_plan_search`): Coordinated multi-subsystem pure-FoW plan proposals (strictly
    zero-cheat, strict human FoW, `cp_leak == 0`, zero search at Turn-0 eval!) gated by a
    strict **2-Plan Variance Gate**:
      * Phase 1 runs `2` contrasting pure-FoW plans first per save (reusing frozen `Arm D`
        controls via `--control-cache-dir`).
      * If both plans lose with zero meaningful contrast (unrecoverable state), **STOPS
        immediately** (does NOT expand to `K=4..8`) and emits `step_earlier` recommendations
        (`fork_t - 25`, `fork_t - 50`, `fork_t - 75`) or a winnable Prince/King replacement.
      * Expands to `K=4..8` ONLY on contrastive saves, harvests verified (`cp_leak == 0`)
        `(winner_plan, loser_plan)` trajectory pairs prioritizing
        **Official Non-Time Win > Official Time Win > Saved Capital / Real-Empire**,
        and packages them into the exact `.npz` schema consumed by
        `scripts/fc_real_bnw_rl.py train --cf-rank-coef ... --adaptive-kl ...`.
  - Strict **Equal-Budget Accounting (`ArmBudgetLedger` / `EqualBudgetEnforcer`)**:
    Tracks CPU rollout VM-minutes & USD + search CPU VM-minutes & USD + GPU training minutes
    & USD for both arms, charging 100% of Arm 2's plan-search CPU rollouts inside Arm 2's
    identical total USD & VM-minute cap.
  - **Fresh Turn-0 Evaluation & Mandatory 2nd-Seed Replication**:
    Wires unassisted Turn-0 evaluation (`temp=0.0`, zero search) on fresh unseen
    `898001..898018` (`Prince, King, Emperor, Deity + H2H`, `360T`) via
    `scripts/fc_eval_fleet.py`, strictly counting `n01` vs `n10` across Official Non-Time
    Wins, Official Time Wins, and Unfinished T360 Cutoffs with `cp_leak == 0` and
    Holm-Bonferroni / paired CI checks, while keeping sealed `900001..900036` 100% untouched.

Zero `torch` dependency; `--dry-run` validates every stage locally with zero cloud VMs.
"""
from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_async_pipeline as async_pipe  # noqa: E402
import fc_build_preserve_bank as bm  # noqa: E402
import fc_cf_engine as cf_eng  # noqa: E402
import fc_eval  # noqa: E402
import fc_eval_fleet as fleet  # noqa: E402
import fc_real_bnw_rl as bnw_rl  # noqa: E402
from civ_ai.civ5.eval import stats_ci  # noqa: E402


# ============================================================================
# Constants & Strict Seed-Hygiene Invariants
# ============================================================================
DEFAULT_ARM_D_CHECKPOINT = "weights/milestones/cf_trade_plus_sci_safe_c6.cvfc"
DEFAULT_BINARY = os.environ.get("CIV5_HEADLESS_BIN", fleet.DEFAULT_BIN.replace("v21", "v22"))
DEFAULT_PRESERVE_BANK = "data/real_bnw_v20_bank/preserve_bank_820001_820012.npz"
DEFAULT_MAPS: Tuple[str, ...] = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")

# Strictly reserved evaluation & sealed benchmark seed ranges
FRESH_EVAL_SEED_START = 898001
FRESH_EVAL_SEED_COUNT = 18
FRESH_EVAL_SEEDS: frozenset[int] = frozenset(
    range(FRESH_EVAL_SEED_START, FRESH_EVAL_SEED_START + FRESH_EVAL_SEED_COUNT)
)
SEALED_DEITY_SEED_START = 900001
SEALED_DEITY_SEED_COUNT = 36
SEALED_DEITY_SEEDS: frozenset[int] = frozenset(
    range(SEALED_DEITY_SEED_START, SEALED_DEITY_SEED_START + SEALED_DEITY_SEED_COUNT)
)

DEFAULT_TRAIN_SEED_START = 891001
DEFAULT_POOL_SIZE = 30  # In required 24..36 independent maps range
MIN_POOL_MAPS = 24
MAX_POOL_MAPS = 36

# Strict outcome encoding for `official_outcome` array in `.npz`
OUTCOME_OFFICIAL_NON_TIME_WIN = 2
OUTCOME_OFFICIAL_TIME_WIN = 1
OUTCOME_SURVIVED_LOSS = 0
OUTCOME_ELIMINATED = -1

# Forbidden env keys that would violate strict human FoW or pure-neural integrity
FORBIDDEN_CHEAT_OR_PROBE_ENV_KEYS: frozenset[str] = frozenset(
    {
        "CIV5_FC_TEACHER_MASK",
        "CIV5_FC_PROBE1_FORCE_MODE",
        "CIV5_FC_PROBE_TURN",
        "CIV5_FC_REPLAY_SCRIPT",
        "CIV5_DEBUG_REVEAL_MAP",
        "CIV5_REVEAL_ALL",
        "CIV5_OMNISCIENT",
    }
)

DIFFICULTY_TO_HANDICAP: Dict[str, str] = {
    "prince": "HANDICAP_PRINCE",
    "king": "HANDICAP_KING",
    "emperor": "HANDICAP_EMPEROR",
    "immortal": "HANDICAP_IMMORTAL",
    "deity": "HANDICAP_DEITY",
}

DIFFICULTY_TO_ID: Dict[str, int] = dict(bnw_rl.DIFF_TO_ID)


class SeedHygieneError(ValueError):
    """Raised when training/eval seeds overlap reserved fresh eval or sealed Deity seeds."""


class BudgetExceededError(RuntimeError):
    """Raised when an arm attempts to spend past its equal-budget cap."""


class FoWIntegrityError(RuntimeError):
    """Raised when a plan proposal violates strict human FoW or `cp_leak == 0`."""


class MapLeakageError(ValueError):
    """Raised when any `(difficulty, map_name, map_seed)` group leaks across train/eval splits."""


def make_map_group_key(difficulty: str, map_name: str, seed: int) -> Tuple[str, str, int]:
    """Canonical map-level identity key `(difficulty, map_name, map_seed)`."""
    diff_norm = str(difficulty).strip().lower()
    map_norm = str(map_name).strip()
    if not diff_norm or not map_norm:
        raise ValueError(f"Invalid map_group_key components: difficulty={difficulty!r}, map_name={map_name!r}")
    return (diff_norm, map_norm, int(seed))


def validate_seed_disjointness(
    train_seeds: Iterable[int],
    *,
    eval_seeds: Iterable[int] = FRESH_EVAL_SEEDS,
    sealed_seeds: Iterable[int] = SEALED_DEITY_SEEDS,
    extra_reserved_seeds: Optional[Iterable[int]] = None,
) -> Dict[str, Any]:
    """Enforce zero overlap between training seeds, fresh eval (`898k`), and sealed (`900k`)."""
    train_set = {int(s) for s in train_seeds}
    eval_set = {int(s) for s in eval_seeds}
    sealed_set = {int(s) for s in sealed_seeds}
    extra_set = {int(s) for s in (extra_reserved_seeds or ())}

    overlap_eval = sorted(train_set & eval_set)
    overlap_sealed = sorted(train_set & sealed_set)
    overlap_extra = sorted(train_set & extra_set)
    eval_sealed_overlap = sorted(eval_set & sealed_set)

    violations: List[str] = []
    if overlap_eval:
        violations.append(f"train_vs_fresh_eval_overlap={overlap_eval[:8]}")
    if overlap_sealed:
        violations.append(f"train_vs_sealed_900k_overlap={overlap_sealed[:8]}")
    if overlap_extra:
        violations.append(f"train_vs_extra_reserved_overlap={overlap_extra[:8]}")
    if eval_sealed_overlap:
        violations.append(f"eval_vs_sealed_900k_overlap={eval_sealed_overlap[:8]}")

    if violations:
        raise SeedHygieneError("Seed hygiene violation: " + "; ".join(violations))

    return {
        "passed": True,
        "n_train_seeds": len(train_set),
        "train_seed_min": (min(train_set) if train_set else None),
        "train_seed_max": (max(train_set) if train_set else None),
        "fresh_eval_range": f"{min(eval_set)}..{max(eval_set)}" if eval_set else "",
        "sealed_deity_range": f"{min(sealed_set)}..{max(sealed_set)}" if sealed_set else "",
        "overlap_fresh_eval": 0,
        "overlap_sealed_deity": 0,
    }


# ============================================================================
# 1. Balanced Variance-Rich Starting Pool Builder (24-36 Independent Maps)
# ============================================================================
@dataclasses.dataclass(frozen=True)
class StartingPosition:
    save_id: str
    seed: int
    map_name: str
    difficulty: str
    handicap: str
    bucket: str  # "winnable_close" | "peaceful_macro" | "threatened_defense"
    fork_t: int
    inflection_t: int
    offset_before_inflection: int  # 30, 60, or 100
    group_id: int
    save_path: Optional[str] = None
    metadata: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_save_point(self) -> cf_eng.SavePoint:
        return cf_eng.SavePoint(
            save_id=self.save_id,
            save_path=self.save_path,
            seed=self.seed,
            difficulty=self.difficulty,
            handicap=self.handicap,
            map_name=self.map_name,
            save_t=self.fork_t,
            horizon_tag=f"{self.bucket}_Tminus{self.offset_before_inflection}",
            metadata={
                "bucket": self.bucket,
                "inflection_t": self.inflection_t,
                "offset_before_inflection": self.offset_before_inflection,
                "group_id": self.group_id,
                **self.metadata,
            },
        )

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def _deterministic_group_id(save_id: str, seed: int, fork_t: int) -> int:
    digest = hashlib.sha256(f"{save_id}:{seed}:{fork_t}".encode("utf-8")).digest()
    return 100_000 + (int.from_bytes(digest[:4], "little") % 899_999)


def _classify_manifest_save_bucket(item: Mapping[str, Any], diff: str, save_t: int) -> Tuple[str, int, int]:
    """Classify a save_bank_manifest entry into bucket + `(inflection_t, offset)`."""
    explicit_bucket = str(item.get("bucket", "")).strip().lower()
    horizon = str(item.get("horizon", "")).strip().lower()
    if explicit_bucket in ("winnable_close", "peaceful_macro", "threatened_defense"):
        bucket = explicit_bucket
    elif "defense" in horizon or (diff in ("emperor", "deity") and save_t <= 115):
        bucket = "threatened_defense"
    elif diff in ("prince", "king") and (save_t >= 165 or "endgame" in horizon or "close" in horizon):
        bucket = "winnable_close"
    else:
        bucket = "peaceful_macro"

    if item.get("inflection_t") is not None:
        infl_t = int(item["inflection_t"])
        offset = max(10, infl_t - save_t)
    elif bucket == "winnable_close":
        offset = 30 if save_t >= 200 else 60
        infl_t = save_t + offset
    elif bucket == "threatened_defense":
        offset = 30 if save_t >= 90 else (60 if save_t >= 60 else 100)
        infl_t = save_t + offset
    else:
        offset = 60 if save_t >= 120 else 100
        infl_t = save_t + offset
    return bucket, infl_t, offset


def build_balanced_starting_pool(
    *,
    n_maps: int = DEFAULT_POOL_SIZE,
    seed_start: int = DEFAULT_TRAIN_SEED_START,
    save_bank_manifest: Optional[Path] = None,
    maps: Sequence[str] = DEFAULT_MAPS,
    eval_seeds: Iterable[int] = FRESH_EVAL_SEEDS,
    sealed_seeds: Iterable[int] = SEALED_DEITY_SEEDS,
    allow_small_pool: bool = False,
) -> List[StartingPosition]:
    """Build a balanced variance-rich pool of `24..36` distinct independent maps.

    Mixes:
      (a) `winnable_close`: Winnable Prince & King mid/late-game saves (`T-30`/`T-60`
          before finish) where different plans flip Official Non-Time / Time winners.
      (b) `peaceful_macro`: Peaceful King/Emperor/Prince macro saves (`T-60`/`T-100`
          before midgame science/solvency inflection points).
      (c) `threatened_defense`: Threatened King/Emperor/Deity defense saves
          (`T-30`, `T-60`, `T-100` before invasion/capital-loss inflection points).

    Guarantees 100% distinct independent map seeds strictly disjoint from
    `898001..898018` and sealed `900001..900036`.
    """
    if not allow_small_pool and not (MIN_POOL_MAPS <= int(n_maps) <= MAX_POOL_MAPS):
        raise ValueError(
            f"Starting pool size must be in [{MIN_POOL_MAPS}, {MAX_POOL_MAPS}] distinct maps, got {n_maps}"
        )
    if int(n_maps) < 3:
        raise ValueError(f"n_maps must be >= 3 to cover all 3 pool buckets, got {n_maps}")

    reserved: Set[int] = {int(s) for s in eval_seeds} | {int(s) for s in sealed_seeds}
    positions: List[StartingPosition] = []
    used_seeds: Set[int] = set()

    if save_bank_manifest is not None and Path(save_bank_manifest).is_file():
        raw = json.loads(Path(save_bank_manifest).read_text(encoding="utf-8"))
        entries = raw.get("saves", raw if isinstance(raw, list) else [])
        save_dir = Path(save_bank_manifest).parent / "saves"
        by_bucket: Dict[str, List[StartingPosition]] = {
            "winnable_close": [],
            "peaceful_macro": [],
            "threatened_defense": [],
        }
        for idx, item in enumerate(entries):
            seed_i = int(item.get("seed", -1))
            if seed_i <= 0 or seed_i in reserved or seed_i in used_seeds:
                continue
            diff = str(item.get("diff", item.get("difficulty", "king"))).strip().lower()
            if diff not in DIFFICULTY_TO_HANDICAP:
                continue
            save_t = max(15, int(item.get("save_t", 120)))
            bucket, infl_t, offset = _classify_manifest_save_bucket(item, diff, save_t)
            mp = str(item.get("map", maps[idx % len(maps)]))
            sf = item.get("save_file") or item.get("save_path")
            spath = None
            if sf:
                sf_p = Path(sf)
                spath = str(sf_p if sf_p.is_absolute() else (save_dir / sf_p))
            sid = str(item.get("tag", f"{bucket}_{diff}_s{seed_i}_t{save_t}"))
            gid = _deterministic_group_id(sid, seed_i, save_t)
            by_bucket[bucket].append(
                StartingPosition(
                    save_id=sid,
                    seed=seed_i,
                    map_name=mp,
                    difficulty=diff,
                    handicap=str(item.get("oh", DIFFICULTY_TO_HANDICAP[diff])),
                    bucket=bucket,
                    fork_t=save_t,
                    inflection_t=infl_t,
                    offset_before_inflection=offset,
                    group_id=gid,
                    save_path=spath,
                    metadata={"source": "save_bank_manifest"},
                )
            )
            used_seeds.add(seed_i)

        # Round-robin pick across the 3 buckets so the pool stays balanced
        bucket_order = ("winnable_close", "peaceful_macro", "threatened_defense")
        ptrs = {b: 0 for b in bucket_order}
        while len(positions) < int(n_maps):
            progressed = False
            for b in bucket_order:
                if ptrs[b] < len(by_bucket[b]) and len(positions) < int(n_maps):
                    positions.append(by_bucket[b][ptrs[b]])
                    ptrs[b] += 1
                    progressed = True
            if not progressed:
                break

    # Synthesize remaining positions up to `n_maps` with balanced buckets, difficulties,
    # map types, and T-30 / T-60 / T-100 inflection offsets.
    n_rem = int(n_maps) - len(positions)
    if n_rem > 0:
        cur_seed = int(seed_start)

        def _next_clean_seed() -> int:
            nonlocal cur_seed
            while cur_seed in reserved or cur_seed in used_seeds:
                cur_seed += 1
            s = cur_seed
            cur_seed += 1
            used_seeds.add(s)
            return s

        # Balanced 1/3 split across (winnable_close, peaceful_macro, threatened_defense)
        bucket_specs: Tuple[Tuple[str, Tuple[str, ...], Tuple[Tuple[int, int], ...]], ...] = (
            # (bucket, difficulty_cycle, (fork_t, offset_before_inflection) cycle)
            ("winnable_close", ("prince", "king", "king", "prince"), ((180, 60), (210, 30), (160, 100))),
            ("peaceful_macro", ("king", "emperor", "prince"), ((120, 60), (90, 100), (150, 30))),
            ("threatened_defense", ("king", "emperor", "deity", "deity"), ((65, 30), (55, 60), (45, 100))),
        )
        b_counts = {b: sum(1 for p in positions if p.bucket == b) for b, _, _ in bucket_specs}
        for i in range(n_rem):
            # Pick the currently least-populated bucket for strict balance
            b_idx = min(range(len(bucket_specs)), key=lambda idx: (b_counts[bucket_specs[idx][0]], idx))
            bucket, diff_cycle, t_cycle = bucket_specs[b_idx]
            occ = b_counts[bucket]
            b_counts[bucket] += 1
            diff = diff_cycle[occ % len(diff_cycle)]
            fork_t, offset = t_cycle[occ % len(t_cycle)]
            infl_t = fork_t + offset
            seed_i = _next_clean_seed()
            mp = maps[(len(positions)) % len(maps)]
            sid = f"{bucket}_{diff}_s{seed_i}_t{fork_t}_m{offset}"
            gid = _deterministic_group_id(sid, seed_i, fork_t)
            positions.append(
                StartingPosition(
                    save_id=sid,
                    seed=seed_i,
                    map_name=mp,
                    difficulty=diff,
                    handicap=DIFFICULTY_TO_HANDICAP[diff],
                    bucket=bucket,
                    fork_t=fork_t,
                    inflection_t=infl_t,
                    offset_before_inflection=offset,
                    group_id=gid,
                    save_path=None,
                    metadata={"source": "synthesized_balanced_pool"},
                )
            )

    # Final strict verification: distinct seeds & zero overlap with fresh eval + sealed
    all_seeds = [p.seed for p in positions]
    if len(set(all_seeds)) != len(all_seeds):
        raise SeedHygieneError("Starting pool contains duplicate map seeds!")
    validate_seed_disjointness(all_seeds, eval_seeds=eval_seeds, sealed_seeds=sealed_seeds)
    return positions


def summarize_starting_pool(positions: Sequence[StartingPosition]) -> Dict[str, Any]:
    by_bucket: Dict[str, int] = {}
    by_diff: Dict[str, int] = {}
    by_map: Dict[str, int] = {}
    by_offset: Dict[str, int] = {}
    for p in positions:
        by_bucket[p.bucket] = by_bucket.get(p.bucket, 0) + 1
        by_diff[p.difficulty] = by_diff.get(p.difficulty, 0) + 1
        by_map[p.map_name] = by_map.get(p.map_name, 0) + 1
        ok = f"T-{p.offset_before_inflection}"
        by_offset[ok] = by_offset.get(ok, 0) + 1
    return {
        "n_positions": len(positions),
        "n_distinct_maps": len({p.seed for p in positions}),
        "by_bucket": by_bucket,
        "by_difficulty": by_diff,
        "by_map": by_map,
        "by_inflection_offset": by_offset,
    }


# ============================================================================
# 2. Coordinated Multi-Subsystem FoW Plan Discovery + 2-Plan Variance Gate
# ============================================================================
@dataclasses.dataclass(frozen=True)
class FoWPlanProposal:
    """One pure-FoW coordinated multi-subsystem rollout proposal for training search ONLY.

    Zero hardcoded strategy at Turn-0 eval: plans only configure verified C++ runtime
    exploration knobs (`CIV5_FC_TEMP`, `CIV5_FC_SEED`, `CIV5_FC_MACRO_EPS`, optional
    diverse pure-neural `CIV5_FC_WEIGHTS`) with `CIV5_FC_STRICT_AUDIT=1` and `cp_leak == 0`.
    """

    plan_id: int
    name: str
    phase: int  # 1 = initial 2-plan gate, 2 = expansion K=3..8
    temp: float
    macro_eps: float
    seed_salt: int
    description: str
    weights_override: Optional[str] = None

    def to_runtime_env(
        self,
        pos: StartingPosition,
        *,
        base_checkpoint: str,
        fct1_path: Optional[str] = None,
        audit_path: Optional[str] = None,
        wave_seed: int = 42,
    ) -> Dict[str, str]:
        """Return verified strict-FoW runtime env dict for `civ5-headless`."""
        seed_mat = f"{pos.save_id}:{pos.seed}:{pos.fork_t}:{self.plan_id}:{self.seed_salt}:{wave_seed}"
        fc_seed = int.from_bytes(hashlib.sha256(seed_mat.encode("utf-8")).digest()[:8], "little") & 0xFFFFFFFFFFFFFFFF
        env: Dict[str, str] = {
            "CIV5_FC_WEIGHTS": str(self.weights_override or base_checkpoint),
            "CIV5_FC_FEAT_SCHEMA": "2",
            "CIV5_FC_TEMP": f"{self.temp:.4f}",
            "CIV5_FC_SEED": str(fc_seed),
            "CIV5_FC_STRICT_AUDIT": "1",
            "CIV5_FC_RECORD_SEAT0_ONLY": "1",
            "CIV5_FULL_CONTROL_MASK": "1",
        }
        if self.macro_eps > 0.0:
            env["CIV5_FC_MACRO_EPS"] = f"{self.macro_eps:.4f}"
        if pos.handicap != "HANDICAP_PRINCE":
            env["CIV5_VARIANT_MASK"] = "1"
            env["CIV5_NN_OPPONENT_HANDICAP"] = pos.handicap
            env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
        else:
            env["CIV5_NN_MASK"] = "0"
        if fct1_path:
            env["CIV5_FC_FCT1_PATH"] = str(fct1_path)
        if audit_path:
            env["CIV5_FC_AUDIT_PATH"] = str(audit_path)

        verify_strict_fow_env(env)
        return env


def verify_strict_fow_env(env: Mapping[str, str]) -> None:
    """Assert that a runtime env dictionary contains zero cheat/probe/FoW-bypass knobs."""
    forbidden_found = sorted(k for k in env.keys() if k in FORBIDDEN_CHEAT_OR_PROBE_ENV_KEYS)
    if forbidden_found:
        raise FoWIntegrityError(f"Forbidden non-FoW / probe env keys detected: {forbidden_found}")
    if env.get("CIV5_FC_STRICT_AUDIT") != "1":
        raise FoWIntegrityError("CIV5_FC_STRICT_AUDIT=1 is mandatory for all discovery rollouts")
    if env.get("CIV5_FC_FEAT_SCHEMA") != "2":
        raise FoWIntegrityError("CIV5_FC_FEAT_SCHEMA=2 is mandatory for PureCivFormer parity")


def build_default_fow_plan_library(
    *,
    expand_k: int = 6,
    proposal_checkpoints: Optional[Sequence[str]] = None,
) -> List[FoWPlanProposal]:
    """Build 2 Phase-1 contrasting pure-FoW plans + up to 6 Phase-2 expansion plans (total 4..8)."""
    k_eff = max(4, min(8, int(expand_k)))
    alt_ckpts = [str(c).strip() for c in (proposal_checkpoints or ()) if str(c).strip()]

    def _alt_w(idx: int) -> Optional[str]:
        if not alt_ckpts:
            return None
        return alt_ckpts[idx % len(alt_ckpts)]

    catalog: List[FoWPlanProposal] = [
        # Phase 1: Initial 2 contrasting pure-FoW coordinated multi-subsystem plans
        FoWPlanProposal(
            plan_id=0,
            name="plan_0_disciplined_macro",
            phase=1,
            temp=0.14,
            macro_eps=0.00,
            seed_salt=101,
            description="Low-temperature disciplined macro + defense continuation under strict FoW",
            weights_override=None,
        ),
        FoWPlanProposal(
            plan_id=1,
            name="plan_1_coordinated_pivot",
            phase=1,
            temp=0.34,
            macro_eps=0.08,
            seed_salt=211,
            description="Coordinated multi-subsystem exploration (prod/purchase + unit defense + sci/solvency)",
            weights_override=(_alt_w(0) if alt_ckpts else None),
        ),
        # Phase 2: Expanded pure-FoW plans (K=3..8), invoked ONLY on saves passing 2-Plan Variance Gate
        FoWPlanProposal(
            plan_id=2,
            name="plan_2_tactical_midtemp",
            phase=2,
            temp=0.22,
            macro_eps=0.03,
            seed_salt=307,
            description="Moderate-temp tactical + city-production branch under strict FoW",
            weights_override=None,
        ),
        FoWPlanProposal(
            plan_id=3,
            name="plan_3_bold_macro_search",
            phase=2,
            temp=0.40,
            macro_eps=0.12,
            seed_salt=409,
            description="High-diversity multi-subsystem macro pivot under strict FoW",
            weights_override=(_alt_w(1) if len(alt_ckpts) >= 2 else None),
        ),
        FoWPlanProposal(
            plan_id=4,
            name="plan_4_steady_alt_seed",
            phase=2,
            temp=0.18,
            macro_eps=0.02,
            seed_salt=503,
            description="Low-noise alternate-seed trajectory for solvency/tech pacing",
            weights_override=None,
        ),
        FoWPlanProposal(
            plan_id=5,
            name="plan_5_defense_response",
            phase=2,
            temp=0.30,
            macro_eps=0.06,
            seed_salt=601,
            description="Mid-high exploration pairing defender purchase/build with tactical repositioning",
            weights_override=(_alt_w(0) if alt_ckpts else None),
        ),
        FoWPlanProposal(
            plan_id=6,
            name="plan_6_high_div_closing",
            phase=2,
            temp=0.45,
            macro_eps=0.15,
            seed_salt=701,
            description="High-exploration branch probing non-time Space/Domination closing pivots",
            weights_override=(_alt_w(2) if len(alt_ckpts) >= 3 else None),
        ),
        FoWPlanProposal(
            plan_id=7,
            name="plan_7_balanced_alt_ckpt",
            phase=2,
            temp=0.26,
            macro_eps=0.05,
            seed_salt=809,
            description="Balanced pure-neural trajectory branch (alternate checkpoint if supplied)",
            weights_override=(_alt_w(1) if alt_ckpts else None),
        ),
    ]
    return catalog[:k_eff]


@dataclasses.dataclass(frozen=True)
class PlanRolloutOutcome:
    """Verified outcome telemetry from playing one FoW plan forward from a save."""

    save_id: str
    plan_id: int
    plan_name: str
    seed: int
    difficulty: str
    fork_t: int
    end_turn: int
    official_ended: bool
    won: bool
    non_time_win: bool
    victory_type: str
    alive: bool
    capital_saved: bool
    science: float
    bankrupt_turns: int
    vts_rank: int
    cp_leak: int = 0
    fow_violations: int = 0
    fct1_path: Optional[str] = None
    summary_csv: Optional[str] = None
    events_csv: Optional[str] = None
    from_control_cache: bool = False
    wall_s: float = 0.0
    # Optional pre-parsed decision records (used in dry-run / zero-disk unit tests)
    mock_decisions: Optional[List[Dict[str, Any]]] = None

    @property
    def is_time_win(self) -> bool:
        return bool(self.official_ended and self.won and not self.non_time_win)

    @property
    def is_official_non_time_win(self) -> bool:
        return bool(self.official_ended and self.won and self.non_time_win)

    @property
    def is_clean_fow(self) -> bool:
        return (int(self.cp_leak) == 0) and (int(self.fow_violations) == 0)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "save_id": self.save_id,
            "plan_id": self.plan_id,
            "plan_name": self.plan_name,
            "seed": self.seed,
            "difficulty": self.difficulty,
            "fork_t": self.fork_t,
            "end_turn": self.end_turn,
            "official_ended": self.official_ended,
            "won": self.won,
            "non_time_win": self.non_time_win,
            "victory_type": self.victory_type,
            "alive": self.alive,
            "capital_saved": self.capital_saved,
            "science": round(float(self.science), 2),
            "bankrupt_turns": int(self.bankrupt_turns),
            "vts_rank": int(self.vts_rank),
            "cp_leak": int(self.cp_leak),
            "fow_violations": int(self.fow_violations),
            "official_outcome_code": encode_official_outcome(self),
            "outcome_score": round(compute_plan_outcome_score(self), 5),
            "from_control_cache": self.from_control_cache,
        }


def encode_official_outcome(outcome: PlanRolloutOutcome) -> int:
    """Strictly separate Official Non-Time Win (2) > Official Time Win (1) > Survived (0) > Eliminated (-1)."""
    if outcome.is_official_non_time_win:
        return OUTCOME_OFFICIAL_NON_TIME_WIN
    if outcome.is_time_win:
        return OUTCOME_OFFICIAL_TIME_WIN
    if outcome.alive:
        return OUTCOME_SURVIVED_LOSS
    return OUTCOME_ELIMINATED


def compute_plan_outcome_score(outcome: PlanRolloutOutcome) -> float:
    """Strict lexicographic-tier continuous outcome score for CF ranking distillation.

    Guarantees strict separation:
      - Any Official Non-Time Win: `[+3.00, +3.70]`
      - Any Official Time Win:     `[+1.25, +1.90]` (penalizes Wonder-padded non-VTS#1 Time wins)
      - Survived Loss:             `[-0.45, +0.75]` (credits Saved Capital + Science + Solvency)
      - Eliminated:                `[-1.50, -0.60]` (graded by survival turns)
    """
    solvency_frac = max(0.0, 1.0 - min(80.0, float(max(0, outcome.bankrupt_turns))) / 80.0)
    sci_frac = min(1.0, max(0.0, float(outcome.science)) / 500.0)
    surv_frac = min(1.0, max(0.0, float(outcome.end_turn)) / 360.0)

    if outcome.is_official_non_time_win:
        speed_bonus = 0.50 * max(0.0, (360.0 - float(outcome.end_turn)) / 180.0)
        return 3.00 + speed_bonus + 0.20 * solvency_frac
    if outcome.is_time_win:
        vts_term = 0.25 if int(outcome.vts_rank) == 1 else -0.20
        return 1.50 + vts_term + 0.15 * sci_frac + 0.05 * solvency_frac
    if outcome.alive:
        cap_term = 0.35 if outcome.capital_saved else -0.15
        vts_bonus = max(-0.20, 0.15 - 0.07 * max(0, int(outcome.vts_rank) - 1))
        return cap_term + vts_bonus + 0.15 * sci_frac + 0.10 * solvency_frac
    # Eliminated
    return -1.50 + 0.70 * surv_frac + 0.10 * sci_frac + 0.10 * solvency_frac


@dataclasses.dataclass(frozen=True)
class VarianceGateConfig:
    """Thresholds for the mandatory 2-Plan Variance Gate."""

    min_survival_delta: int = 15
    min_sci_solvency_delta: float = 0.25
    min_score_delta: float = 0.22
    step_earlier_offsets: Tuple[int, ...] = (25, 50, 75)
    min_fork_turn: int = 15


@dataclasses.dataclass(frozen=True)
class VarianceGateDecision:
    save_id: str
    seed: int
    difficulty: str
    bucket: str
    fork_t: int
    expand: bool
    action: str  # "expand_k" | "stop_unrecoverable" | "disqualified_leak"
    reason: str
    outcome_flip: bool
    official_non_time_flip: bool
    saved_capital_flip: bool
    survival_delta: int
    sci_solvency_delta: float
    sci_delta: float
    bankrupt_turns_delta: int
    score_delta: float
    plan0_score: float
    plan1_score: float
    step_earlier_candidates: Tuple[int, ...] = ()
    replacement_recommendation: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def evaluate_two_plan_variance_gate(
    pos: StartingPosition,
    plan0: PlanRolloutOutcome,
    plan1: PlanRolloutOutcome,
    *,
    cfg: VarianceGateConfig = VarianceGateConfig(),
) -> VarianceGateDecision:
    """Evaluate Phase-1 2-plan contrast and decide whether to expand to `K=4..8` or STOP.

    If BOTH plans lose with zero meaningful contrast (unrecoverable state):
      - `expand = False`, `action = "stop_unrecoverable"` (DO NOT expand to K=4..8!).
      - Emits `step_earlier_candidates = (fork_t - 25, fork_t - 50, fork_t - 75)` (filtered
        to `>= cfg.min_fork_turn`) and a `replacement_recommendation` ("step_earlier" or
        "replace_with_winnable_prince_king").
    """
    if not (plan0.is_clean_fow and plan1.is_clean_fow):
        return VarianceGateDecision(
            save_id=pos.save_id,
            seed=pos.seed,
            difficulty=pos.difficulty,
            bucket=pos.bucket,
            fork_t=pos.fork_t,
            expand=False,
            action="disqualified_leak",
            reason=f"cp_leak_or_fow_violation(p0={plan0.cp_leak}/{plan0.fow_violations},p1={plan1.cp_leak}/{plan1.fow_violations})",
            outcome_flip=False,
            official_non_time_flip=False,
            saved_capital_flip=False,
            survival_delta=0,
            sci_solvency_delta=0.0,
            sci_delta=0.0,
            bankrupt_turns_delta=0,
            score_delta=0.0,
            plan0_score=round(compute_plan_outcome_score(plan0), 4),
            plan1_score=round(compute_plan_outcome_score(plan1), 4),
            step_earlier_candidates=(),
            replacement_recommendation="audit_and_fix_cp_leak_before_reuse",
        )

    c0 = encode_official_outcome(plan0)
    c1 = encode_official_outcome(plan1)
    s0 = compute_plan_outcome_score(plan0)
    s1 = compute_plan_outcome_score(plan1)

    outcome_flip = c0 != c1
    official_non_time_flip = plan0.is_official_non_time_win != plan1.is_official_non_time_win
    saved_capital_flip = (plan0.alive and plan0.capital_saved) != (plan1.alive and plan1.capital_saved)
    survival_delta = abs(int(plan0.end_turn) - int(plan1.end_turn))
    sci_delta = abs(float(plan0.science) - float(plan1.science))
    bankr_delta = abs(int(plan0.bankrupt_turns) - int(plan1.bankrupt_turns))
    sci_norm = sci_delta / max(50.0, float(max(plan0.science, plan1.science)))
    solv_norm = float(bankr_delta) / 30.0
    sci_solvency_delta = round(sci_norm + solv_norm, 4)
    score_delta = round(abs(s0 - s1), 4)

    reasons: List[str] = []
    if official_non_time_flip:
        reasons.append("official_non_time_flip")
    if outcome_flip:
        reasons.append(f"outcome_flip({c0}->{c1})")
    if saved_capital_flip:
        reasons.append("saved_capital_flip")
    if survival_delta >= int(cfg.min_survival_delta):
        reasons.append(f"survival_delta={survival_delta}>={cfg.min_survival_delta}")
    if sci_solvency_delta >= float(cfg.min_sci_solvency_delta):
        reasons.append(f"sci_solvency_delta={sci_solvency_delta:.3f}>={cfg.min_sci_solvency_delta:.3f}")
    if score_delta >= float(cfg.min_score_delta):
        reasons.append(f"score_delta={score_delta:.3f}>={cfg.min_score_delta:.3f}")

    both_lost = (not plan0.won) and (not plan1.won)
    has_contrast = len(reasons) > 0

    if has_contrast:
        return VarianceGateDecision(
            save_id=pos.save_id,
            seed=pos.seed,
            difficulty=pos.difficulty,
            bucket=pos.bucket,
            fork_t=pos.fork_t,
            expand=True,
            action="expand_k",
            reason="+".join(reasons),
            outcome_flip=outcome_flip,
            official_non_time_flip=official_non_time_flip,
            saved_capital_flip=saved_capital_flip,
            survival_delta=survival_delta,
            sci_solvency_delta=sci_solvency_delta,
            sci_delta=round(sci_delta, 2),
            bankrupt_turns_delta=bankr_delta,
            score_delta=score_delta,
            plan0_score=round(s0, 4),
            plan1_score=round(s1, 4),
            step_earlier_candidates=(),
            replacement_recommendation="",
        )

    # Zero meaningful contrast: DO NOT expand to K=4..8!
    earlier = tuple(
        pos.fork_t - off
        for off in cfg.step_earlier_offsets
        if (pos.fork_t - off) >= int(cfg.min_fork_turn)
    )
    if both_lost and earlier:
        rec = f"step_earlier({','.join(f'T{t}' for t in earlier)})"
        stop_reason = f"unrecoverable_both_lost_zero_contrast(score_delta={score_delta:.3f})"
    elif both_lost:
        rec = "replace_with_winnable_prince_king"
        stop_reason = f"unrecoverable_both_lost_too_early_to_step_back(fork_t={pos.fork_t})"
    else:
        # Both won identically with zero contrast -> no extra sims needed either
        rec = "skip_already_solved_no_contrast"
        stop_reason = f"both_won_identical_zero_contrast(score_delta={score_delta:.3f})"

    return VarianceGateDecision(
        save_id=pos.save_id,
        seed=pos.seed,
        difficulty=pos.difficulty,
        bucket=pos.bucket,
        fork_t=pos.fork_t,
        expand=False,
        action="stop_unrecoverable",
        reason=stop_reason,
        outcome_flip=outcome_flip,
        official_non_time_flip=official_non_time_flip,
        saved_capital_flip=saved_capital_flip,
        survival_delta=survival_delta,
        sci_solvency_delta=sci_solvency_delta,
        sci_delta=round(sci_delta, 2),
        bankrupt_turns_delta=bankr_delta,
        score_delta=score_delta,
        plan0_score=round(s0, 4),
        plan1_score=round(s1, 4),
        step_earlier_candidates=earlier,
        replacement_recommendation=rec,
    )


# ============================================================================
# 3. High-Contrast Pair Harvesting & Exact `fc_real_bnw_rl.py` `.npz` Packaging
# ============================================================================
@dataclasses.dataclass(frozen=True)
class ContrastivePlanPair:
    save_id: str
    group_id: int
    seed: int
    difficulty: str
    fork_t: int
    winner: PlanRolloutOutcome
    loser: PlanRolloutOutcome
    winner_score: float
    loser_score: float
    score_margin: float
    outcome_flipped: bool
    official_non_time_flipped: bool

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "save_id": self.save_id,
            "group_id": self.group_id,
            "seed": self.seed,
            "difficulty": self.difficulty,
            "fork_t": self.fork_t,
            "winner_plan": self.winner.plan_name,
            "loser_plan": self.loser.plan_name,
            "winner_score": round(self.winner_score, 4),
            "loser_score": round(self.loser_score, 4),
            "score_margin": round(self.score_margin, 4),
            "winner_outcome": encode_official_outcome(self.winner),
            "loser_outcome": encode_official_outcome(self.loser),
            "outcome_flipped": self.outcome_flipped,
            "official_non_time_flipped": self.official_non_time_flipped,
        }


def harvest_contrastive_pairs(
    positions_by_id: Mapping[str, StartingPosition],
    outcomes_by_save: Mapping[str, Sequence[PlanRolloutOutcome]],
    *,
    min_score_margin: float = 0.15,
    max_pairs_per_save: int = 3,
) -> Tuple[List[ContrastivePlanPair], Dict[str, int]]:
    """Harvest verified (`cp_leak == 0`) high-contrast `(winner_plan, loser_plan)` pairs."""
    pairs: List[ContrastivePlanPair] = []
    disqualified_leaks = 0
    saves_with_pairs = 0
    saves_with_outcome_flip = 0

    for save_id in sorted(outcomes_by_save.keys()):
        pos = positions_by_id[save_id]
        raw_outs = list(outcomes_by_save[save_id])
        clean_outs: List[PlanRolloutOutcome] = []
        for o in raw_outs:
            if not o.is_clean_fow:
                disqualified_leaks += 1
                continue
            clean_outs.append(o)
        if len(clean_outs) < 2:
            continue

        scored = sorted(
            [(compute_plan_outcome_score(o), o) for o in clean_outs],
            key=lambda x: (-x[0], x[1].plan_id),
        )
        save_pairs: List[ContrastivePlanPair] = []
        # Pair top trajectories against bottom trajectories with margin > min_score_margin
        for i in range(len(scored)):
            for j in range(len(scored) - 1, i, -1):
                w_sc, w_out = scored[i]
                l_sc, l_out = scored[j]
                margin = w_sc - l_sc
                if margin <= float(min_score_margin):
                    continue
                save_pairs.append(
                    ContrastivePlanPair(
                        save_id=save_id,
                        group_id=pos.group_id,
                        seed=pos.seed,
                        difficulty=pos.difficulty,
                        fork_t=pos.fork_t,
                        winner=w_out,
                        loser=l_out,
                        winner_score=w_sc,
                        loser_score=l_sc,
                        score_margin=margin,
                        outcome_flipped=(encode_official_outcome(w_out) != encode_official_outcome(l_out)),
                        official_non_time_flipped=(
                            w_out.is_official_non_time_win != l_out.is_official_non_time_win
                        ),
                    )
                )
        # Prioritize Official Non-Time flips, then outcome flips, then largest score margin
        save_pairs.sort(
            key=lambda p: (
                -int(p.official_non_time_flipped),
                -int(p.outcome_flipped),
                -p.score_margin,
                p.winner.plan_id,
                p.loser.plan_id,
            )
        )
        kept = save_pairs[: max(1, int(max_pairs_per_save))]
        if kept:
            saves_with_pairs += 1
            if any(p.outcome_flipped for p in kept):
                saves_with_outcome_flip += 1
            pairs.extend(kept)

    stats = {
        "n_pairs": len(pairs),
        "saves_with_pairs": saves_with_pairs,
        "saves_with_outcome_flip": saves_with_outcome_flip,
        "disqualified_leak_trajectories": disqualified_leaks,
    }
    return pairs, stats


def make_synthetic_decision_record(
    *,
    rng: np.random.Generator,
    seed: int,
    turn: int,
    sub_id: int,
    ret: float,
    diff_id: int,
    k_cands: int = 4,
    chosen_idx: int = 0,
) -> Dict[str, Any]:
    """Build one schema-exact PureCivFormer decision record (for dry-run & unit tests)."""
    k = max(2, min(bm.MAX_CANDS, int(k_cands)))
    ch = max(0, min(k - 1, int(chosen_idx)))
    w_mask = np.zeros((bm.L_WORLD,), dtype=np.bool_)
    w_mask[:8] = True
    w_dict = {
        "world_feat": rng.normal(0.0, 0.25, size=(bm.L_WORLD, bm.D_WORLD_IN)).astype(np.float16),
        "world_type": np.arange(bm.L_WORLD, dtype=np.uint8) % 6,
        "world_mask": w_mask,
        "world_hex_qr": rng.integers(-10, 11, size=(bm.L_WORLD, 2), dtype=np.int16),
        "world_rel_packed": np.zeros((bm._REL_PACKED_BYTES,), dtype=np.uint8),
        "mem_prev": np.zeros((bm.D_MEM,), dtype=np.float16),
        "map_w": 66,
    }
    return {
        "w": w_dict,
        "sub_id": int(sub_id),
        "turn": int(turn),
        "seed": int(seed),
        "diff_id": int(diff_id),
        "act_feat": rng.normal(0.0, 0.25, size=(bm.D_ACT_IN,)).astype(np.float16),
        "act_qr": np.array([0, 0], dtype=np.int16),
        "k": k,
        "cand_verb": np.arange(k, dtype=np.uint8) % 64,
        "cand_ptr": np.full((k,), -1, dtype=np.int8),
        "cand_rel_qr": np.zeros((k, 2), dtype=np.int16),
        "cand_feat": rng.normal(0.0, 0.25, size=(k, bm.D_CAND_IN)).astype(np.float16),
        "chosen_idx": ch,
        "old_logp": float(-math.log(k)),
        "ret": float(max(-1.25, min(1.25, ret))),
    }


def _extract_trajectory_decisions(
    outcome: PlanRolloutOutcome,
    *,
    gamma_turn: float,
    unit_keep_prob: float,
    micro_keep_prob: float,
    rng: np.random.Generator,
) -> List[Dict[str, Any]]:
    """Extract PureCivFormer decision records from a verified trajectory."""
    if not outcome.is_clean_fow:
        raise FoWIntegrityError(
            f"Refusing to distill leaky trajectory {outcome.save_id}/{outcome.plan_name}: "
            f"cp_leak={outcome.cp_leak}, fow_violations={outcome.fow_violations}"
        )
    if outcome.mock_decisions is not None:
        return [dict(r) for r in outcome.mock_decisions]

    if outcome.fct1_path and outcome.summary_csv and Path(outcome.fct1_path).is_file():
        ev_p = Path(outcome.events_csv) if outcome.events_csv else Path("/nonexistent_events.csv")
        G_by_turn, _meta = bnw_rl.compute_turn_returns_from_game(
            Path(outcome.summary_csv),
            ev_p,
            Path(outcome.fct1_path),
            gamma_turn=gamma_turn,
            reward_mode="non_time_v2",
        )
        return bnw_rl.parse_fct1_with_returns(
            Path(outcome.fct1_path),
            G_by_turn,
            seed=outcome.seed,
            unit_order_keep_prob=unit_keep_prob,
            micro_keep_prob=micro_keep_prob,
            rng=rng,
        )
    return []


def package_plan_pairs_to_rl_npz(
    pairs: Sequence[ContrastivePlanPair],
    out_path: Path,
    *,
    max_cands: int = 64,
    gamma_turn: float = 0.996,
    unit_keep_prob: float = 0.22,
    micro_keep_prob: float = 0.14,
    max_samples: int = 140_000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Package winning vs losing FoW plan trajectories into exact `fc_real_bnw_rl.py train` `.npz`.

    Produces all 21 base arrays expected by `scripts/fc_real_bnw_rl.py train` PLUS:
      - `cf_score` (`float32`): continuous lexicographic outcome score
      - `cf_group_id` (`int64`): `(save_group_id * 32 + sub_id)` so winner & loser decisions
        from the SAME save and subsystem are ranked contiguously under `_grouped_randperm`
      - `official_outcome` (`int32`): `2=NonTimeWin, 1=TimeWin, 0=SurvivedLoss, -1=Eliminated`
      - `decision_id` (`int64`): unique per-sample decision ID for `count_unique_decisions`
      - `save_turn` (`int16`): fork turn of the originating save
      - `plan_id` (`int16`): plan proposal index
    """
    rng = np.random.default_rng(int(seed))
    # Deduplicate (save_id, plan_id) trajectories while preserving every pair's contrastive coverage
    seen_traj: Dict[Tuple[str, int], Tuple[PlanRolloutOutcome, ContrastivePlanPair, float]] = {}
    for pr in pairs:
        if not (pr.winner.is_clean_fow and pr.loser.is_clean_fow):
            raise FoWIntegrityError(f"Leaky trajectory inside harvested pair for {pr.save_id}")
        w_key = (pr.save_id, pr.winner.plan_id)
        l_key = (pr.save_id, pr.loser.plan_id)
        if w_key not in seen_traj:
            seen_traj[w_key] = (pr.winner, pr, pr.winner_score)
        if l_key not in seen_traj:
            seen_traj[l_key] = (pr.loser, pr, pr.loser_score)

    samples: List[Dict[str, Any]] = []
    next_decision_id = 1
    for (_sid, _pid), (out_obj, pr, cf_sc) in sorted(seen_traj.items()):
        recs = _extract_trajectory_decisions(
            out_obj,
            gamma_turn=gamma_turn,
            unit_keep_prob=unit_keep_prob,
            micro_keep_prob=micro_keep_prob,
            rng=rng,
        )
        did = DIFFICULTY_TO_ID.get(out_obj.difficulty, 0)
        off_code = encode_official_outcome(out_obj)
        for rec in recs:
            rec_copy = dict(rec)
            rec_copy["diff_id"] = did
            rec_copy["cf_score"] = float(cf_sc)
            rec_copy["cf_group_id"] = int(pr.group_id) * 32 + int(rec_copy["sub_id"])
            rec_copy["official_outcome"] = int(off_code)
            rec_copy["decision_id"] = int(next_decision_id)
            rec_copy["save_turn"] = int(pr.fork_t)
            rec_copy["plan_id"] = int(out_obj.plan_id)
            next_decision_id += 1
            samples.append(rec_copy)

    if max_samples > 0 and len(samples) > max_samples:
        idx = rng.choice(len(samples), size=max_samples, replace=False)
        samples = [samples[int(i)] for i in sorted(idx.tolist())]

    N = len(samples)
    K = max(2, min(int(max_cands), max((int(s["k"]) for s in samples), default=2)))

    wf = np.zeros((N, bm.L_WORLD, bm.D_WORLD_IN), dtype=np.float16)
    wt = np.zeros((N, bm.L_WORLD), dtype=np.uint8)
    wm = np.zeros((N, bm.L_WORLD), dtype=np.bool_)
    wqr = np.zeros((N, bm.L_WORLD, 2), dtype=np.int16)
    wrel_p = np.zeros((N, bm._REL_PACKED_BYTES), dtype=np.uint8)
    mp = np.zeros((N, bm.D_MEM), dtype=np.float16)
    af = np.zeros((N, bm.D_ACT_IN), dtype=np.float16)
    aqr = np.zeros((N, 2), dtype=np.int16)
    sid = np.zeros((N,), dtype=np.uint8)
    cf = np.zeros((N, K, bm.D_CAND_IN), dtype=np.float16)
    cv = np.zeros((N, K), dtype=np.uint8)
    cp = np.full((N, K), -1, dtype=np.int8)
    cr = np.zeros((N, K, 2), dtype=np.int16)
    cm = np.zeros((N, K), dtype=np.bool_)
    chosen = np.zeros((N,), dtype=np.int16)
    old_lp = np.zeros((N,), dtype=np.float32)
    ret = np.zeros((N,), dtype=np.float32)
    map_w = np.zeros((N,), dtype=np.int16)
    seeds = np.zeros((N,), dtype=np.int32)
    turns = np.zeros((N,), dtype=np.int16)
    diff_ids = np.zeros((N,), dtype=np.uint8)

    cf_score = np.zeros((N,), dtype=np.float32)
    cf_group_id = np.zeros((N,), dtype=np.int64)
    official_outcome = np.zeros((N,), dtype=np.int32)
    decision_id = np.zeros((N,), dtype=np.int64)
    save_turn = np.zeros((N,), dtype=np.int16)
    plan_id = np.zeros((N,), dtype=np.int16)

    sub_counts: Dict[int, int] = {i: 0 for i in range(bm.N_SUBSYSTEMS)}
    for i, s in enumerate(samples):
        w = s["w"]
        wf[i] = w["world_feat"]
        wt[i] = w["world_type"]
        wm[i] = w["world_mask"]
        wqr[i] = w["world_hex_qr"]
        wrel_p[i] = w["world_rel_packed"]
        mp[i] = w["mem_prev"]
        af[i] = s["act_feat"]
        aqr[i] = s["act_qr"]
        sid[i] = int(s["sub_id"])
        sub_counts[int(s["sub_id"])] += 1
        k = min(K, int(s["k"]))
        cf[i, :k] = s["cand_feat"][:k]
        cv[i, :k] = s["cand_verb"][:k]
        cp[i, :k] = s["cand_ptr"][:k]
        cr[i, :k] = s["cand_rel_qr"][:k]
        cm[i, :k] = True
        chosen[i] = min(k - 1, int(s["chosen_idx"]))
        old_lp[i] = float(s["old_logp"])
        ret[i] = float(s["ret"])
        map_w[i] = int(w["map_w"])
        seeds[i] = int(s["seed"])
        turns[i] = int(s["turn"])
        diff_ids[i] = int(s["diff_id"])
        cf_score[i] = float(s["cf_score"])
        cf_group_id[i] = int(s["cf_group_id"])
        official_outcome[i] = int(s["official_outcome"])
        decision_id[i] = int(s["decision_id"])
        save_turn[i] = int(s["save_turn"])
        plan_id[i] = int(s["plan_id"])

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        world_feat=wf,
        world_type=wt,
        world_mask=wm,
        world_hex_qr=wqr,
        world_rel_packed=wrel_p,
        mem_prev=mp,
        act_feat=af,
        act_qr=aqr,
        sub_id=sid,
        cand_feat=cf,
        cand_verb=cv,
        cand_ptr=cp,
        cand_rel_qr=cr,
        cand_mask=cm,
        chosen_idx=chosen,
        old_logp=old_lp,
        returns=ret,
        map_w=map_w,
        seed=seeds,
        turn=turns,
        diff_id=diff_ids,
        cf_score=cf_score,
        cf_group_id=cf_group_id,
        official_outcome=official_outcome,
        decision_id=decision_id,
        save_turn=save_turn,
        plan_id=plan_id,
    )

    flip_stats = bnw_rl.compute_outcome_flip_stats(cf_group_id, official_outcome) if N > 0 else {
        "fraction_groups_with_outcome_flip": 0.0,
        "flipped_groups": 0,
        "eligible_groups": 0,
        "total_groups": 0,
    }
    return {
        "path": str(out_path),
        "n_samples": N,
        "unique_decisions": int(np.unique(decision_id).size) if N > 0 else 0,
        "max_k": K,
        "n_trajectories": len(seen_traj),
        "n_pairs": len(pairs),
        "cp_leak_verified_zero": True,
        "fraction_groups_with_outcome_flip": round(float(flip_stats["fraction_groups_with_outcome_flip"]), 4),
        "outcome_flip_stats": flip_stats,
        "mean_cf_score": round(float(cf_score.mean()), 4) if N > 0 else 0.0,
        "std_cf_score": round(float(cf_score.std()), 4) if N > 0 else 0.0,
        "sub_counts": sub_counts,
        "size_mb": round(out_path.stat().st_size / (1024.0 * 1024.0), 3),
    }


# ============================================================================
# 4. Strict Equal-Budget Accounting (`BudgetLedger` & `EqualBudgetEnforcer`)
# ============================================================================
@dataclasses.dataclass(frozen=True)
class BudgetRates:
    """Explicit unit pricing for GCP Spot CPU VMs and 1xA100 GPU learner."""

    cpu_spot_vm_usd_per_hr: float = 0.50  # n2d-highcpu-128 Spot
    gpu_a100_usd_per_hr: float = 1.20     # a2-highgpu-1g Spot


@dataclasses.dataclass(frozen=True)
class EqualBudgetCap:
    """Identical compute ceiling enforced on BOTH Arm 1 and Arm 2."""

    max_arm_usd: float = 2.50
    max_arm_cpu_vm_minutes: float = 240.0
    max_arm_gpu_minutes: float = 20.0
    max_wave_total_usd: float = 12.0  # Strictly inside remaining $150 GCP cap

    def validate(self) -> None:
        if self.max_arm_usd <= 0.0 or self.max_arm_cpu_vm_minutes <= 0.0 or self.max_arm_gpu_minutes <= 0.0:
            raise ValueError(f"All budget caps must be > 0: {self}")
        if self.max_wave_total_usd < 2.0 * self.max_arm_usd:
            raise ValueError(
                f"max_wave_total_usd ({self.max_wave_total_usd}) must cover at least 2 arms "
                f"({2.0 * self.max_arm_usd})"
            )


@dataclasses.dataclass
class BudgetLineItem:
    category: str  # "cpu_rollout" | "search_cpu" | "gpu_train" | "eval_cpu"
    label: str
    vm_minutes: float
    usd: float
    n_games: int = 0
    control_cache_hits: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category,
            "label": self.label,
            "vm_minutes": round(float(self.vm_minutes), 4),
            "usd": round(float(self.usd), 6),
            "n_games": int(self.n_games),
            "control_cache_hits": int(self.control_cache_hits),
        }


class ArmBudgetLedger:
    """Strict per-arm compute ledger charging CPU rollouts + search CPU + GPU inside one cap."""

    def __init__(
        self,
        arm_name: str,
        cap: EqualBudgetCap,
        rates: BudgetRates = BudgetRates(),
    ) -> None:
        cap.validate()
        self.arm_name = str(arm_name)
        self.cap = cap
        self.rates = rates
        self.items: List[BudgetLineItem] = []

    def _sum_cat(self, cat: str, attr: str) -> float:
        return sum(float(getattr(x, attr)) for x in self.items if x.category == cat)

    @property
    def cpu_rollout_vm_minutes(self) -> float:
        return self._sum_cat("cpu_rollout", "vm_minutes")

    @property
    def cpu_rollout_usd(self) -> float:
        return self._sum_cat("cpu_rollout", "usd")

    @property
    def search_cpu_vm_minutes(self) -> float:
        return self._sum_cat("search_cpu", "vm_minutes")

    @property
    def search_cpu_usd(self) -> float:
        return self._sum_cat("search_cpu", "usd")

    @property
    def gpu_train_minutes(self) -> float:
        return self._sum_cat("gpu_train", "vm_minutes")

    @property
    def gpu_train_usd(self) -> float:
        return self._sum_cat("gpu_train", "usd")

    @property
    def eval_cpu_vm_minutes(self) -> float:
        return self._sum_cat("eval_cpu", "vm_minutes")

    @property
    def eval_cpu_usd(self) -> float:
        return self._sum_cat("eval_cpu", "usd")

    @property
    def total_train_cpu_vm_minutes(self) -> float:
        """Total CPU VM-minutes charged to training budget (rollout + search)."""
        return self.cpu_rollout_vm_minutes + self.search_cpu_vm_minutes

    @property
    def total_train_usd(self) -> float:
        """Total USD charged to the arm's equal-budget training cap (rollout + search + GPU)."""
        return self.cpu_rollout_usd + self.search_cpu_usd + self.gpu_train_usd

    @property
    def remaining_train_usd(self) -> float:
        return max(0.0, self.cap.max_arm_usd - self.total_train_usd)

    @property
    def remaining_train_cpu_vm_minutes(self) -> float:
        return max(0.0, self.cap.max_arm_cpu_vm_minutes - self.total_train_cpu_vm_minutes)

    @property
    def remaining_gpu_minutes(self) -> float:
        return max(0.0, self.cap.max_arm_gpu_minutes - self.gpu_train_minutes)

    def estimate_usd(self, category: str, vm_minutes: float) -> float:
        rate = self.rates.gpu_a100_usd_per_hr if category == "gpu_train" else self.rates.cpu_spot_vm_usd_per_hr
        return float(vm_minutes) * (float(rate) / 60.0)

    def can_afford(self, category: str, vm_minutes: float, *, usd_override: Optional[float] = None) -> bool:
        if vm_minutes < 0.0:
            return False
        usd = self.estimate_usd(category, vm_minutes) if usd_override is None else float(usd_override)
        if category == "eval_cpu":
            return True
        if self.total_train_usd + usd > self.cap.max_arm_usd + 1e-9:
            return False
        if category in ("cpu_rollout", "search_cpu"):
            if self.total_train_cpu_vm_minutes + vm_minutes > self.cap.max_arm_cpu_vm_minutes + 1e-9:
                return False
        elif category == "gpu_train":
            if self.gpu_train_minutes + vm_minutes > self.cap.max_arm_gpu_minutes + 1e-9:
                return False
        return True

    def charge(
        self,
        category: str,
        label: str,
        vm_minutes: float,
        *,
        usd_override: Optional[float] = None,
        n_games: int = 0,
        control_cache_hits: int = 0,
    ) -> BudgetLineItem:
        if category not in ("cpu_rollout", "search_cpu", "gpu_train", "eval_cpu"):
            raise ValueError(f"Invalid budget category: {category!r}")
        if vm_minutes < 0.0:
            raise ValueError(f"vm_minutes must be >= 0, got {vm_minutes}")
        usd = self.estimate_usd(category, vm_minutes) if usd_override is None else float(usd_override)
        if not self.can_afford(category, vm_minutes, usd_override=usd):
            raise BudgetExceededError(
                f"Arm {self.arm_name!r} exceeded equal-budget cap on {category}/{label}: "
                f"proposed +${usd:.4f} (+{vm_minutes:.2f}m) -> "
                f"train_usd=${self.total_train_usd + usd:.4f}/${self.cap.max_arm_usd:.4f}, "
                f"cpu_vm_min={self.total_train_cpu_vm_minutes + (vm_minutes if category != 'gpu_train' else 0.0):.2f}/"
                f"{self.cap.max_arm_cpu_vm_minutes:.2f}, "
                f"gpu_min={self.gpu_train_minutes + (vm_minutes if category == 'gpu_train' else 0.0):.2f}/"
                f"{self.cap.max_arm_gpu_minutes:.2f}"
            )
        item = BudgetLineItem(
            category=category,
            label=str(label),
            vm_minutes=float(vm_minutes),
            usd=float(usd),
            n_games=int(n_games),
            control_cache_hits=int(control_cache_hits),
        )
        self.items.append(item)
        return item

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arm_name": self.arm_name,
            "cap": dataclasses.asdict(self.cap),
            "rates": dataclasses.asdict(self.rates),
            "cpu_rollout_vm_minutes": round(self.cpu_rollout_vm_minutes, 4),
            "cpu_rollout_usd": round(self.cpu_rollout_usd, 6),
            "search_cpu_vm_minutes": round(self.search_cpu_vm_minutes, 4),
            "search_cpu_usd": round(self.search_cpu_usd, 6),
            "gpu_train_minutes": round(self.gpu_train_minutes, 4),
            "gpu_train_usd": round(self.gpu_train_usd, 6),
            "total_train_cpu_vm_minutes": round(self.total_train_cpu_vm_minutes, 4),
            "total_train_usd": round(self.total_train_usd, 6),
            "cap_utilization_usd_pct": round(100.0 * self.total_train_usd / self.cap.max_arm_usd, 2),
            "eval_cpu_vm_minutes": round(self.eval_cpu_vm_minutes, 4),
            "eval_cpu_usd": round(self.eval_cpu_usd, 6),
            "total_games_simulated": sum(x.n_games for x in self.items),
            "control_cache_hits": sum(x.control_cache_hits for x in self.items),
            "line_items": [x.to_dict() for x in self.items],
        }


def verify_equal_budget_parity(
    arm1: ArmBudgetLedger,
    arm2: ArmBudgetLedger,
    *,
    extra_wave_usd: float = 0.0,
) -> Dict[str, Any]:
    """Audit that Arm 1 and Arm 2 operate under identical caps and Arm 2's search is fully charged."""
    reasons: List[str] = []
    if arm1.cap != arm2.cap:
        reasons.append(f"mismatched_caps: arm1={arm1.cap} vs arm2={arm2.cap}")
    if arm1.total_train_usd > arm1.cap.max_arm_usd + 1e-9:
        reasons.append(f"arm1_exceeded_usd_cap:{arm1.total_train_usd:.4f}>{arm1.cap.max_arm_usd:.4f}")
    if arm2.total_train_usd > arm2.cap.max_arm_usd + 1e-9:
        reasons.append(f"arm2_exceeded_usd_cap:{arm2.total_train_usd:.4f}>{arm2.cap.max_arm_usd:.4f}")
    if arm1.total_train_cpu_vm_minutes > arm1.cap.max_arm_cpu_vm_minutes + 1e-9:
        reasons.append("arm1_exceeded_cpu_vm_min_cap")
    if arm2.total_train_cpu_vm_minutes > arm2.cap.max_arm_cpu_vm_minutes + 1e-9:
        reasons.append("arm2_exceeded_cpu_vm_min_cap")
    if arm1.gpu_train_minutes > arm1.cap.max_arm_gpu_minutes + 1e-9:
        reasons.append("arm1_exceeded_gpu_min_cap")
    if arm2.gpu_train_minutes > arm2.cap.max_arm_gpu_minutes + 1e-9:
        reasons.append("arm2_exceeded_gpu_min_cap")

    # Verify Arm 2 search cost is strictly accounted inside Arm 2's total_train_usd
    expected_arm2_total = arm2.cpu_rollout_usd + arm2.search_cpu_usd + arm2.gpu_train_usd
    search_accounted = abs(arm2.total_train_usd - expected_arm2_total) < 1e-9
    if not search_accounted:
        reasons.append("arm2_search_cost_accounting_mismatch")

    wave_total_usd = (
        arm1.total_train_usd
        + arm2.total_train_usd
        + arm1.eval_cpu_usd
        + arm2.eval_cpu_usd
        + float(extra_wave_usd)
    )
    if wave_total_usd > arm1.cap.max_wave_total_usd + 1e-9:
        reasons.append(
            f"wave_total_usd_exceeded:{wave_total_usd:.4f}>{arm1.cap.max_wave_total_usd:.4f}"
        )

    return {
        "equal_budget_verified": len(reasons) == 0,
        "reasons": reasons,
        "shared_arm_usd_cap": arm1.cap.max_arm_usd,
        "shared_arm_cpu_vm_min_cap": arm1.cap.max_arm_cpu_vm_minutes,
        "shared_arm_gpu_min_cap": arm1.cap.max_arm_gpu_minutes,
        "arm1_train_usd": round(arm1.total_train_usd, 6),
        "arm2_train_usd": round(arm2.total_train_usd, 6),
        "arm2_search_cpu_usd_included": round(arm2.search_cpu_usd, 6),
        "arm2_advantage_usd": round(arm2.total_train_usd - arm1.total_train_usd, 6),
        "wave_total_usd": round(wave_total_usd, 6),
        "max_wave_total_usd": arm1.cap.max_wave_total_usd,
    }


# ============================================================================
# 5. Exact Command Builders (Training, Async Pipeline, Fresh Turn-0 Eval, Replication)
# ============================================================================
def build_arm1_train_cmd(
    *,
    init_cvfc: str,
    rl_batch: str,
    out_cvfc: str,
    metrics_json: str,
    metrics_jsonl: str,
    seed: int,
    preserve_bank: str = "",
    preserve_coef: float = 0.50,
    ema_kl_coef: float = 0.15,
    epochs: int = 4,
    lr: float = 2e-5,
    target_kl: float = 0.02,
    kl_min: float = 0.02,
    kl_max: float = 1.0,
    run_id: str = "",
) -> List[str]:
    """Exact `scripts/fc_real_bnw_rl.py train` command for Arm 1 (`baseline_recipe`)."""
    cmd = [
        "python3",
        "scripts/fc_real_bnw_rl.py",
        "train",
        "--init-cvfc", str(init_cvfc),
        "--ref-cvfc", str(init_cvfc),
        "--rl-batch", str(rl_batch),
        "--loss", "ppo",
        "--crn-grpo",
        "--use-behavior-logp",
        "--cf-rank-coef", "0.0",
        "--ema-kl-coef", f"{ema_kl_coef:.4f}",
        "--adaptive-kl",
        "--target-kl", f"{target_kl:.4f}",
        "--kl-min", f"{kl_min:.4f}",
        "--kl-max", f"{kl_max:.4f}",
        "--epochs", str(int(epochs)),
        "--lr", f"{lr:.6g}",
        "--seed", str(int(seed)),
        "--out-cvfc", str(out_cvfc),
        "--metrics-json", str(metrics_json),
        "--metrics-jsonl", str(metrics_jsonl),
    ]
    if preserve_bank:
        cmd.extend(["--preserve-bank", str(preserve_bank), "--preserve-coef", f"{preserve_coef:.4f}"])
    if run_id:
        cmd.extend(["--run-id", str(run_id)])
    return cmd


def build_arm2_train_cmd(
    *,
    init_cvfc: str,
    rl_batch: str,
    out_cvfc: str,
    metrics_json: str,
    metrics_jsonl: str,
    seed: int,
    cf_rank_coef: float = 0.35,
    cf_rank_temp: float = 0.25,
    cf_rank_margin: float = 0.15,
    preserve_bank: str = "",
    preserve_coef: float = 0.50,
    ema_kl_coef: float = 0.15,
    epochs: int = 4,
    lr: float = 2e-5,
    target_kl: float = 0.02,
    kl_min: float = 0.02,
    kl_max: float = 1.0,
    run_id: str = "",
) -> List[str]:
    """Exact `scripts/fc_real_bnw_rl.py train` command for Arm 2 (`fow_plan_search`)."""
    if float(cf_rank_coef) <= 0.0:
        raise ValueError(f"Arm 2 requires --cf-rank-coef > 0, got {cf_rank_coef}")
    cmd = [
        "python3",
        "scripts/fc_real_bnw_rl.py",
        "train",
        "--init-cvfc", str(init_cvfc),
        "--ref-cvfc", str(init_cvfc),
        "--rl-batch", str(rl_batch),
        "--loss", "ppo",
        "--crn-grpo",
        "--use-behavior-logp",
        "--cf-rank-coef", f"{cf_rank_coef:.4f}",
        "--cf-rank-temp", f"{cf_rank_temp:.4f}",
        "--cf-rank-margin", f"{cf_rank_margin:.4f}",
        "--ema-kl-coef", f"{ema_kl_coef:.4f}",
        "--adaptive-kl",
        "--target-kl", f"{target_kl:.4f}",
        "--kl-min", f"{kl_min:.4f}",
        "--kl-max", f"{kl_max:.4f}",
        "--epochs", str(int(epochs)),
        "--lr", f"{lr:.6g}",
        "--seed", str(int(seed)),
        "--out-cvfc", str(out_cvfc),
        "--metrics-json", str(metrics_json),
        "--metrics-jsonl", str(metrics_jsonl),
    ]
    if preserve_bank:
        cmd.extend(["--preserve-bank", str(preserve_bank), "--preserve-coef", f"{preserve_coef:.4f}"])
    if run_id:
        cmd.extend(["--run-id", str(run_id)])
    return cmd


def build_fresh_turn0_eval_cmd(
    *,
    checkpoint: str,
    champion: str,
    tag: str,
    out_dir: str,
    binary: str = DEFAULT_BINARY,
    difficulties: str = "prince,king,emperor,deity",
    maps: str = "Pangaea.lua,Continents.lua,Archipelago.lua",
    seed_start: int = FRESH_EVAL_SEED_START,
    n_seeds: int = FRESH_EVAL_SEED_COUNT,
    turns: int = 360,
    vms: int = 3,
    fleet_offset: int = 0,
) -> List[str]:
    """Exact unassisted Turn-0 evaluation command (`temp=0.0`, zero search) via `fc_eval_fleet.py`."""
    eval_seeds = range(int(seed_start), int(seed_start) + int(n_seeds))
    overlap_sealed = set(eval_seeds) & SEALED_DEITY_SEEDS
    if overlap_sealed:
        raise SeedHygieneError(
            f"Fresh eval seeds overlap sealed 900k benchmark: {sorted(overlap_sealed)[:5]}"
        )
    return [
        "python3",
        "scripts/fc_eval_fleet.py",
        "--mode", "fishtest",
        "--checkpoint", str(checkpoint),
        "--champion", str(champion),
        "--tag", str(tag),
        "--difficulties", str(difficulties),
        "--maps", str(maps),
        "--seed-start", str(int(seed_start)),
        "--n-seeds", str(int(n_seeds)),
        "--turns", str(int(turns)),
        "--temp", "0.0",
        "--feat-schema", "2",
        "--vms", str(int(vms)),
        "--fleet-offset", str(int(fleet_offset)),
        "--binary", str(binary),
        "--gate-metric", "non_time_win",
        "--strict-zero-leak",
        "--out-dir", str(out_dir),
    ]


def build_unconditional_vm_stop_cmd() -> str:
    """Safe cleanup hook stopping all Spot CPU fleet VMs + GPU learner to enforce $0/hr."""
    proj_flag = f"--project={fleet.GCP_PROJECT}"
    stop_cmds = [
        f"gcloud compute instances stop {name} --zone={zone} {proj_flag} --quiet 2>/dev/null || true"
        for name, zone in fleet.DEFAULT_FLEET
    ]
    stop_cmds.append(
        f"gcloud compute instances stop civ5-rl-learner --zone=us-central1-a {proj_flag} --quiet 2>/dev/null || true"
    )
    return " ; ".join(stop_cmds)


def build_async_pipeline_jobs(
    *,
    arm1_name: str,
    arm1_train_cmd: Sequence[str],
    arm1_eval_cmd: Sequence[str],
    arm2_name: str,
    arm2_train_cmd: Sequence[str],
    arm2_eval_cmd: Sequence[str],
) -> List[async_pipe.CandidateJob]:
    """Wire Arm 1 & Arm 2 into `fc_async_pipeline.py` so Arm 2 GPU overlaps Arm 1 CPU eval."""
    return [
        async_pipe.CandidateJob(
            name=arm1_name,
            train_cmd=list(arm1_train_cmd),
            eval_cmd=list(arm1_eval_cmd),
        ),
        async_pipe.CandidateJob(
            name=arm2_name,
            train_cmd=list(arm2_train_cmd),
            eval_cmd=list(arm2_eval_cmd),
        ),
    ]


# ============================================================================
# 6. Paired Fresh Turn-0 Evaluator (`n01` vs `n10`, Non-Time/Time/Cutoff, Replication)
# ============================================================================
def _classify_eval_row(row: Mapping[str, Any]) -> Tuple[bool, bool, bool]:
    """Return `(is_official_non_time_win, is_official_time_win, is_unfinished_cutoff)`."""
    vtype = str(row.get("victory_type", "")).strip().upper()
    official_ended = bool(row.get("official_ended", vtype not in ("", "NONE", "CUTOFF")))
    off_win = bool(row.get("official_win", False))
    non_time_win = bool(row.get("non_time_win", off_win and official_ended and vtype not in ("TIME", "NONE", "CUTOFF", "")))
    time_win = bool(off_win and official_ended and not non_time_win)
    unfinished = bool((not official_ended) or vtype in ("", "NONE", "CUTOFF"))
    return non_time_win, time_win, unfinished


def analyze_paired_turn0_eval(
    challenger_rows: Sequence[Mapping[str, Any]],
    champion_rows: Sequence[Mapping[str, Any]],
    *,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Compare unassisted Turn-0 challenger vs frozen Arm D on identical fresh maps.

    Strictly counts:
      - `n01` (fresh-map wins gained over Arm D) vs `n10` (wins lost vs Arm D)
      - Separated by `official_non_time_wins`, `official_time_wins`, and `unfinished_t360`
      - Per-difficulty exact McNemar p-values + Holm-Bonferroni adjusted p-values + Wilson 95% CI
      - Strict `cp_leak == 0` check (any leak hard-disqualifies!)
    """
    c_valid = [r for r in challenger_rows if int(r.get("rc", 0)) == 0]
    h_valid = [r for r in champion_rows if int(r.get("rc", 0)) == 0]

    total_cp_leak = sum(max(0, int(r.get("cp_leak", 0))) for r in c_valid)
    missing_audit = sum(1 for r in c_valid if int(r.get("cp_leak", -1)) < 0)
    cp_leak_zero = (len(c_valid) > 0) and (total_cp_leak == 0) and (missing_audit == 0)

    c_by_key: Dict[Tuple[str, int, int], Mapping[str, Any]] = {
        (str(r.get("difficulty", "")).lower(), int(r.get("seed", -1)), int(r.get("seat", 0))): r
        for r in c_valid
    }
    h_by_key: Dict[Tuple[str, int, int], Mapping[str, Any]] = {
        (str(r.get("difficulty", "")).lower(), int(r.get("seed", -1)), int(r.get("seat", 0))): r
        for r in h_valid
    }
    common_keys = sorted(set(c_by_key.keys()) & set(h_by_key.keys()))

    diffs = sorted({k[0] for k in common_keys})
    by_diff: Dict[str, Dict[str, Any]] = {}
    raw_p_non_time: List[float] = []
    raw_p_official: List[float] = []

    tot_nt_n01 = tot_nt_n10 = 0
    tot_off_n01 = tot_off_n10 = 0
    tot_c_nt = tot_c_time = tot_c_unfin = 0
    tot_h_nt = tot_h_time = tot_h_unfin = 0

    for diff in diffs:
        dkeys = [k for k in common_keys if k[0] == diff]
        n = len(dkeys)
        c_nt = c_time = c_unfin = 0
        h_nt = h_time = h_unfin = 0
        nt_n01 = nt_n10 = 0
        off_n01 = off_n10 = 0
        d_leak = 0

        for k in dkeys:
            cr = c_by_key[k]
            hr = h_by_key[k]
            d_leak += max(0, int(cr.get("cp_leak", 0)))
            c_is_nt, c_is_tm, c_is_uf = _classify_eval_row(cr)
            h_is_nt, h_is_tm, h_is_uf = _classify_eval_row(hr)
            c_nt += int(c_is_nt)
            c_time += int(c_is_tm)
            c_unfin += int(c_is_uf)
            h_nt += int(h_is_nt)
            h_time += int(h_is_tm)
            h_unfin += int(h_is_uf)

            if c_is_nt and not h_is_nt:
                nt_n01 += 1
            elif h_is_nt and not c_is_nt:
                nt_n10 += 1

            c_off = c_is_nt or c_is_tm
            h_off = h_is_nt or h_is_tm
            if c_off and not h_off:
                off_n01 += 1
            elif h_off and not c_off:
                off_n10 += 1

        p_nt = float(stats_ci.exact_mcnemar_pvalue(nt_n01, nt_n10))
        p_off = float(stats_ci.exact_mcnemar_pvalue(off_n01, off_n10))
        raw_p_non_time.append(p_nt)
        raw_p_official.append(p_off)

        nt_lo, nt_hi = fc_eval.wilson_ci_95(c_nt, n)
        off_lo, off_hi = fc_eval.wilson_ci_95(c_nt + c_time, n)

        by_diff[diff] = {
            "n_paired": n,
            "challenger_official_non_time_wins": c_nt,
            "challenger_official_time_wins": c_time,
            "challenger_unfinished_t360": c_unfin,
            "champion_official_non_time_wins": h_nt,
            "champion_official_time_wins": h_time,
            "champion_unfinished_t360": h_unfin,
            "non_time_n01": nt_n01,
            "non_time_n10": nt_n10,
            "non_time_net_gain": nt_n01 - nt_n10,
            "non_time_mcnemar_p": round(p_nt, 6),
            "non_time_wilson_ci95_pct": [round(100.0 * nt_lo, 2), round(100.0 * nt_hi, 2)],
            "official_n01": off_n01,
            "official_n10": off_n10,
            "official_net_gain": off_n01 - off_n10,
            "official_mcnemar_p": round(p_off, 6),
            "official_wilson_ci95_pct": [round(100.0 * off_lo, 2), round(100.0 * off_hi, 2)],
            "cp_leak": d_leak,
        }
        tot_nt_n01 += nt_n01
        tot_nt_n10 += nt_n10
        tot_off_n01 += off_n01
        tot_off_n10 += off_n10
        tot_c_nt += c_nt
        tot_c_time += c_time
        tot_c_unfin += c_unfin
        tot_h_nt += h_nt
        tot_h_time += h_time
        tot_h_unfin += h_unfin

    holm_nt = stats_ci.holm_bonferroni_adjust(raw_p_non_time) if raw_p_non_time else []
    holm_off = stats_ci.holm_bonferroni_adjust(raw_p_official) if raw_p_official else []
    for idx, diff in enumerate(diffs):
        by_diff[diff]["non_time_holm_p"] = round(float(holm_nt[idx]), 6)
        by_diff[diff]["official_holm_p"] = round(float(holm_off[idx]), 6)

    overall_p_nt = float(stats_ci.exact_mcnemar_pvalue(tot_nt_n01, tot_nt_n10))
    overall_p_off = float(stats_ci.exact_mcnemar_pvalue(tot_off_n01, tot_off_n10))
    holm_passed = (
        any(p <= alpha for p in holm_nt)
        or (overall_p_nt <= alpha and (tot_nt_n01 > tot_nt_n10))
    )
    net_nt_gain = tot_nt_n01 - tot_nt_n10
    net_off_gain = tot_off_n01 - tot_off_n10

    passed_single_seed = bool(
        cp_leak_zero
        and len(common_keys) > 0
        and net_nt_gain >= 2
        and net_off_gain >= 0
        and holm_passed
    )

    return {
        "n_paired_total": len(common_keys),
        "cp_leak_total": total_cp_leak,
        "missing_audit_games": missing_audit,
        "cp_leak_zero": cp_leak_zero,
        "challenger_official_non_time_wins": tot_c_nt,
        "challenger_official_time_wins": tot_c_time,
        "challenger_unfinished_t360": tot_c_unfin,
        "champion_official_non_time_wins": tot_h_nt,
        "champion_official_time_wins": tot_h_time,
        "champion_unfinished_t360": tot_h_unfin,
        "non_time_n01": tot_nt_n01,
        "non_time_n10": tot_nt_n10,
        "non_time_net_gain": net_nt_gain,
        "non_time_mcnemar_p": round(overall_p_nt, 6),
        "official_n01": tot_off_n01,
        "official_n10": tot_off_n10,
        "official_net_gain": net_off_gain,
        "official_mcnemar_p": round(overall_p_off, 6),
        "holm_bonferroni_passed": holm_passed,
        "passed_single_seed_gate": passed_single_seed,
        "by_difficulty": by_diff,
    }


def evaluate_replication_verdict(
    seed1_eval: Mapping[str, Any],
    seed2_eval: Mapping[str, Any],
    *,
    seed1: int,
    seed2: int,
) -> Dict[str, Any]:
    """Enforce mandatory 2nd-seed replication before declaring a confirmed improvement."""
    reasons: List[str] = []
    if int(seed1) == int(seed2):
        reasons.append(f"replication_seed_not_independent({seed1}=={seed2})")
    if not seed1_eval.get("cp_leak_zero", False):
        reasons.append("seed1_cp_leak_nonzero")
    if not seed2_eval.get("cp_leak_zero", False):
        reasons.append("seed2_cp_leak_nonzero")
    if not seed1_eval.get("passed_single_seed_gate", False):
        reasons.append("seed1_did_not_pass_fresh_eval_gate")
    if not seed2_eval.get("passed_single_seed_gate", False):
        reasons.append("seed2_did_not_pass_fresh_eval_gate")
    if int(seed1_eval.get("non_time_net_gain", 0)) <= 0 or int(seed2_eval.get("non_time_net_gain", 0)) <= 0:
        reasons.append("non_time_net_gain_did_not_replicate_positively")

    confirmed = len(reasons) == 0
    return {
        "confirmed_replicated_improvement": confirmed,
        "verdict": ("CONFIRMED_PROMOTE" if confirmed else "NO_PROMOTE"),
        "seed1": int(seed1),
        "seed2": int(seed2),
        "seed1_non_time_net_gain": int(seed1_eval.get("non_time_net_gain", 0)),
        "seed2_non_time_net_gain": int(seed2_eval.get("non_time_net_gain", 0)),
        "reasons": reasons,
    }


# ============================================================================
# 7. Arm 2 2-Plan Variance Gate Runner + Frozen Control Cache + Dry-Run Simulator
# ============================================================================
PlanExecutorFn = Callable[
    [StartingPosition, FoWPlanProposal, Dict[str, str]],
    PlanRolloutOutcome,
]


def make_dry_run_plan_executor(
    *,
    wave_seed: int = 42,
    decisions_per_traj: int = 12,
) -> PlanExecutorFn:
    """Deterministic zero-VM local mock executor for `--dry-run` & unit testing.

    Models realistic pool diversity:
      - ~1/3 of threatened_defense saves are truly unrecoverable (both Phase-1 plans die at
        nearly identical turns -> 2-Plan Variance Gate STOPS immediately & emits `step_earlier`!).
      - Contrastive winnable Prince/King & recoverable macro/defense saves produce real
        Official Non-Time / Time / Saved-Capital / Science-Solvency flips so Phase 2 expands!
    """

    def _exec(
        pos: StartingPosition,
        plan: FoWPlanProposal,
        env: Dict[str, str],
    ) -> PlanRolloutOutcome:
        verify_strict_fow_env(env)
        rng = np.random.default_rng(
            (pos.seed * 1315423911 + plan.plan_id * 2654435761 + wave_seed * 97) & 0xFFFFFFFF
        )
        is_unrecoverable = (pos.bucket == "threatened_defense") and ((pos.seed % 2) == 1)

        if is_unrecoverable:
            # Both plans lose identically with near-zero contrast -> MUST trigger early stop!
            end_t = min(360, pos.fork_t + 22)
            won = False
            nt_win = False
            vtype = "NONE"
            alive = False
            cap_saved = False
            sci = 45.0
            bankr = 12
            vts_rk = 6
        elif pos.bucket == "winnable_close":
            # Winnable Prince/King: coordinated plans flip Official Non-Time vs Time/Loss!
            if plan.plan_id in (1, 3, 5, 6):
                won, nt_win, vtype = True, True, "SPACE"
                end_t = min(360, pos.fork_t + 55 - 3 * (plan.plan_id % 3))
                sci = 420.0 + 15.0 * (plan.plan_id % 3)
                bankr = 2
                vts_rk = 1
            elif plan.plan_id in (2, 7):
                won, nt_win, vtype = True, False, "TIME"
                end_t = 360
                sci = 310.0
                bankr = 8
                vts_rk = 1
            else:
                won, nt_win, vtype = False, False, "CUTOFF"
                end_t = 360
                sci = 230.0
                bankr = 18
                vts_rk = 3
            alive = True
            cap_saved = True
        elif pos.bucket == "peaceful_macro":
            if plan.plan_id in (1, 3, 6):
                won, nt_win, vtype = True, (pos.difficulty in ("prince", "king")), (
                    "SPACE" if pos.difficulty in ("prince", "king") else "TIME"
                )
                end_t = 310 if nt_win else 360
                sci = 390.0 + 20.0 * (plan.plan_id % 2)
                bankr = 1
                vts_rk = 1
                alive, cap_saved = True, True
            else:
                won, nt_win, vtype = False, False, "CUTOFF"
                end_t = 360
                sci = 210.0
                bankr = 24
                vts_rk = 3
                alive, cap_saved = True, True
        else:
            # Recoverable threatened_defense: plan 1/3/5 saves capital & stabilizes science!
            if plan.plan_id in (1, 3, 5):
                won, nt_win, vtype = False, False, "CUTOFF"
                end_t = 360
                alive, cap_saved = True, True
                sci = 280.0 + 15.0 * (plan.plan_id % 2)
                bankr = 6
                vts_rk = 2
            else:
                won, nt_win, vtype = False, False, "NONE"
                end_t = min(360, pos.fork_t + 35)
                alive, cap_saved = False, False
                sci = 90.0
                bankr = 25
                vts_rk = 6

        # Build synthetic PureCivFormer decision records covering macro + tactical subsystems
        sub_cycle = (0, 1, 3, 6, 8, 11)
        ret_val = 1.15 if nt_win else (0.45 if won else (0.10 if (alive and cap_saved) else -0.85))
        diff_id = DIFFICULTY_TO_ID.get(pos.difficulty, 0)
        decisions = [
            make_synthetic_decision_record(
                rng=rng,
                seed=pos.seed,
                turn=pos.fork_t + 5 * d_i,
                sub_id=sub_cycle[d_i % len(sub_cycle)],
                ret=ret_val,
                diff_id=diff_id,
                k_cands=4,
                chosen_idx=(plan.plan_id + d_i) % 4,
            )
            for d_i in range(max(2, int(decisions_per_traj)))
        ]

        return PlanRolloutOutcome(
            save_id=pos.save_id,
            plan_id=plan.plan_id,
            plan_name=plan.name,
            seed=pos.seed,
            difficulty=pos.difficulty,
            fork_t=pos.fork_t,
            end_turn=end_t,
            official_ended=bool(won or not alive),
            won=won,
            non_time_win=nt_win,
            victory_type=vtype,
            alive=alive,
            capital_saved=cap_saved,
            science=sci,
            bankrupt_turns=bankr,
            vts_rank=vts_rk,
            cp_leak=0,
            fow_violations=0,
            wall_s=0.01,
            mock_decisions=decisions,
        )

    return _exec


def run_arm2_variance_gated_plan_search(
    positions: Sequence[StartingPosition],
    plans: Sequence[FoWPlanProposal],
    ledger: ArmBudgetLedger,
    *,
    executor: PlanExecutorFn,
    base_checkpoint: str,
    control_cache_dir: Optional[Path] = None,
    gate_cfg: VarianceGateConfig = VarianceGateConfig(),
    wave_seed: int = 42,
    vm_minutes_per_rollout: float = 0.65,
    reserve_gpu_minutes: float = 6.0,
) -> Dict[str, Any]:
    """Execute Arm 2's 2-Plan Variance Gate + K=4..8 selective expansion inside Arm 2's cap.

    Reuses frozen Arm D controls via `fc_cf_engine.PersistentControlCache` when `control_cache_dir`
    is set so cached baseline continuations cost `0.0` extra VM-minutes!
    Charges 100% of executed search CPU rollouts under `category="search_cpu"` in `ledger`.
    """
    phase1_plans = [p for p in plans if p.phase == 1]
    phase2_plans = [p for p in plans if p.phase == 2]
    if len(phase1_plans) != 2:
        raise ValueError(f"Expected exactly 2 Phase-1 plans for 2-Plan Variance Gate, got {len(phase1_plans)}")

    ctrl_cache = cf_eng.PersistentControlCache(control_cache_dir) if control_cache_dir else None
    dummy_manifest = cf_eng.ExperimentManifest(
        name="discovery_wave_arm2_control",
        champion=base_checkpoint,
        difficulties=("prince", "king", "emperor", "deity"),
        turns=360,
        interventions=(cf_eng.InterventionSpec(name="baseline", is_baseline=True),),
        branching=cf_eng.BranchingConfig(initial=2, maximum=max(2, len(plans))),
        horizons=("terminal",),
        paired_seeds=True,
        metrics=("official_win", "non_time_win", "emp_sci", "bankrupt_turns"),
        integrity=cf_eng.IntegrityConfig(),
        binary=DEFAULT_BINARY,
    )

    reserved_gpu_usd = ledger.estimate_usd("gpu_train", reserve_gpu_minutes)
    outcomes_by_save: Dict[str, List[PlanRolloutOutcome]] = {}
    gate_decisions: List[VarianceGateDecision] = []
    step_earlier_queue: List[Dict[str, Any]] = []
    control_cache_hits = 0
    control_cache_misses = 0
    phase1_sims_executed = 0
    phase2_sims_executed = 0
    budget_throttled_saves = 0

    def _can_afford_search(n_sims: int) -> bool:
        vm_m = float(n_sims) * float(vm_minutes_per_rollout)
        usd_m = ledger.estimate_usd("search_cpu", vm_m)
        if ledger.total_train_usd + usd_m + reserved_gpu_usd > ledger.cap.max_arm_usd + 1e-9:
            return False
        return ledger.can_afford("search_cpu", vm_m)

    def _run_or_reuse_plan(pos: StartingPosition, plan: FoWPlanProposal) -> PlanRolloutOutcome:
        nonlocal control_cache_hits, control_cache_misses
        env = plan.to_runtime_env(pos, base_checkpoint=base_checkpoint, wave_seed=wave_seed)
        is_frozen_ctrl = (plan.plan_id == 0 and plan.weights_override is None)
        cache_key = ""
        key_comp: Dict[str, Any] = {}
        if ctrl_cache is not None and is_frozen_ctrl:
            sv = pos.to_save_point()
            task = cf_eng.BranchTask(
                save=sv,
                intervention=dummy_manifest.baseline_intervention,
                branch_idx=0,
                target_turn=360,
                horizons=("terminal",),
                rung=0,
                fc_seed=int(env["CIV5_FC_SEED"]),
                game_seed=pos.seed,
                temperature=plan.temp,
                env=env,
            )
            cache_key, key_comp = cf_eng.compute_control_cache_key(
                task,
                dummy_manifest,
                binary_sha256="dry-run-no-local-binary",
            )
            cached_res, _src = ctrl_cache.get(cache_key)
            if cached_res is not None:
                control_cache_hits += 1
                # Reconstruct outcome from cached frozen control (zero new CPU rollout cost!)
                return PlanRolloutOutcome(
                    save_id=pos.save_id,
                    plan_id=plan.plan_id,
                    plan_name=plan.name,
                    seed=pos.seed,
                    difficulty=pos.difficulty,
                    fork_t=pos.fork_t,
                    end_turn=int(cached_res.end_turn),
                    official_ended=bool(cached_res.official_win or not cached_res.alive),
                    won=bool(cached_res.official_win),
                    non_time_win=bool(cached_res.non_time_win),
                    victory_type=str(cached_res.victory_type),
                    alive=bool(cached_res.alive),
                    capital_saved=bool(cached_res.metrics.get("capital_saved", 1.0 if cached_res.alive else 0.0) >= 0.5),
                    science=float(cached_res.metrics.get("emp_sci", 0.0)),
                    bankrupt_turns=int(round(float(cached_res.metrics.get("bankrupt_turns", 0.0)))),
                    vts_rank=int(round(float(cached_res.metrics.get("vts_rank", 3.0)))),
                    cp_leak=int(cached_res.cp_leak),
                    fow_violations=int(cached_res.fow_violations),
                    from_control_cache=True,
                )
            control_cache_misses += 1

        out = executor(pos, plan, env)
        if ctrl_cache is not None and is_frozen_ctrl and out.is_clean_fow and cache_key:
            br = cf_eng.BranchResult(
                save_id=pos.save_id,
                seed=pos.seed,
                map_name=pos.map_name,
                difficulty=pos.difficulty,
                save_t=pos.fork_t,
                intervention="baseline",
                is_baseline=True,
                forced_probe_arm=False,
                branch_idx=0,
                rung=0,
                fc_seed=int(env["CIV5_FC_SEED"]),
                game_seed=pos.seed,
                end_turn=out.end_turn,
                rc=0,
                official_win=out.won,
                non_time_win=out.non_time_win,
                victory_type=out.victory_type,
                alive=out.alive,
                cp_leak=out.cp_leak,
                fow_violations=out.fow_violations,
                metrics={
                    "emp_sci": out.science,
                    "bankrupt_turns": float(out.bankrupt_turns),
                    "capital_saved": 1.0 if out.capital_saved else 0.0,
                    "vts_rank": float(out.vts_rank),
                },
            )
            ctrl_cache.put(cache_key, key_comp, br)
        return out

    # Phase 1: Try 2 contrasting plans first per save
    for pos in positions:
        if not _can_afford_search(2):
            budget_throttled_saves += 1
            continue
        p0_out = _run_or_reuse_plan(pos, phase1_plans[0])
        p1_out = _run_or_reuse_plan(pos, phase1_plans[1])
        new_sims = (0 if p0_out.from_control_cache else 1) + (0 if p1_out.from_control_cache else 1)
        cache_hits_here = (1 if p0_out.from_control_cache else 0) + (1 if p1_out.from_control_cache else 0)
        if new_sims > 0 or cache_hits_here > 0:
            ledger.charge(
                "search_cpu",
                f"phase1_2plan:{pos.save_id}",
                vm_minutes=float(new_sims) * float(vm_minutes_per_rollout),
                n_games=new_sims,
                control_cache_hits=cache_hits_here,
            )
            phase1_sims_executed += new_sims

        outcomes_by_save[pos.save_id] = [p0_out, p1_out]
        decision = evaluate_two_plan_variance_gate(pos, p0_out, p1_out, cfg=gate_cfg)
        gate_decisions.append(decision)
        if not decision.expand:
            step_earlier_queue.append(
                {
                    "save_id": pos.save_id,
                    "seed": pos.seed,
                    "difficulty": pos.difficulty,
                    "original_fork_t": pos.fork_t,
                    "step_earlier_candidates": list(decision.step_earlier_candidates),
                    "recommendation": decision.replacement_recommendation,
                    "reason": decision.reason,
                }
            )

    # Phase 2: Expand to K=4..8 ONLY on contrastive saves that passed the 2-plan variance gate!
    pos_by_id = {p.save_id: p for p in positions}
    expanded_saves: List[str] = []
    for dec in gate_decisions:
        if not dec.expand or not phase2_plans:
            continue
        pos = pos_by_id[dec.save_id]
        # Respect Arm 2's strict equal-budget cap (may expand partial or full phase2_plans)
        affordable_p2: List[FoWPlanProposal] = []
        for idx_p in range(len(phase2_plans), 0, -1):
            if _can_afford_search(idx_p):
                affordable_p2 = phase2_plans[:idx_p]
                break
        if not affordable_p2:
            budget_throttled_saves += 1
            break
        for pl in affordable_p2:
            out = _run_or_reuse_plan(pos, pl)
            outcomes_by_save[pos.save_id].append(out)
        ledger.charge(
            "search_cpu",
            f"phase2_expand_k{2 + len(affordable_p2)}:{pos.save_id}",
            vm_minutes=float(len(affordable_p2)) * float(vm_minutes_per_rollout),
            n_games=len(affordable_p2),
        )
        phase2_sims_executed += len(affordable_p2)
        expanded_saves.append(pos.save_id)

    n_stopped = sum(1 for d in gate_decisions if d.action == "stop_unrecoverable")
    n_expanded = len(expanded_saves)
    naive_all_k_sims = len(positions) * len(plans)
    actual_sims = phase1_sims_executed + phase2_sims_executed
    return {
        "n_saves_screened": len(gate_decisions),
        "n_saves_expanded": n_expanded,
        "n_saves_stopped_early": n_stopped,
        "n_saves_budget_throttled": budget_throttled_saves,
        "phase1_sims_executed": phase1_sims_executed,
        "phase2_sims_executed": phase2_sims_executed,
        "total_search_sims_executed": actual_sims,
        "naive_all_k_sims": naive_all_k_sims,
        "variance_gate_sims_saved": max(0, naive_all_k_sims - actual_sims),
        "control_cache_hits": control_cache_hits,
        "control_cache_misses": control_cache_misses,
        "expanded_save_ids": expanded_saves,
        "gate_decisions": [d.to_dict() for d in gate_decisions],
        "step_earlier_recommendations": step_earlier_queue,
        "outcomes_by_save": outcomes_by_save,
    }


# ============================================================================
# 7B. Backward King Science Harvester, 4-Way Defense Plans, Repeatability Gate
#     & 6-Seat FoW Harvest + Map-Level Train/Eval Grouping
# ============================================================================
VERIFIED_KING_SCIENCE_WINS: Tuple[Dict[str, Any], ...] = (
    {
        "seed": 810014,
        "map_name": "Continents.lua",
        "difficulty": "king",
        "win_turn": 311,
        "victory_type": "SPACE",
        "source": "verified_king_science_win",
    },
    {
        "seed": 810004,
        "map_name": "Pangaea.lua",
        "difficulty": "king",
        "win_turn": 318,
        "victory_type": "SPACE",
        "source": "verified_king_science_win",
    },
)

DEFAULT_BACKWARD_WIN_OFFSETS: Tuple[int, ...] = (30, 60, 90, 120)
COORDINATED_4WAY_ARM_NAMES: Tuple[str, ...] = (
    "ordinary",
    "buy_defender",
    "reposition_units",
    "buy_and_reposition",
)
SIX_SEAT_IDS: Tuple[int, ...] = (0, 1, 2, 3, 4, 5)


@dataclasses.dataclass(frozen=True)
class BackwardHarvestSpec:
    """Backward save-harvest specification stepped back from a verified Official Non-Time win."""

    save_id: str
    source_seed: int
    map_name: str
    difficulty: str
    handicap: str
    win_turn: int
    victory_type: str
    offset_before_win: int
    fork_t: int
    map_group_key: Tuple[str, str, int]
    group_id: int
    source: str = "verified_king_science_win"

    def to_starting_position(self) -> StartingPosition:
        return StartingPosition(
            save_id=self.save_id,
            seed=self.source_seed,
            map_name=self.map_name,
            difficulty=self.difficulty,
            handicap=self.handicap,
            bucket="winnable_close",
            fork_t=self.fork_t,
            inflection_t=self.win_turn,
            offset_before_inflection=self.offset_before_win,
            group_id=self.group_id,
            save_path=None,
            metadata={
                "source": self.source,
                "victory_type": self.victory_type,
                "win_turn": self.win_turn,
                "map_group_key": list(self.map_group_key),
                "regime": "peaceful",
            },
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "save_id": self.save_id,
            "source_seed": self.source_seed,
            "map_name": self.map_name,
            "difficulty": self.difficulty,
            "handicap": self.handicap,
            "win_turn": self.win_turn,
            "victory_type": self.victory_type,
            "offset_before_win": self.offset_before_win,
            "fork_t": self.fork_t,
            "map_group_key": list(self.map_group_key),
            "group_id": self.group_id,
            "source": self.source,
        }


def _slug_map_name(map_name: str) -> str:
    stem = Path(str(map_name)).stem.lower()
    return "".join(ch if ch.isalnum() else "_" for ch in stem).strip("_") or "map"


def build_king_science_backward_specs(
    *,
    eval_games_jsonl: Optional[Any] = None,
    extra_eval_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    step_offsets: Sequence[int] = DEFAULT_BACKWARD_WIN_OFFSETS,
    min_fork_turn: int = 15,
    include_verified_anchors: bool = True,
    exclude_reserved_seeds: bool = True,
    difficulty_filter: Optional[Sequence[str]] = None,
) -> List[BackwardHarvestSpec]:
    """Build backward save-harvest specs (`T-30, T-60, T-90, T-120`) from verified King Science
    wins (`810014` Continents T311, `810004` Pangaea T318) plus any additional clean Official
    Non-Time wins found in `eval_games.jsonl`.
    """
    allowed_diffs: Optional[Set[str]] = (
        {str(d).strip().lower() for d in difficulty_filter if str(d).strip()}
        if difficulty_filter is not None
        else None
    )
    reserved_seeds: Set[int] = set(FRESH_EVAL_SEEDS) | set(SEALED_DEITY_SEEDS)

    # Keyed by canonical (difficulty, map_name, seed) so duplicates never double-spawn specs
    anchors: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    if include_verified_anchors:
        for item in VERIFIED_KING_SCIENCE_WINS:
            diff = str(item["difficulty"]).strip().lower()
            if allowed_diffs is not None and diff not in allowed_diffs:
                continue
            key = make_map_group_key(diff, str(item["map_name"]), int(item["seed"]))
            anchors[key] = dict(item)

    jsonl_paths: List[Path] = []
    if eval_games_jsonl is not None:
        if isinstance(eval_games_jsonl, (str, Path)):
            jsonl_paths.append(Path(eval_games_jsonl))
        else:
            jsonl_paths.extend(Path(p) for p in eval_games_jsonl)

    discovered_rows: List[Mapping[str, Any]] = []
    for jp in jsonl_paths:
        if not jp.is_file():
            continue
        for line in jp.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, Mapping):
                discovered_rows.append(obj)
    if extra_eval_rows:
        discovered_rows.extend(extra_eval_rows)

    for row in discovered_rows:
        if int(row.get("rc", 0)) != 0:
            continue
        if int(row.get("cp_leak", 0)) != 0:
            continue
        is_nt, _is_tm, _is_uf = _classify_eval_row(row)
        if not is_nt:
            continue
        diff = str(row.get("difficulty", row.get("diff", ""))).strip().lower()
        if diff not in DIFFICULTY_TO_HANDICAP:
            continue
        if allowed_diffs is not None and diff not in allowed_diffs:
            continue
        mp = str(row.get("map_name", row.get("map", ""))).strip()
        seed_i = int(row.get("seed", row.get("map_seed", -1)))
        win_t = int(row.get("win_turn", row.get("end_turn", 0)) or 0)
        if not mp or seed_i <= 0 or win_t <= int(min_fork_turn):
            continue
        if exclude_reserved_seeds and seed_i in reserved_seeds:
            continue
        vtype = str(row.get("victory_type", "SPACE")).strip().upper() or "SPACE"
        key = make_map_group_key(diff, mp, seed_i)
        if key not in anchors:
            anchors[key] = {
                "seed": seed_i,
                "map_name": mp,
                "difficulty": diff,
                "win_turn": win_t,
                "victory_type": vtype,
                "source": "eval_games_jsonl",
            }
        elif anchors[key]["source"] != "verified_king_science_win" and win_t < int(anchors[key]["win_turn"]):
            anchors[key]["win_turn"] = win_t

    offsets_clean = tuple(sorted({int(off) for off in step_offsets if int(off) > 0}))
    specs: List[BackwardHarvestSpec] = []
    # Keep verified anchors first (in canonical order), then discovered eval_games_jsonl anchors sorted
    ordered_keys = sorted(
        anchors.keys(),
        key=lambda k: (0 if anchors[k]["source"] == "verified_king_science_win" else 1, k[0], k[1], k[2]),
    )
    for key in ordered_keys:
        anc = anchors[key]
        diff = str(anc["difficulty"])
        mp = str(anc["map_name"])
        seed_i = int(anc["seed"])
        win_t = int(anc["win_turn"])
        vtype = str(anc["victory_type"])
        src = str(anc["source"])
        mp_slug = _slug_map_name(mp)
        for off in offsets_clean:
            fork_t = win_t - off
            if fork_t < int(min_fork_turn):
                continue
            sid = f"bwd_{diff}_{mp_slug}_s{seed_i}_w{win_t}_m{off}_t{fork_t}"
            gid = _deterministic_group_id(sid, seed_i, fork_t)
            specs.append(
                BackwardHarvestSpec(
                    save_id=sid,
                    source_seed=seed_i,
                    map_name=mp,
                    difficulty=diff,
                    handicap=DIFFICULTY_TO_HANDICAP[diff],
                    win_turn=win_t,
                    victory_type=vtype,
                    offset_before_win=off,
                    fork_t=fork_t,
                    map_group_key=key,
                    group_id=gid,
                    source=src,
                )
            )
    return specs


# ----------------------------------------------------------------------------
# Explicit 4-Way Coordinated Defense Comparison
# ----------------------------------------------------------------------------
def _infer_position_regime(pos: StartingPosition) -> str:
    explicit = str(pos.metadata.get("regime", "")).strip().lower()
    if explicit in ("threatened", "peaceful"):
        return explicit
    if pos.bucket == "threatened_defense":
        return "threatened"
    return "peaceful"


@dataclasses.dataclass(frozen=True)
class CoordinatedDefenseArm:
    """One arm inside the explicit 4-way coordinated defense comparison under strict FoW."""

    arm_name: str  # "ordinary" | "buy_defender" | "reposition_units" | "buy_and_reposition"
    plan_id: int
    save_id: str
    seed: int
    map_name: str
    difficulty: str
    handicap: str
    bucket: str
    position_regime: str  # "threatened" | "peaceful"
    fork_t: int
    rng_seed: int
    map_group_key: Tuple[str, str, int]
    base_checkpoint: str
    shared_start_signature: str
    enable_defender_acquisition: bool
    enable_unit_reposition: bool
    target_subsystems: Tuple[int, ...]
    proposal: FoWPlanProposal

    def to_runtime_env(
        self,
        pos: StartingPosition,
        *,
        fct1_path: Optional[str] = None,
        audit_path: Optional[str] = None,
    ) -> Dict[str, str]:
        if pos.save_id != self.save_id or pos.seed != self.seed or pos.fork_t != self.fork_t:
            raise ValueError(
                f"Position mismatch for 4-way arm {self.arm_name}: "
                f"expected ({self.save_id}, s={self.seed}, t={self.fork_t}), "
                f"got ({pos.save_id}, s={pos.seed}, t={pos.fork_t})"
            )
        env = self.proposal.to_runtime_env(
            pos,
            base_checkpoint=self.base_checkpoint,
            fct1_path=fct1_path,
            audit_path=audit_path,
            wave_seed=self.rng_seed,
        )
        verify_strict_fow_env(env)
        return env

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arm_name": self.arm_name,
            "plan_id": self.plan_id,
            "save_id": self.save_id,
            "seed": self.seed,
            "map_name": self.map_name,
            "difficulty": self.difficulty,
            "handicap": self.handicap,
            "bucket": self.bucket,
            "position_regime": self.position_regime,
            "fork_t": self.fork_t,
            "rng_seed": self.rng_seed,
            "map_group_key": list(self.map_group_key),
            "base_checkpoint": self.base_checkpoint,
            "shared_start_signature": self.shared_start_signature,
            "enable_defender_acquisition": self.enable_defender_acquisition,
            "enable_unit_reposition": self.enable_unit_reposition,
            "target_subsystems": list(self.target_subsystems),
            "proposal": dataclasses.asdict(self.proposal),
        }


@dataclasses.dataclass(frozen=True)
class Coordinated4WayComparison:
    """Matched 4-arm comparison under identical starting conditions for one `(position, rng_seed)`."""

    save_id: str
    seed: int
    map_name: str
    difficulty: str
    bucket: str
    position_regime: str  # "threatened" | "peaceful"
    fork_t: int
    rng_seed: int
    map_group_key: Tuple[str, str, int]
    base_checkpoint: str
    shared_start_signature: str
    arms: Tuple[CoordinatedDefenseArm, ...]

    @property
    def by_arm(self) -> Dict[str, CoordinatedDefenseArm]:
        return {a.arm_name: a for a in self.arms}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "save_id": self.save_id,
            "seed": self.seed,
            "map_name": self.map_name,
            "difficulty": self.difficulty,
            "bucket": self.bucket,
            "position_regime": self.position_regime,
            "fork_t": self.fork_t,
            "rng_seed": self.rng_seed,
            "map_group_key": list(self.map_group_key),
            "base_checkpoint": self.base_checkpoint,
            "shared_start_signature": self.shared_start_signature,
            "arms": [a.to_dict() for a in self.arms],
        }


def build_coordinated_4way_plans(
    positions: Any,
    *,
    base_checkpoint: str = DEFAULT_ARM_D_CHECKPOINT,
    rng_seeds: Sequence[int] = (42,),
    require_both_regimes: bool = False,
    defender_checkpoint: Optional[str] = None,
    reposition_checkpoint: Optional[str] = None,
    coordinated_checkpoint: Optional[str] = None,
) -> List[Coordinated4WayComparison]:
    """Construct the exact 4-arm comparison under identical starting conditions on both
    threatened AND peaceful positions:
      1. `ordinary`           (frozen Arm D deterministic control)
      2. `buy_defender`       (produce/buy defender only: CITY_PRODUCTION=1, PURCHASE=3)
      3. `reposition_units`   (reposition existing units only: MIL_OP=10, UNIT_ORDER=11)
      4. `buy_and_reposition` (coordinated defender production/purchase + tactical repositioning)
    """
    pos_list: List[StartingPosition] = (
        [positions] if isinstance(positions, StartingPosition) else list(positions)
    )
    if not pos_list:
        raise ValueError("build_coordinated_4way_plans requires at least one StartingPosition")
    clean_rng_seeds = [int(s) for s in rng_seeds]
    if not clean_rng_seeds:
        raise ValueError("rng_seeds must be non-empty")

    regimes_present = {_infer_position_regime(p) for p in pos_list}
    if require_both_regimes and not {"threatened", "peaceful"}.issubset(regimes_present):
        raise ValueError(
            "build_coordinated_4way_plans(require_both_regimes=True) requires BOTH "
            f"'threatened' and 'peaceful' positions; got regimes={sorted(regimes_present)}"
        )

    arm_specs: Tuple[Tuple[int, str, bool, bool, Tuple[int, ...], float, float, int, Optional[str], str], ...] = (
        (
            0,
            "ordinary",
            False,
            False,
            (),
            0.00,
            0.00,
            1001,
            None,
            "Frozen Arm D deterministic control under strict FoW",
        ),
        (
            1,
            "buy_defender",
            True,
            False,
            (1, 3),
            0.22,
            0.06,
            2003,
            defender_checkpoint,
            "Produce/buy defender only (CITY_PRODUCTION + PURCHASE) under strict FoW",
        ),
        (
            2,
            "reposition_units",
            False,
            True,
            (10, 11),
            0.24,
            0.04,
            3007,
            reposition_checkpoint,
            "Reposition existing units only (MIL_OP + UNIT_ORDER) under strict FoW",
        ),
        (
            3,
            "buy_and_reposition",
            True,
            True,
            (1, 3, 10, 11),
            0.28,
            0.08,
            4009,
            coordinated_checkpoint,
            "Coordinated defender acquisition + tactical repositioning under strict FoW",
        ),
    )

    comparisons: List[Coordinated4WayComparison] = []
    for pos in pos_list:
        regime = _infer_position_regime(pos)
        mkey = make_map_group_key(pos.difficulty, pos.map_name, pos.seed)
        for rseed in clean_rng_seeds:
            sig_payload = json.dumps(
                {
                    "save_id": pos.save_id,
                    "save_path": pos.save_path or "",
                    "seed": pos.seed,
                    "map_name": pos.map_name,
                    "difficulty": pos.difficulty,
                    "handicap": pos.handicap,
                    "fork_t": pos.fork_t,
                    "base_checkpoint": str(base_checkpoint),
                    "rng_seed": rseed,
                },
                sort_keys=True,
            )
            shared_sig = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:16]

            built_arms: List[CoordinatedDefenseArm] = []
            for (
                pid,
                arm_name,
                en_def,
                en_repo,
                subs,
                temp,
                macro_eps,
                salt,
                w_ovr,
                desc,
            ) in arm_specs:
                prop = FoWPlanProposal(
                    plan_id=pid,
                    name=arm_name,
                    phase=(1 if pid < 2 else 2),
                    temp=temp,
                    macro_eps=macro_eps,
                    seed_salt=salt,
                    description=desc,
                    weights_override=w_ovr,
                )
                built_arms.append(
                    CoordinatedDefenseArm(
                        arm_name=arm_name,
                        plan_id=pid,
                        save_id=pos.save_id,
                        seed=pos.seed,
                        map_name=pos.map_name,
                        difficulty=pos.difficulty,
                        handicap=pos.handicap,
                        bucket=pos.bucket,
                        position_regime=regime,
                        fork_t=pos.fork_t,
                        rng_seed=rseed,
                        map_group_key=mkey,
                        base_checkpoint=str(base_checkpoint),
                        shared_start_signature=shared_sig,
                        enable_defender_acquisition=en_def,
                        enable_unit_reposition=en_repo,
                        target_subsystems=subs,
                        proposal=prop,
                    )
                )
            comparisons.append(
                Coordinated4WayComparison(
                    save_id=pos.save_id,
                    seed=pos.seed,
                    map_name=pos.map_name,
                    difficulty=pos.difficulty,
                    bucket=pos.bucket,
                    position_regime=regime,
                    fork_t=pos.fork_t,
                    rng_seed=rseed,
                    map_group_key=mkey,
                    base_checkpoint=str(base_checkpoint),
                    shared_start_signature=shared_sig,
                    arms=tuple(built_arms),
                )
            )
    return comparisons


# ----------------------------------------------------------------------------
# Mandatory Repeatability Gate + Helped-vs-Wasteful Headline Summary
# ----------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class RepeatabilityTrial:
    """One matched `(control, candidate)` rerun on one save with one fresh `rng_seed`."""

    decision_label: str
    save_id: str
    difficulty: str
    map_name: str
    map_seed: int
    rng_seed: int
    position_regime: str  # "threatened" | "peaceful" | "winnable_close"
    control: PlanRolloutOutcome
    candidate: PlanRolloutOutcome

    @property
    def map_group_key(self) -> Tuple[str, str, int]:
        return make_map_group_key(self.difficulty, self.map_name, self.map_seed)

    @property
    def is_clean_fow(self) -> bool:
        return self.control.is_clean_fow and self.candidate.is_clean_fow


@dataclasses.dataclass(frozen=True)
class RepeatabilityGateConfig:
    """Strict repeatability requirements before admitting pairs for distillation."""

    min_fresh_rng_seeds: int = 2
    min_independent_maps: int = 2
    min_rng_pass_fraction: float = 0.66
    min_science_hurt: float = 15.0
    min_bankrupt_hurt: int = 3
    allow_survival_evidence_admission: bool = False


def _official_win_tier(outcome: PlanRolloutOutcome) -> int:
    """Strict official-win tier: 2=Non-Time Win, 1=Time Win, 0=Loss (survived OR eliminated)."""
    if outcome.is_official_non_time_win:
        return 2
    if outcome.is_time_win:
        return 1
    return 0


def classify_matched_trial(
    trial: RepeatabilityTrial,
    *,
    cfg: RepeatabilityGateConfig = RepeatabilityGateConfig(),
) -> Dict[str, Any]:
    """Classify one matched trial, strictly separating Official Win Flips from Survival Evidence.

    Critical invariant: when BOTH plans lose, saving the capital is logged strictly as
    `survival_evidence` (`saved_capital_improved=True`), NEVER as an official win flip;
    `win_comparison` remains `"tie"`.
    """
    ctrl = trial.control
    cand = trial.candidate
    ctrl_tier = _official_win_tier(ctrl)
    cand_tier = _official_win_tier(cand)

    if cand_tier > ctrl_tier:
        win_comparison = "win_gain"
        official_win_flip = True
        official_non_time_flip = bool(cand.is_official_non_time_win and not ctrl.is_official_non_time_win)
    elif cand_tier < ctrl_tier:
        win_comparison = "win_loss"
        official_win_flip = False
        official_non_time_flip = False
    else:
        win_comparison = "tie"
        official_win_flip = False
        official_non_time_flip = False

    both_lost = (ctrl_tier == 0) and (cand_tier == 0)
    ctrl_cap_ok = bool(ctrl.alive and ctrl.capital_saved)
    cand_cap_ok = bool(cand.alive and cand.capital_saved)

    saved_capital_improved = bool(both_lost and cand_cap_ok and not ctrl_cap_ok)
    saved_capital_regressed = bool(both_lost and ctrl_cap_ok and not cand_cap_ok)
    if saved_capital_improved:
        survival_evidence = "capital_saved_gain"
    elif saved_capital_regressed:
        survival_evidence = "capital_saved_loss"
    else:
        survival_evidence = "none"

    sci_delta = float(cand.science) - float(ctrl.science)
    bankrupt_delta = int(cand.bankrupt_turns) - int(ctrl.bankrupt_turns)
    score_delta = compute_plan_outcome_score(cand) - compute_plan_outcome_score(ctrl)

    hurt_reasons: List[str] = []
    if win_comparison == "win_loss":
        hurt_reasons.append("lost_official_win")
    if sci_delta <= -float(cfg.min_science_hurt):
        hurt_reasons.append(f"hurt_science({sci_delta:+.1f})")
    if bankrupt_delta >= int(cfg.min_bankrupt_hurt):
        hurt_reasons.append(f"hurt_solvency(+{bankrupt_delta}bankrupt_turns)")
    if saved_capital_regressed:
        hurt_reasons.append("lost_capital")

    is_peaceful = str(trial.position_regime).strip().lower() == "peaceful"
    hurt_on_peaceful = bool(is_peaceful and len(hurt_reasons) > 0)

    return {
        "decision_label": trial.decision_label,
        "save_id": trial.save_id,
        "map_group_key": list(trial.map_group_key),
        "rng_seed": int(trial.rng_seed),
        "position_regime": str(trial.position_regime).strip().lower(),
        "win_comparison": win_comparison,
        "official_win_flip": official_win_flip,
        "official_non_time_flip": official_non_time_flip,
        "both_lost": both_lost,
        "survival_evidence": survival_evidence,
        "saved_capital_improved": saved_capital_improved,
        "saved_capital_regressed": saved_capital_regressed,
        "counted_as_official_win_flip": official_win_flip,
        "science_delta": round(sci_delta, 2),
        "bankrupt_turns_delta": bankrupt_delta,
        "score_delta": round(score_delta, 4),
        "hurt_on_peaceful": hurt_on_peaceful,
        "hurt_reasons": hurt_reasons,
    }


def verify_plan_repeatability(
    trials: Sequence[RepeatabilityTrial],
    *,
    cfg: RepeatabilityGateConfig = RepeatabilityGateConfig(),
) -> Dict[str, Any]:
    """Enforce mandatory repeatability across BOTH fresh RNG seeds AND independent maps
    `(difficulty, map_name, map_seed)` before admitting any contrastive pair for distillation.

    Explicitly separates official win flips from capital-saved survival evidence (when both
    plans lose, a saved capital stays a win `"tie"` and is logged under `survival_evidence`).
    """
    disqualified_leaks = 0
    # Deduplicate (decision_label, save_id, rng_seed) so duplicate RNG seeds never inflate count
    deduped: Dict[Tuple[str, str, int], RepeatabilityTrial] = {}
    duplicate_rng_skipped = 0
    for tr in trials:
        if not tr.is_clean_fow:
            disqualified_leaks += 1
            continue
        k = (str(tr.decision_label), str(tr.save_id), int(tr.rng_seed))
        if k in deduped:
            duplicate_rng_skipped += 1
            continue
        deduped[k] = tr

    # Group clean trials by (decision_label, save_id)
    by_dec_save: Dict[Tuple[str, str], List[Tuple[RepeatabilityTrial, Dict[str, Any]]]] = {}
    peaceful_by_dec: Dict[str, List[Dict[str, Any]]] = {}
    for tr in deduped.values():
        cls = classify_matched_trial(tr, cfg=cfg)
        by_dec_save.setdefault((tr.decision_label, tr.save_id), []).append((tr, cls))
        if cls["position_regime"] == "peaceful":
            peaceful_by_dec.setdefault(tr.decision_label, []).append(cls)

    save_reports: Dict[Tuple[str, str], Dict[str, Any]] = {}
    dec_win_flip_maps: Dict[str, Set[Tuple[str, str, int]]] = {}
    dec_survival_maps: Dict[str, Set[Tuple[str, str, int]]] = {}
    dec_threatened_helped_maps: Dict[str, Set[Tuple[str, str, int]]] = {}
    dec_save_keys: Dict[str, List[Tuple[str, str]]] = {}
    survival_evidence_log: List[Dict[str, Any]] = []

    for (dec, sid), items in sorted(by_dec_save.items()):
        dec_save_keys.setdefault(dec, []).append((dec, sid))
        mkey = items[0][0].map_group_key
        regime = items[0][1]["position_regime"]
        rng_seeds_seen = sorted({int(tr.rng_seed) for tr, _ in items})
        n_rng = len(rng_seeds_seen)

        n_win_gain = sum(1 for _, c in items if c["win_comparison"] == "win_gain")
        n_win_loss = sum(1 for _, c in items if c["win_comparison"] == "win_loss")
        n_win_tie = sum(1 for _, c in items if c["win_comparison"] == "tie")
        n_non_time_flip = sum(1 for _, c in items if c["official_non_time_flip"])
        n_surv_gain = sum(1 for _, c in items if c["saved_capital_improved"])
        n_surv_loss = sum(1 for _, c in items if c["saved_capital_regressed"])
        mean_score_d = sum(float(c["score_delta"]) for _, c in items) / max(1, n_rng)
        mean_sci_d = sum(float(c["science_delta"]) for _, c in items) / max(1, n_rng)
        mean_bankr_d = sum(int(c["bankrupt_turns_delta"]) for _, c in items) / max(1, n_rng)

        win_pass_rate = float(n_win_gain) / float(max(1, n_rng))
        surv_pass_rate = float(n_surv_gain) / float(max(1, n_rng))

        enough_rng = n_rng >= int(cfg.min_fresh_rng_seeds)
        reliable_win_flip = bool(
            enough_rng and (n_win_loss == 0) and (win_pass_rate >= float(cfg.min_rng_pass_fraction))
        )
        reliable_survival = bool(
            (not reliable_win_flip)
            and enough_rng
            and (n_win_loss == 0)
            and (n_surv_loss == 0)
            and (surv_pass_rate >= float(cfg.min_rng_pass_fraction))
        )

        # Log capital-saved survival evidence explicitly (with win_comparison=="tie")
        if n_surv_gain > 0:
            survival_evidence_log.append(
                {
                    "decision_label": dec,
                    "save_id": sid,
                    "map_group_key": list(mkey),
                    "position_regime": regime,
                    "win_comparison": "tie",
                    "counted_as_official_win_flip": False,
                    "n_fresh_rng_seeds": n_rng,
                    "n_saved_capital_gains": n_surv_gain,
                    "reliable_across_rng": reliable_survival,
                    "evidence_type": "survival_evidence",
                }
            )

        if reliable_win_flip:
            dec_win_flip_maps.setdefault(dec, set()).add(mkey)
            if regime == "threatened":
                dec_threatened_helped_maps.setdefault(dec, set()).add(mkey)
        elif reliable_survival:
            dec_survival_maps.setdefault(dec, set()).add(mkey)
            if regime == "threatened":
                dec_threatened_helped_maps.setdefault(dec, set()).add(mkey)

        save_reports[(dec, sid)] = {
            "decision_label": dec,
            "save_id": sid,
            "map_group_key": list(mkey),
            "position_regime": regime,
            "fresh_rng_seeds": rng_seeds_seen,
            "n_fresh_rng_seeds": n_rng,
            "n_win_gain": n_win_gain,
            "n_win_loss": n_win_loss,
            "n_win_tie": n_win_tie,
            "n_non_time_flip": n_non_time_flip,
            "n_survival_gain": n_surv_gain,
            "n_survival_loss": n_surv_loss,
            "win_pass_rate": round(win_pass_rate, 4),
            "survival_pass_rate": round(surv_pass_rate, 4),
            "mean_score_delta": round(mean_score_d, 4),
            "mean_science_delta": round(mean_sci_d, 2),
            "mean_bankrupt_turns_delta": round(mean_bankr_d, 2),
            "reliable_win_flip_on_save": reliable_win_flip,
            "reliable_survival_evidence_on_save": reliable_survival,
            # Filled in cross-map pass below
            "admitted_for_distillation": False,
            "admission_tier": "rejected",
            "rejection_reasons": [],
        }

    # Cross-map independence verification per decision_label
    decision_reports: Dict[str, Dict[str, Any]] = {}
    admitted_win_flip_save_keys: List[Dict[str, str]] = []
    admitted_survival_save_keys: List[Dict[str, str]] = []
    admitted_save_keys: List[Dict[str, str]] = []
    rejected_save_keys: List[Dict[str, Any]] = []
    all_reliable_win_flip_maps: Set[Tuple[str, str, int]] = set()
    all_reliable_survival_maps: Set[Tuple[str, str, int]] = set()

    for dec in sorted(dec_save_keys.keys()):
        wf_maps = dec_win_flip_maps.get(dec, set())
        sv_maps = dec_survival_maps.get(dec, set())
        all_reliable_win_flip_maps.update(wf_maps)
        all_reliable_survival_maps.update(sv_maps)

        win_maps_ok = len(wf_maps) >= int(cfg.min_independent_maps)
        surv_maps_ok = len(sv_maps) >= int(cfg.min_independent_maps)
        combined_help_maps = wf_maps | sv_maps
        combined_maps_ok = len(combined_help_maps) >= int(cfg.min_independent_maps)

        for key in dec_save_keys[dec]:
            sr = save_reports[key]
            reasons: List[str] = []
            if sr["n_fresh_rng_seeds"] < int(cfg.min_fresh_rng_seeds):
                reasons.append(
                    f"insufficient_fresh_rng_seeds({sr['n_fresh_rng_seeds']}<{cfg.min_fresh_rng_seeds})"
                )
            if sr["n_win_loss"] > 0:
                reasons.append(f"win_regression_detected(n_win_loss={sr['n_win_loss']})")

            if sr["reliable_win_flip_on_save"]:
                if win_maps_ok:
                    sr["admitted_for_distillation"] = True
                    sr["admission_tier"] = "official_win_flip"
                    rec_key = {"decision_label": dec, "save_id": sr["save_id"], "evidence_type": "official_win_flip"}
                    admitted_win_flip_save_keys.append(rec_key)
                    admitted_save_keys.append(rec_key)
                else:
                    reasons.append(
                        f"insufficient_independent_maps_for_win_flip({len(wf_maps)}<{cfg.min_independent_maps})"
                    )
            elif sr["reliable_survival_evidence_on_save"]:
                if surv_maps_ok and cfg.allow_survival_evidence_admission:
                    sr["admitted_for_distillation"] = True
                    sr["admission_tier"] = "survival_evidence"
                    rec_key = {"decision_label": dec, "save_id": sr["save_id"], "evidence_type": "survival_evidence"}
                    admitted_survival_save_keys.append(rec_key)
                    admitted_save_keys.append(rec_key)
                elif not surv_maps_ok:
                    reasons.append(
                        f"insufficient_independent_maps_for_survival({len(sv_maps)}<{cfg.min_independent_maps})"
                    )
                else:
                    reasons.append("survival_evidence_only_not_official_win_flip")
            else:
                if not reasons:
                    reasons.append("failed_rng_consistency_no_reliable_gain")

            sr["rejection_reasons"] = reasons
            if not sr["admitted_for_distillation"]:
                rejected_save_keys.append(
                    {
                        "decision_label": dec,
                        "save_id": sr["save_id"],
                        "map_group_key": sr["map_group_key"],
                        "reasons": reasons,
                    }
                )

        # Aggregate peaceful harm stats for this decision
        p_trials = peaceful_by_dec.get(dec, [])
        p_hurt = [c for c in p_trials if c["hurt_on_peaceful"]]
        p_hurt_maps = {tuple(c["map_group_key"]) for c in p_hurt}
        p_harm_reasons: Set[str] = set()
        for c in p_hurt:
            for r in c["hurt_reasons"]:
                p_harm_reasons.add(r.split("(")[0])

        sr_list = [save_reports[k] for k in dec_save_keys[dec]]
        decision_reports[dec] = {
            "decision_label": dec,
            "n_saves_tested": len(sr_list),
            "n_independent_maps_win_flip": len(wf_maps),
            "n_independent_maps_survival_evidence": len(sv_maps),
            "n_independent_maps_total_helped": len(combined_help_maps),
            "independent_maps_win_flip": [list(m) for m in sorted(wf_maps)],
            "independent_maps_survival_evidence": [list(m) for m in sorted(sv_maps)],
            "passed_official_win_flip_gate": win_maps_ok,
            "passed_survival_evidence_gate": surv_maps_ok,
            "reliably_helped": bool(win_maps_ok or surv_maps_ok or combined_maps_ok),
            "also_helped_on_threatened": len(dec_threatened_helped_maps.get(dec, set())) > 0,
            "mean_score_delta": round(
                sum(float(s["mean_score_delta"]) for s in sr_list) / max(1, len(sr_list)), 4
            ),
            "fresh_rng_win_pass_rate": round(
                sum(float(s["win_pass_rate"]) for s in sr_list) / max(1, len(sr_list)), 4
            ),
            "fresh_rng_survival_pass_rate": round(
                sum(float(s["survival_pass_rate"]) for s in sr_list) / max(1, len(sr_list)), 4
            ),
            "peaceful_n_trials": len(p_trials),
            "peaceful_n_hurt_trials": len(p_hurt),
            "peaceful_n_independent_maps_hurt": len(p_hurt_maps),
            "peaceful_hurt_maps": [list(m) for m in sorted(p_hurt_maps)],
            "peaceful_mean_science_delta": round(
                sum(float(c["science_delta"]) for c in p_trials) / max(1, len(p_trials)), 2
            ) if p_trials else 0.0,
            "peaceful_mean_bankrupt_turns_delta": round(
                sum(int(c["bankrupt_turns_delta"]) for c in p_trials) / max(1, len(p_trials)), 2
            ) if p_trials else 0.0,
            "peaceful_win_losses": sum(1 for c in p_trials if c["win_comparison"] == "win_loss"),
            "peaceful_harm_reasons": sorted(p_harm_reasons),
            "is_wasteful_on_peaceful": len(p_hurt) > 0,
        }

    return {
        "gate_config": dataclasses.asdict(cfg),
        "n_trials_total": len(trials),
        "n_trials_clean_unique": len(deduped),
        "duplicate_rng_trials_skipped": duplicate_rng_skipped,
        "disqualified_leak_trials": disqualified_leaks,
        "n_independent_maps_with_reliable_outcome_flip": len(all_reliable_win_flip_maps),
        "independent_maps_with_reliable_outcome_flip": [list(m) for m in sorted(all_reliable_win_flip_maps)],
        "n_independent_maps_with_reliable_survival_evidence": len(all_reliable_survival_maps),
        "independent_maps_with_reliable_survival_evidence": [list(m) for m in sorted(all_reliable_survival_maps)],
        "admitted_save_keys": admitted_save_keys,
        "admitted_win_flip_save_keys": admitted_win_flip_save_keys,
        "admitted_survival_evidence_save_keys": admitted_survival_save_keys,
        "rejected_save_keys": rejected_save_keys,
        "survival_evidence_log": survival_evidence_log,
        "save_reports": [save_reports[k] for k in sorted(save_reports.keys())],
        "decision_reports": decision_reports,
    }


def filter_pairs_by_repeatability(
    pairs: Sequence[ContrastivePlanPair],
    repeatability_report: Mapping[str, Any],
) -> Tuple[List[ContrastivePlanPair], List[ContrastivePlanPair]]:
    """Keep ONLY `ContrastivePlanPair`s whose `(winner.plan_name, save_id)` passed the repeatability gate."""
    admitted: Set[Tuple[str, str]] = {
        (str(item["decision_label"]), str(item["save_id"]))
        for item in repeatability_report.get("admitted_save_keys", ())
    }
    kept: List[ContrastivePlanPair] = []
    blocked: List[ContrastivePlanPair] = []
    for pr in pairs:
        if (str(pr.winner.plan_name), str(pr.save_id)) in admitted:
            kept.append(pr)
        else:
            blocked.append(pr)
    return kept, blocked


def summarize_helped_vs_wasteful(
    report_or_trials: Any,
    *,
    cfg: RepeatabilityGateConfig = RepeatabilityGateConfig(),
) -> Dict[str, Any]:
    """Emit the structured headline summary answering the owner's report question:
      1. `n_independent_maps_with_reliable_outcome_flip`
      2. `reliably_helped_decisions` (repeatedly improved outcome/survival across fresh RNG + independent maps)
      3. `wasteful_decisions` (when the same decision hurt science/solvency/wins on peaceful positions)
    """
    if isinstance(report_or_trials, Mapping) and "decision_reports" in report_or_trials:
        rep = report_or_trials
    else:
        rep = verify_plan_repeatability(report_or_trials, cfg=cfg)

    reliably_helped: List[Dict[str, Any]] = []
    wasteful: List[Dict[str, Any]] = []

    for dec, dr in sorted(rep["decision_reports"].items()):
        if dr["reliably_helped"]:
            if dr["passed_official_win_flip_gate"] and dr["passed_survival_evidence_gate"]:
                ev_type = "official_win_flip_and_survival_evidence"
            elif dr["passed_official_win_flip_gate"]:
                ev_type = "official_win_flip"
            elif dr["passed_survival_evidence_gate"]:
                ev_type = "survival_evidence"
            else:
                ev_type = "mixed_win_flip_and_survival_evidence"
            reliably_helped.append(
                {
                    "decision_label": dec,
                    "evidence_type": ev_type,
                    "n_independent_maps_win_flip": int(dr["n_independent_maps_win_flip"]),
                    "n_independent_maps_survival_evidence": int(dr["n_independent_maps_survival_evidence"]),
                    "independent_maps_win_flip": list(dr["independent_maps_win_flip"]),
                    "independent_maps_survival_evidence": list(dr["independent_maps_survival_evidence"]),
                    "fresh_rng_win_pass_rate": float(dr["fresh_rng_win_pass_rate"]),
                    "fresh_rng_survival_pass_rate": float(dr["fresh_rng_survival_pass_rate"]),
                    "mean_score_delta": float(dr["mean_score_delta"]),
                }
            )

        if dr["is_wasteful_on_peaceful"]:
            wasteful.append(
                {
                    "decision_label": dec,
                    "also_helped_on_threatened": bool(dr["also_helped_on_threatened"]),
                    "also_reliably_helped": bool(dr["reliably_helped"]),
                    "n_peaceful_trials": int(dr["peaceful_n_trials"]),
                    "n_peaceful_hurt_trials": int(dr["peaceful_n_hurt_trials"]),
                    "n_peaceful_independent_maps_hurt": int(dr["peaceful_n_independent_maps_hurt"]),
                    "peaceful_hurt_maps": list(dr["peaceful_hurt_maps"]),
                    "mean_peaceful_science_delta": float(dr["peaceful_mean_science_delta"]),
                    "mean_peaceful_bankrupt_turns_delta": float(dr["peaceful_mean_bankrupt_turns_delta"]),
                    "peaceful_win_losses": int(dr["peaceful_win_losses"]),
                    "harm_reasons": list(dr["peaceful_harm_reasons"]),
                }
            )

    n_win_flip_maps = int(rep["n_independent_maps_with_reliable_outcome_flip"])
    n_surv_maps = int(rep["n_independent_maps_with_reliable_survival_evidence"])
    return {
        "n_independent_maps_with_reliable_outcome_flip": n_win_flip_maps,
        "n_independent_maps_with_reliable_survival_evidence": n_surv_maps,
        "reliably_helped_decisions": reliably_helped,
        "wasteful_decisions": wasteful,
        "survival_evidence": list(rep.get("survival_evidence_log", ())),
        "admitted_for_distillation_count": len(rep.get("admitted_save_keys", ())),
        "rejected_fluke_count": len(rep.get("rejected_save_keys", ())),
        "headline_verdict": (
            f"reliable_outcome_flip_maps={n_win_flip_maps}, "
            f"reliable_survival_maps={n_surv_maps}, "
            f"reliably_helped={len(reliably_helped)}, "
            f"wasteful_on_peaceful={len(wasteful)}"
        ),
    }


# ----------------------------------------------------------------------------
# 6-Seat Neural Self-Play FoW Harvest & Strict Map-Level Train/Eval Grouping
# ----------------------------------------------------------------------------
def build_six_seat_selfplay_env(
    *,
    checkpoint: str,
    seed: int,
    difficulty: str = "king",
    temp: float = 0.15,
    fct1_path: Optional[str] = None,
    audit_path: Optional[str] = None,
) -> Dict[str, str]:
    """Build strict-FoW 6-seat neural self-play env (`CIV5_FULL_CONTROL_MASK=63`, all seats 0..5)."""
    diff_norm = str(difficulty).strip().lower()
    if diff_norm not in DIFFICULTY_TO_HANDICAP:
        raise ValueError(f"Unknown difficulty for 6-seat self-play: {difficulty!r}")
    env: Dict[str, str] = {
        "CIV5_FC_WEIGHTS": str(checkpoint),
        "CIV5_FC_FEAT_SCHEMA": "2",
        "CIV5_FC_TEMP": f"{float(temp):.4f}",
        "CIV5_FC_SEED": str(int(seed)),
        "CIV5_FC_STRICT_AUDIT": "1",
        "CIV5_FC_RECORD_SEAT0_ONLY": "0",
        "CIV5_FULL_CONTROL_MASK": "63",
    }
    if fct1_path:
        env["CIV5_FC_FCT1_PATH"] = str(fct1_path)
    if audit_path:
        env["CIV5_FC_AUDIT_PATH"] = str(audit_path)
    verify_strict_fow_env(env)
    return env


def _parse_six_seat_fct1_examples(
    fct1_path: Path,
    *,
    map_group_key: Tuple[str, str, int],
    difficulty: str,
    map_name: str,
    map_seed: int,
    save_id: str,
    fork_t: int,
    expected_seats: Set[int],
    seat_returns: Optional[Mapping[int, Mapping[int, float]]] = None,
    unit_order_keep_prob: float = 1.0,
    micro_keep_prob: float = 1.0,
    rng: np.random.Generator,
) -> List[Dict[str, Any]]:
    """Parse per-seat FoW examples (`seat_id in 0..5`) from a 6-seat `.fct1(.gz)` recording.

    Strictly keys world frames by `(seat_id, w_epoch)` so no seat can ever read another
    seat's Fog-of-War world frame.
    """
    raw = gzip.open(fct1_path, "rb").read() if str(fct1_path).endswith(".gz") else fct1_path.read_bytes()
    mv = memoryview(raw)
    n_bytes = len(mv)
    if n_bytes < bm._HDR.size:
        return []
    magic, ver, dw, dc, fdtype, _ = bm._HDR.unpack_from(mv, 0)
    if magic != bm.FCT1_MAGIC or ver != bm.FCT1_VERSION or dw != bm.D_WORLD_IN or dc != bm.D_CAND_IN:
        return []
    is_fp16 = fdtype == bm.FCT1_DTYPE_FP16
    f_dt = np.dtype("<f2") if is_fp16 else np.dtype("<f4")
    f_sz = 2 if is_fp16 else 4
    mem_plan_bytes = (bm.D_MEM + bm.N_PLANS) * f_sz
    act_feat_bytes = bm.D_ACT_IN * f_sz

    pos = bm._HDR.size
    worlds_by_seat_epoch: Dict[Tuple[int, int], Dict[str, Any]] = {}
    epoch_owners: Dict[int, Set[int]] = {}
    examples: List[Dict[str, Any]] = []

    while pos + 4 <= n_bytes:
        (ftype,) = bm._FTYPE.unpack_from(mv, pos)
        pos += 4
        if ftype == bm.FCT1_FRAME_WORLD:
            if pos + bm._WMETA.size + bm._WORLD_FIXED_TAIL > n_bytes:
                break
            w_epoch, turn, seat, map_w, _map_h, wrap_x, _na, has_mp, _ = bm._WMETA.unpack_from(mv, pos)
            pos += bm._WMETA.size
            mask_u8 = np.frombuffer(mv, dtype=np.uint8, count=bm.L_WORLD, offset=pos + bm.L_WORLD)
            n_active = int(np.count_nonzero(mask_u8))
            feat_bytes = n_active * bm.D_WORLD_IN * f_sz
            extra = mem_plan_bytes if has_mp != 0 else 0
            if pos + bm._WORLD_FIXED_TAIL + feat_bytes + extra > n_bytes:
                break
            seat_i = int(seat)
            if seat_i not in expected_seats:
                pos += bm._WORLD_FIXED_TAIL + feat_bytes + extra
                continue

            type_id = np.frombuffer(mv, dtype=np.uint8, count=bm.L_WORLD, offset=pos).copy()
            pos += bm.L_WORLD
            mask = (np.frombuffer(mv, dtype=np.uint8, count=bm.L_WORLD, offset=pos) != 0).copy()
            pos += bm.L_WORLD
            hex_qr = np.frombuffer(mv, dtype="<i2", count=bm.L_WORLD * 2, offset=pos).reshape(bm.L_WORLD, 2).copy()
            pos += bm._HEX_QR_BYTES
            rel_packed = np.frombuffer(mv, dtype=np.uint8, count=bm._REL_PACKED_BYTES, offset=pos).copy()
            pos += bm._REL_PACKED_BYTES
            feat = np.zeros((bm.L_WORLD, bm.D_WORLD_IN), dtype=np.float16)
            if n_active > 0:
                av = np.frombuffer(mv, dtype=f_dt, count=n_active * bm.D_WORLD_IN, offset=pos)
                feat[mask] = av.astype(np.float16, copy=False).reshape(n_active, bm.D_WORLD_IN)
                pos += feat_bytes
            mem_prev = np.zeros((bm.D_MEM,), dtype=np.float16)
            if has_mp != 0:
                mem_prev = np.frombuffer(mv, dtype=f_dt, count=bm.D_MEM, offset=pos).astype(np.float16).copy()
                pos += extra
            eff_map_w = int(map_w) if (wrap_x != 0 and map_w > 0) else 0
            worlds_by_seat_epoch[(seat_i, int(w_epoch))] = {
                "world_feat": feat,
                "world_type": type_id,
                "world_mask": mask,
                "world_hex_qr": hex_qr,
                "world_rel_packed": rel_packed,
                "mem_prev": mem_prev,
                "map_w": eff_map_w,
                "fow_owner_seat": seat_i,
            }
            epoch_owners.setdefault(int(w_epoch), set()).add(seat_i)
        elif ftype == bm.FCT1_FRAME_DECISION:
            if pos + bm._DMETA.size + act_feat_bytes > n_bytes:
                break
            (
                turn, seat, sub_id, _is_t, _orig, num_cands, w_epoch,
                act_q, act_r, chosen_idx, _res, log_prob, _ve,
            ) = bm._DMETA.unpack_from(mv, pos)
            pos += bm._DMETA.size
            k = int(num_cands)
            cands_bytes = k * (1 + 1 + 4 + bm.D_CAND_IN * f_sz)
            if pos + act_feat_bytes + cands_bytes > n_bytes:
                break
            seat_i = int(seat)
            if seat_i not in expected_seats or k < 2 or k > bm.MAX_CANDS or chosen_idx < 0 or chosen_idx >= k:
                pos += act_feat_bytes + cands_bytes
                continue
            sid_i = int(sub_id)
            if sid_i == 11 and unit_order_keep_prob < 1.0 and rng.random() > unit_order_keep_prob:
                pos += act_feat_bytes + cands_bytes
                continue
            if sid_i in (2, 9, 12) and micro_keep_prob < 1.0 and rng.random() > micro_keep_prob:
                pos += act_feat_bytes + cands_bytes
                continue

            w = worlds_by_seat_epoch.get((seat_i, int(w_epoch)))
            if w is None:
                other_owners = epoch_owners.get(int(w_epoch), set())
                if other_owners and seat_i not in other_owners:
                    raise FoWIntegrityError(
                        f"Cross-seat FoW view leak in {fct1_path}: seat {seat_i} referenced "
                        f"w_epoch={w_epoch} owned by seats {sorted(other_owners)}"
                    )
                pos += act_feat_bytes + cands_bytes
                continue
            if not math.isfinite(float(log_prob)):
                pos += act_feat_bytes + cands_bytes
                continue

            act_feat = np.frombuffer(mv, dtype=f_dt, count=bm.D_ACT_IN, offset=pos).astype(np.float16).copy()
            pos += act_feat_bytes
            cv = np.frombuffer(mv, dtype=np.uint8, count=k, offset=pos).copy()
            pos += k
            cp = np.frombuffer(mv, dtype=np.int8, count=k, offset=pos).copy()
            pos += k
            cr = np.frombuffer(mv, dtype="<i2", count=k * 2, offset=pos).reshape(k, 2).copy()
            pos += k * 4
            cf = np.frombuffer(mv, dtype=f_dt, count=k * bm.D_CAND_IN, offset=pos).astype(np.float16).reshape(k, bm.D_CAND_IN).copy()
            pos += k * bm.D_CAND_IN * f_sz

            ret_val = 0.0
            if seat_returns and seat_i in seat_returns:
                ret_val = float(seat_returns[seat_i].get(int(turn), 0.0))

            examples.append(
                {
                    "seat_id": seat_i,
                    "fow_owner_seat": seat_i,
                    "map_group_key": map_group_key,
                    "difficulty": difficulty,
                    "map_name": map_name,
                    "map_seed": map_seed,
                    "save_id": save_id,
                    "fork_t": fork_t,
                    "turn": int(turn),
                    "sub_id": sid_i,
                    "fow_view": w,
                    "act_feat": act_feat,
                    "act_qr": np.array([act_q, act_r], dtype=np.int16),
                    "k": k,
                    "cand_verb": cv,
                    "cand_ptr": cp,
                    "cand_rel_qr": cr,
                    "cand_feat": cf,
                    "chosen_idx": int(chosen_idx),
                    "action": int(chosen_idx),
                    "old_logp": float(log_prob),
                    "ret": ret_val,
                    "cp_leak": 0,
                }
            )
        else:
            break
    return examples


def extract_six_seat_fow_examples(
    games: Sequence[Mapping[str, Any]],
    *,
    expected_seats: Tuple[int, ...] = SIX_SEAT_IDS,
    require_all_six_seats: bool = False,
    unit_order_keep_prob: float = 1.0,
    micro_keep_prob: float = 1.0,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Extract per-seat Fog-of-War examples (`seat_id in 0..5`) from 6-seat neural self-play games.

    Each extracted example preserves that seat's own strict FoW view & action and is cleanly
    tagged with `map_group_key = (difficulty, map_name, map_seed)` for leak-free map-level
    train/eval grouping. Raises `FoWIntegrityError` on any cross-seat FoW view contamination.
    """
    valid_seats = {int(s) for s in expected_seats}
    if not valid_seats.issubset(set(SIX_SEAT_IDS)):
        raise ValueError(f"expected_seats must be a subset of 0..5, got {sorted(valid_seats)}")

    rng = np.random.default_rng(int(seed))
    all_examples: List[Dict[str, Any]] = []
    by_seat: Dict[int, int] = {s: 0 for s in sorted(valid_seats)}
    maps_seen: Set[Tuple[str, str, int]] = set()
    disqualified_leak_games = 0
    clean_games = 0

    for g_idx, game in enumerate(games):
        cp_leak = int(game.get("cp_leak", 0))
        fow_v = int(game.get("fow_violations", 0))
        if cp_leak != 0 or fow_v != 0:
            disqualified_leak_games += 1
            continue

        diff = str(game.get("difficulty", game.get("diff", "king"))).strip().lower()
        mp = str(game.get("map_name", game.get("map", ""))).strip()
        mseed = int(game.get("map_seed", game.get("seed", -1)))
        if not mp or mseed <= 0:
            raise ValueError(f"Game #{g_idx} missing valid map_name/seed: {mp!r}, {mseed!r}")
        mkey = make_map_group_key(diff, mp, mseed)
        fork_t = int(game.get("fork_t", game.get("save_t", 0)))
        save_id = str(game.get("save_id", f"sixseat_{diff}_{_slug_map_name(mp)}_s{mseed}_t{fork_t}"))

        game_examples: List[Dict[str, Any]] = []
        fct1_raw = game.get("fct1_path")
        if fct1_raw and Path(str(fct1_raw)).is_file():
            game_examples.extend(
                _parse_six_seat_fct1_examples(
                    Path(str(fct1_raw)),
                    map_group_key=mkey,
                    difficulty=diff,
                    map_name=mp,
                    map_seed=mseed,
                    save_id=save_id,
                    fork_t=fork_t,
                    expected_seats=valid_seats,
                    seat_returns=game.get("seat_returns"),
                    unit_order_keep_prob=unit_order_keep_prob,
                    micro_keep_prob=micro_keep_prob,
                    rng=rng,
                )
            )
        else:
            # Structured in-memory 6-seat game: either `seats: {seat_id: [recs...]}` or flat `decisions: [...]`
            raw_records: List[Tuple[int, Mapping[str, Any]]] = []
            if isinstance(game.get("seats"), Mapping):
                for s_key, s_recs in game["seats"].items():
                    s_id = int(s_key)
                    for rec in s_recs:
                        raw_records.append((s_id, rec))
            elif isinstance(game.get("decisions"), Sequence):
                for rec in game["decisions"]:
                    if "seat_id" not in rec and "seat" not in rec:
                        raise ValueError(f"Decision record in {save_id} missing seat_id")
                    s_id = int(rec.get("seat_id", rec.get("seat")))
                    raw_records.append((s_id, rec))

            seat_outcomes = game.get("seat_outcomes") or {}
            for s_id, rec in raw_records:
                if s_id not in valid_seats:
                    raise ValueError(f"Invalid seat_id={s_id} in {save_id}; expected in {sorted(valid_seats)}")
                rec_leak = int(rec.get("cp_leak", 0))
                rec_fow_v = int(rec.get("fow_violations", 0))
                if rec_leak != 0 or rec_fow_v != 0:
                    raise FoWIntegrityError(
                        f"FoW/CP leak in seat {s_id} of {save_id}: cp_leak={rec_leak}, fow_violations={rec_fow_v}"
                    )
                fow_view = rec.get("fow_view", rec.get("w"))
                view_owner = rec.get("fow_owner_seat", rec.get("view_owner_seat"))
                if view_owner is None and isinstance(fow_view, Mapping):
                    view_owner = fow_view.get("fow_owner_seat", fow_view.get("seat_id"))
                if view_owner is not None and int(view_owner) != s_id:
                    raise FoWIntegrityError(
                        f"Cross-seat FoW view contamination in {save_id}: seat {s_id} received "
                        f"FoW view belonging to seat {int(view_owner)}"
                    )

                action_val = rec.get("action", rec.get("chosen_idx"))
                if action_val is None:
                    raise ValueError(f"Decision record for seat {s_id} in {save_id} missing action/chosen_idx")

                s_out = seat_outcomes.get(s_id, seat_outcomes.get(str(s_id), {}))
                ex: Dict[str, Any] = {
                    "seat_id": s_id,
                    "fow_owner_seat": s_id,
                    "map_group_key": mkey,
                    "difficulty": diff,
                    "map_name": mp,
                    "map_seed": mseed,
                    "save_id": save_id,
                    "fork_t": fork_t,
                    "turn": int(rec.get("turn", fork_t)),
                    "sub_id": int(rec.get("sub_id", 0)),
                    "fow_view": fow_view,
                    "action": action_val,
                    "chosen_idx": int(rec.get("chosen_idx", action_val if isinstance(action_val, int) else 0)),
                    "old_logp": float(rec.get("old_logp", 0.0)),
                    "ret": float(rec.get("ret", 0.0)),
                    "seat_won": bool(s_out.get("won", rec.get("seat_won", False))) if isinstance(s_out, Mapping) else False,
                    "cp_leak": 0,
                }
                game_examples.append(ex)

        seats_found = {int(ex["seat_id"]) for ex in game_examples}
        if require_all_six_seats and not set(SIX_SEAT_IDS).issubset(seats_found):
            missing = sorted(set(SIX_SEAT_IDS) - seats_found)
            raise ValueError(
                f"6-seat self-play game {save_id} missing FoW examples for seats {missing}"
            )
        if game_examples:
            clean_games += 1
            maps_seen.add(mkey)
            for ex in game_examples:
                by_seat[int(ex["seat_id"])] = by_seat.get(int(ex["seat_id"]), 0) + 1
            all_examples.extend(game_examples)

    stats = {
        "n_games_input": len(games),
        "n_games_clean": clean_games,
        "disqualified_leak_games": disqualified_leak_games,
        "n_examples": len(all_examples),
        "n_distinct_maps": len(maps_seen),
        "by_seat": by_seat,
        "all_six_seats_covered": all(by_seat.get(s, 0) > 0 for s in SIX_SEAT_IDS),
    }
    return all_examples, stats


def _extract_map_group_key(example: Mapping[str, Any]) -> Tuple[str, str, int]:
    raw = example.get("map_group_key")
    if raw is not None:
        if isinstance(raw, (tuple, list)) and len(raw) == 3:
            return make_map_group_key(str(raw[0]), str(raw[1]), int(raw[2]))
        raise ValueError(f"Malformed map_group_key: {raw!r}")
    diff = example.get("difficulty", example.get("diff"))
    mp = example.get("map_name", example.get("map"))
    mseed = example.get("map_seed", example.get("seed"))
    if diff is None or mp is None or mseed is None:
        raise ValueError(
            "Example must provide either `map_group_key` or `(difficulty, map_name, map_seed)`"
        )
    return make_map_group_key(str(diff), str(mp), int(mseed))


def verify_zero_map_leakage(
    train_examples: Sequence[Mapping[str, Any]],
    eval_examples: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Assert strictly zero overlap of `(difficulty, map_name, map_seed)` between train & eval."""
    train_maps = {_extract_map_group_key(ex) for ex in train_examples}
    eval_maps = {_extract_map_group_key(ex) for ex in eval_examples}
    overlap = sorted(train_maps & eval_maps)
    if overlap:
        raise MapLeakageError(
            f"Map leakage detected across train/eval splits ({len(overlap)} overlapping map groups): "
            f"{overlap[:8]}"
        )
    return {
        "zero_map_leakage_verified": True,
        "n_train_maps": len(train_maps),
        "n_eval_maps": len(eval_maps),
        "overlap_count": 0,
    }


def split_map_groups_train_eval(
    examples: Sequence[Mapping[str, Any]],
    *,
    eval_fraction: float = 0.20,
    seed: int = 42,
    eval_map_groups: Optional[Iterable[Tuple[str, str, int]]] = None,
    train_map_groups: Optional[Iterable[Tuple[str, str, int]]] = None,
    min_eval_maps: int = 1,
) -> Dict[str, Any]:
    """Strictly split examples by `map_group_key = (difficulty, map_name, map_seed)`.

    Guarantees that ALL 6 seats AND ALL save forks from any one map stay together in either
    `train` OR `eval`. Raises `MapLeakageError` if any map group appears in both splits.
    """
    if not (0.0 <= float(eval_fraction) < 1.0):
        raise ValueError(f"eval_fraction must be in [0.0, 1.0), got {eval_fraction}")

    grouped: Dict[Tuple[str, str, int], List[Mapping[str, Any]]] = {}
    for ex in examples:
        mkey = _extract_map_group_key(ex)
        grouped.setdefault(mkey, []).append(ex)

    all_keys = sorted(grouped.keys())
    if not all_keys:
        return {
            "train": [],
            "eval": [],
            "train_map_groups": [],
            "eval_map_groups": [],
            "n_train_examples": 0,
            "n_eval_examples": 0,
            "n_train_maps": 0,
            "n_eval_maps": 0,
            "zero_map_leakage_verified": True,
        }

    norm_eval_explicit: Optional[Set[Tuple[str, str, int]]] = (
        {make_map_group_key(str(k[0]), str(k[1]), int(k[2])) for k in eval_map_groups}
        if eval_map_groups is not None
        else None
    )
    norm_train_explicit: Optional[Set[Tuple[str, str, int]]] = (
        {make_map_group_key(str(k[0]), str(k[1]), int(k[2])) for k in train_map_groups}
        if train_map_groups is not None
        else None
    )

    if norm_eval_explicit is not None and norm_train_explicit is not None:
        explicit_overlap = sorted(norm_eval_explicit & norm_train_explicit)
        if explicit_overlap:
            raise MapLeakageError(
                f"Explicit train_map_groups and eval_map_groups overlap on {explicit_overlap[:8]}"
            )
        train_keys = [k for k in all_keys if k in norm_train_explicit]
        eval_keys = [k for k in all_keys if k in norm_eval_explicit]
    elif norm_eval_explicit is not None:
        eval_keys = [k for k in all_keys if k in norm_eval_explicit]
        train_keys = [k for k in all_keys if k not in norm_eval_explicit]
    elif norm_train_explicit is not None:
        train_keys = [k for k in all_keys if k in norm_train_explicit]
        eval_keys = [k for k in all_keys if k not in norm_train_explicit]
    else:
        if len(all_keys) < 2 and int(min_eval_maps) > 0:
            raise ValueError(
                f"Need at least 2 distinct map groups for train/eval split (min_eval_maps={min_eval_maps}), "
                f"got {len(all_keys)}"
            )
        rng = np.random.default_rng(int(seed))
        perm_idx = rng.permutation(len(all_keys))
        perm = [all_keys[int(i)] for i in perm_idx.tolist()]
        if len(all_keys) == 1:
            n_eval = 0
        else:
            raw_n_eval = int(round(len(all_keys) * float(eval_fraction)))
            n_eval = max(int(min_eval_maps), raw_n_eval)
            n_eval = min(len(all_keys) - 1, n_eval)
        eval_set = set(perm[:n_eval])
        eval_keys = sorted(eval_set)
        train_keys = sorted(k for k in all_keys if k not in eval_set)

    train_examples: List[Mapping[str, Any]] = []
    eval_examples: List[Mapping[str, Any]] = []
    for k in train_keys:
        train_examples.extend(grouped[k])
    for k in eval_keys:
        eval_examples.extend(grouped[k])

    verify_zero_map_leakage(train_examples, eval_examples)
    return {
        "train": train_examples,
        "eval": eval_examples,
        "train_map_groups": train_keys,
        "eval_map_groups": eval_keys,
        "n_train_examples": len(train_examples),
        "n_eval_examples": len(eval_examples),
        "n_train_maps": len(train_keys),
        "n_eval_maps": len(eval_keys),
        "zero_map_leakage_verified": True,
    }


# ============================================================================
# 8. End-to-End Orchestrator & Markdown Plan Renderer
# ============================================================================
def format_discovery_wave_markdown(plan: Mapping[str, Any]) -> str:
    pool = plan["starting_pool_summary"]
    hyg = plan["seed_hygiene"]
    eq = plan["equal_budget_audit"]
    a1 = plan["arm1_ledger"]
    a2 = plan["arm2_ledger"]
    vg = plan["arm2_variance_gate_summary"]
    npz = plan["arm2_cf_batch"]
    rep = plan["second_seed_replication"]

    lines: List[str] = [
        f"# Equal-Budget 2-Arm Discovery Wave Plan (`wave_id={plan['wave_id']}`)",
        "",
        f"- **Mode:** `{'DRY-RUN (local verified)' if plan['dry_run'] else 'LIVE'}` | "
        f"**Starting Checkpoint:** `{plan['arm_d_checkpoint']}` | "
        f"**Seed 1:** `{plan['seed']}` | **Replication Seed 2:** `{rep['replication_seed']}`",
        f"- **Seed Hygiene:** `passed={hyg['passed']}` | Training: `{hyg['n_train_seeds']}` distinct maps "
        f"(`{hyg['train_seed_min']}..{hyg['train_seed_max']}`) | Fresh Eval: `{hyg['fresh_eval_range']}` | "
        f"Sealed Deity (100% Untouched): `{hyg['sealed_deity_range']}`",
        "",
        "## 1. Balanced Variance-Rich Starting Pool",
        f"- **Total Distinct Maps:** `{pool['n_distinct_maps']}` (`by_bucket={pool['by_bucket']}`)",
        f"- **Difficulties:** `{pool['by_difficulty']}` | **Inflection Offsets:** `{pool['by_inflection_offset']}`",
        "",
        "## 2. Strict Equal-Budget Accounting (`ArmBudgetLedger`)",
        f"- **Parity Verified:** `{eq['equal_budget_verified']}` (Cap per arm: `${eq['shared_arm_usd_cap']:.2f}`, "
        f"`{eq['shared_arm_cpu_vm_min_cap']:.1f}` CPU VM-min, `{eq['shared_arm_gpu_min_cap']:.1f}` GPU min)",
        "",
        "| Arm | CPU Rollout (VM-m / $) | Search CPU (VM-m / $) | GPU Train (m / $) | Total Train $ | Cap Util% |",
        "|---|---:|---:|---:|---:|---:|",
        f"| **Arm 1 (`baseline_recipe`)** | {a1['cpu_rollout_vm_minutes']:.2f}m / ${a1['cpu_rollout_usd']:.4f} | "
        f"{a1['search_cpu_vm_minutes']:.2f}m / ${a1['search_cpu_usd']:.4f} | "
        f"{a1['gpu_train_minutes']:.2f}m / ${a1['gpu_train_usd']:.4f} | **${a1['total_train_usd']:.4f}** | "
        f"{a1['cap_utilization_usd_pct']:.1f}% |",
        f"| **Arm 2 (`fow_plan_search`)** | {a2['cpu_rollout_vm_minutes']:.2f}m / ${a2['cpu_rollout_usd']:.4f} | "
        f"{a2['search_cpu_vm_minutes']:.2f}m / ${a2['search_cpu_usd']:.4f} | "
        f"{a2['gpu_train_minutes']:.2f}m / ${a2['gpu_train_usd']:.4f} | **${a2['total_train_usd']:.4f}** | "
        f"{a2['cap_utilization_usd_pct']:.1f}% |",
        "",
        "## 3. Arm 2 Strict 2-Plan Variance Gate & `.npz` CF-Ranking Batch",
        f"- **Screened:** `{vg['n_saves_screened']}` saves | **Expanded (`K={plan['expand_k']}`):** "
        f"`{vg['n_saves_expanded']}` | **Stopped Early (Unrecoverable):** `{vg['n_saves_stopped_early']}` | "
        f"**Sims Saved:** `{vg['variance_gate_sims_saved']}` | **Control Cache Hits:** `{vg['control_cache_hits']}`",
        f"- **Packaged Batch:** `{npz['path']}` (`n_samples={npz['n_samples']}`, "
        f"`unique_decisions={npz['unique_decisions']}`, `n_pairs={npz['n_pairs']}`, "
        f"`fraction_groups_with_outcome_flip={npz['fraction_groups_with_outcome_flip']:.4f}`, "
        f"`cp_leak_verified_zero={npz['cp_leak_verified_zero']}`)",
        "",
        "## 4. Fresh Turn-0 Evaluation (`898001..898018`, `360T`, `temp=0.0`, Zero Search)",
        f"- **Arm 1 Eval Cmd:** `{shlex.join(plan['commands']['arm1_eval'])}`",
        f"- **Arm 2 Eval Cmd:** `{shlex.join(plan['commands']['arm2_eval'])}`",
        "",
        "## 5. Mandatory 2nd-Seed Replication Plan",
        f"- **Independent Replication Seed:** `{rep['replication_seed']}` (disjoint from Wave 1 seed `{plan['seed']}`)",
        f"- **Promotion Rule:** Confirm net fresh-map gain (`n01 > n10`) + Holm-Bonferroni + `cp_leak == 0` across BOTH seeds before promoting.",
    ]
    return "\n".join(lines) + "\n"


def run_discovery_wave(
    *,
    out_dir: Path,
    arm_d_checkpoint: str = DEFAULT_ARM_D_CHECKPOINT,
    binary: str = DEFAULT_BINARY,
    preserve_bank: str = "",
    save_bank_manifest: Optional[Path] = None,
    control_cache_dir: Optional[Path] = None,
    proposal_checkpoints: Optional[Sequence[str]] = None,
    n_maps: int = DEFAULT_POOL_SIZE,
    train_seed_start: int = DEFAULT_TRAIN_SEED_START,
    expand_k: int = 6,
    seed: int = 42,
    replication_seed: Optional[int] = None,
    cap: EqualBudgetCap = EqualBudgetCap(),
    rates: BudgetRates = BudgetRates(),
    cf_rank_coef: float = 0.35,
    cf_rank_temp: float = 0.25,
    cf_rank_margin: float = 0.15,
    dry_run: bool = True,
    allow_small_pool: bool = False,
) -> Dict[str, Any]:
    """Build, validate, and execute (dry-run or live) the Equal-Budget 2-Arm Discovery Wave."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_seed = (int(seed) + 1000) if replication_seed is None else int(replication_seed)
    if rep_seed == int(seed):
        raise ValueError(f"replication_seed ({rep_seed}) must differ from primary seed ({seed})")

    wave_id = f"discovery_eqb_s{seed}_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}"

    # Step 1: Balanced starting pool + strict seed hygiene
    positions = build_balanced_starting_pool(
        n_maps=n_maps,
        seed_start=train_seed_start,
        save_bank_manifest=save_bank_manifest,
        allow_small_pool=allow_small_pool,
    )
    hygiene = validate_seed_disjointness([p.seed for p in positions])
    pool_sum = summarize_starting_pool(positions)

    # Step 2: Equal-budget ledgers with identical caps for Arm 1 & Arm 2
    arm1_ledger = ArmBudgetLedger("arm1_baseline_recipe", cap=cap, rates=rates)
    arm2_ledger = ArmBudgetLedger("arm2_fow_plan_search", cap=cap, rates=rates)

    # Step 3: Build coordinated pure-FoW plan library for Arm 2
    plans = build_default_fow_plan_library(
        expand_k=expand_k,
        proposal_checkpoints=proposal_checkpoints,
    )
    gpu_train_min = min(6.0, cap.max_arm_gpu_minutes * 0.5)

    # Step 4: Execute Arm 2 Variance-Gated FoW Plan Search (dry-run mock or live)
    ctrl_cache = control_cache_dir or (out_dir / "control_cache")
    if dry_run:
        executor = make_dry_run_plan_executor(wave_seed=seed)
    else:
        raise NotImplementedError(
            "Live cloud rollout execution should be dispatched via `fc_cf_engine.py` + "
            "`fc_async_pipeline.py` using the emitted `discovery_wave_plan.json` commands "
            "(never launch live VMs unprompted from dry-run orchestrator)."
        )

    vg_res = run_arm2_variance_gated_plan_search(
        positions,
        plans,
        arm2_ledger,
        executor=executor,
        base_checkpoint=arm_d_checkpoint,
        control_cache_dir=ctrl_cache,
        wave_seed=seed,
        vm_minutes_per_rollout=0.65,
        reserve_gpu_minutes=gpu_train_min,
    )
    arm2_ledger.charge("gpu_train", "arm2_ppo_cfrank_train", vm_minutes=gpu_train_min)

    # Harvest high-contrast pairs & write verified `.npz` matching `scripts/fc_real_bnw_rl.py train`
    pos_by_id = {p.save_id: p for p in positions}
    pairs, pair_stats = harvest_contrastive_pairs(
        pos_by_id,
        vg_res["outcomes_by_save"],
        min_score_margin=cf_rank_margin,
    )
    arm2_npz_path = out_dir / f"arm2_cf_rank_seed{seed}.npz"
    arm2_npz_meta = package_plan_pairs_to_rl_npz(
        pairs,
        arm2_npz_path,
        seed=seed,
    )

    # Arm 1 spends its matching CPU rollout + GPU training budget (zero plan-search spend!)
    arm1_cpu_target_min = min(
        arm1_ledger.remaining_train_cpu_vm_minutes,
        arm2_ledger.total_train_cpu_vm_minutes,
    )
    arm1_ledger.charge(
        "cpu_rollout",
        "arm1_standard_save_and_turn0_rollouts",
        vm_minutes=arm1_cpu_target_min,
        n_games=int(round(arm1_cpu_target_min / 0.65)),
    )
    arm1_ledger.charge("gpu_train", "arm1_standard_ppo_train", vm_minutes=gpu_train_min)

    # Eval CPU accounting (identical 18-seed x 4-diff + H2H Turn-0 eval for both arms)
    eval_vm_min = 6.0  # ~2 min wall x 3 Spot VMs
    arm1_ledger.charge("eval_cpu", "fresh_turn0_898k_eval", vm_minutes=eval_vm_min, n_games=108)
    arm2_ledger.charge("eval_cpu", "fresh_turn0_898k_eval", vm_minutes=eval_vm_min, n_games=108)

    eq_audit = verify_equal_budget_parity(arm1_ledger, arm2_ledger)
    if not eq_audit["equal_budget_verified"]:
        raise BudgetExceededError(f"Equal-budget verification failed: {eq_audit['reasons']}")

    # Step 5: Exact CLI commands for Arm 1, Arm 2, Fresh Turn-0 Eval, Async Pipeline, & 2nd-Seed Replication
    arm1_batch_path = str(out_dir / f"arm1_baseline_seed{seed}.npz")
    arm1_cvfc = str(out_dir / f"arm1_baseline_seed{seed}.cvfc")
    arm2_cvfc = str(out_dir / f"arm2_fow_plan_seed{seed}.cvfc")

    arm1_train_cmd = build_arm1_train_cmd(
        init_cvfc=arm_d_checkpoint,
        rl_batch=arm1_batch_path,
        out_cvfc=arm1_cvfc,
        metrics_json=str(out_dir / f"arm1_seed{seed}_train_metrics.json"),
        metrics_jsonl=str(out_dir / f"arm1_seed{seed}_train_metrics.jsonl"),
        seed=seed,
        preserve_bank=preserve_bank,
        run_id=f"{wave_id}_arm1",
    )
    arm2_train_cmd = build_arm2_train_cmd(
        init_cvfc=arm_d_checkpoint,
        rl_batch=str(arm2_npz_path),
        out_cvfc=arm2_cvfc,
        metrics_json=str(out_dir / f"arm2_seed{seed}_train_metrics.json"),
        metrics_jsonl=str(out_dir / f"arm2_seed{seed}_train_metrics.jsonl"),
        seed=seed,
        cf_rank_coef=cf_rank_coef,
        cf_rank_temp=cf_rank_temp,
        cf_rank_margin=cf_rank_margin,
        preserve_bank=preserve_bank,
        run_id=f"{wave_id}_arm2",
    )
    arm1_eval_cmd = build_fresh_turn0_eval_cmd(
        checkpoint=arm1_cvfc,
        champion=arm_d_checkpoint,
        tag=f"{wave_id}_arm1_s{seed}",
        out_dir=str(out_dir / f"eval_arm1_s{seed}"),
        binary=binary,
    )
    arm2_eval_cmd = build_fresh_turn0_eval_cmd(
        checkpoint=arm2_cvfc,
        champion=arm_d_checkpoint,
        tag=f"{wave_id}_arm2_s{seed}",
        out_dir=str(out_dir / f"eval_arm2_s{seed}"),
        binary=binary,
    )

    on_exit_cmd = build_unconditional_vm_stop_cmd()
    pipe_jobs = build_async_pipeline_jobs(
        arm1_name=f"arm1_baseline_s{seed}",
        arm1_train_cmd=arm1_train_cmd,
        arm1_eval_cmd=arm1_eval_cmd,
        arm2_name=f"arm2_fow_plan_s{seed}",
        arm2_train_cmd=arm2_train_cmd,
        arm2_eval_cmd=arm2_eval_cmd,
    )
    pipe_report = async_pipe.run_async_pipeline(
        pipe_jobs,
        on_exit_cmd=on_exit_cmd,
        dry_run=True,
    )

    # Replication plan for winning method on independent 2nd seed
    rep_arm2_cmd = build_arm2_train_cmd(
        init_cvfc=arm_d_checkpoint,
        rl_batch=str(out_dir / f"arm2_cf_rank_seed{rep_seed}.npz"),
        out_cvfc=str(out_dir / f"arm2_fow_plan_seed{rep_seed}.cvfc"),
        metrics_json=str(out_dir / f"arm2_seed{rep_seed}_train_metrics.json"),
        metrics_jsonl=str(out_dir / f"arm2_seed{rep_seed}_train_metrics.jsonl"),
        seed=rep_seed,
        cf_rank_coef=cf_rank_coef,
        cf_rank_temp=cf_rank_temp,
        cf_rank_margin=cf_rank_margin,
        preserve_bank=preserve_bank,
        run_id=f"{wave_id}_rep_s{rep_seed}",
    )
    rep_eval_cmd = build_fresh_turn0_eval_cmd(
        checkpoint=str(out_dir / f"arm2_fow_plan_seed{rep_seed}.cvfc"),
        champion=arm_d_checkpoint,
        tag=f"{wave_id}_rep_s{rep_seed}",
        out_dir=str(out_dir / f"eval_rep_s{rep_seed}"),
        binary=binary,
    )

    vg_clean = {k: v for k, v in vg_res.items() if k != "outcomes_by_save"}
    plan: Dict[str, Any] = {
        "schema_version": 1,
        "wave_id": wave_id,
        "dry_run": bool(dry_run),
        "seed": int(seed),
        "arm_d_checkpoint": str(arm_d_checkpoint),
        "binary": str(binary),
        "expand_k": int(expand_k),
        "seed_hygiene": hygiene,
        "starting_pool_summary": pool_sum,
        "starting_pool": [p.to_dict() for p in positions],
        "fow_plan_library": [dataclasses.asdict(pl) for pl in plans],
        "arm2_variance_gate_summary": vg_clean,
        "arm2_pair_harvest_stats": pair_stats,
        "arm2_harvested_pairs_preview": [p.to_summary_dict() for p in pairs[:12]],
        "arm2_cf_batch": arm2_npz_meta,
        "arm1_ledger": arm1_ledger.to_dict(),
        "arm2_ledger": arm2_ledger.to_dict(),
        "equal_budget_audit": eq_audit,
        "async_pipeline_dry_run": pipe_report.to_dict(),
        "commands": {
            "arm1_train": arm1_train_cmd,
            "arm2_train": arm2_train_cmd,
            "arm1_eval": arm1_eval_cmd,
            "arm2_eval": arm2_eval_cmd,
            "unconditional_vm_stop": on_exit_cmd,
        },
        "second_seed_replication": {
            "mandatory": True,
            "primary_seed": int(seed),
            "replication_seed": int(rep_seed),
            "same_equal_budget_cap": dataclasses.asdict(cap),
            "template_train_cmd": rep_arm2_cmd,
            "template_eval_cmd": rep_eval_cmd,
        },
    }

    plan_json = out_dir / "discovery_wave_plan.json"
    plan_md = out_dir / "discovery_wave_plan.md"
    plan_json.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    plan_md.write_text(format_discovery_wave_markdown(plan), encoding="utf-8")
    plan["plan_json_path"] = str(plan_json)
    plan["plan_md_path"] = str(plan_md)
    return plan


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Equal-Budget 2-Arm Discovery Wave Orchestrator (FoW Coordinated Plan Search vs Baseline Recipe)"
    )
    ap.add_argument("--out-dir", default="runs/discovery_wave_equal_budget_dryrun")
    ap.add_argument("--arm-d-checkpoint", default=DEFAULT_ARM_D_CHECKPOINT)
    ap.add_argument("--binary", default=DEFAULT_BINARY)
    ap.add_argument("--preserve-bank", default="")
    ap.add_argument("--save-bank-manifest", default="", help="Optional existing save_bank_manifest.json")
    ap.add_argument("--control-cache-dir", default="", help="Persistent 6-tuple SHA256 frozen Arm D control cache dir")
    ap.add_argument(
        "--proposal-checkpoints",
        default="",
        help="Optional comma-separated diverse pure-neural .cvfc checkpoints for Arm 2 FoW plan proposals",
    )
    ap.add_argument("--n-maps", type=int, default=DEFAULT_POOL_SIZE, help="Distinct independent maps in starting pool (24..36)")
    ap.add_argument("--train-seed-start", type=int, default=DEFAULT_TRAIN_SEED_START)
    ap.add_argument("--expand-k", type=int, default=6, help="Expansion plans K in [4..8] on contrastive saves")
    ap.add_argument("--seed", type=int, default=42, help="Primary training seed (use different seed for 2nd-seed replication)")
    ap.add_argument("--replication-seed", type=int, default=None, help="Independent 2nd-seed replication seed (default: seed + 1000)")
    ap.add_argument("--max-arm-usd", type=float, default=2.50, help="Identical USD cap per arm (includes 100%% of Arm 2 search)")
    ap.add_argument("--max-arm-cpu-vm-minutes", type=float, default=240.0)
    ap.add_argument("--max-arm-gpu-minutes", type=float, default=20.0)
    ap.add_argument("--max-wave-usd", type=float, default=12.0)
    ap.add_argument("--cf-rank-coef", type=float, default=0.35)
    ap.add_argument("--cf-rank-temp", type=float, default=0.25)
    ap.add_argument("--cf-rank-margin", type=float, default=0.15)
    ap.add_argument("--dry-run", action="store_true", help="Run full local verification & emit JSON+MD execution plan (zero VMs)")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if not args.dry_run:
        ap.error("Pass --dry-run to validate & emit execution plan locally without launching cloud VMs.")

    cap = EqualBudgetCap(
        max_arm_usd=float(args.max_arm_usd),
        max_arm_cpu_vm_minutes=float(args.max_arm_cpu_vm_minutes),
        max_arm_gpu_minutes=float(args.max_arm_gpu_minutes),
        max_wave_total_usd=float(args.max_wave_usd),
    )
    prop_ckpts = [x.strip() for x in args.proposal_checkpoints.split(",") if x.strip()]
    plan = run_discovery_wave(
        out_dir=Path(args.out_dir),
        arm_d_checkpoint=args.arm_d_checkpoint,
        binary=args.binary,
        preserve_bank=args.preserve_bank,
        save_bank_manifest=(Path(args.save_bank_manifest) if args.save_bank_manifest else None),
        control_cache_dir=(Path(args.control_cache_dir) if args.control_cache_dir else None),
        proposal_checkpoints=prop_ckpts,
        n_maps=int(args.n_maps),
        train_seed_start=int(args.train_seed_start),
        expand_k=int(args.expand_k),
        seed=int(args.seed),
        replication_seed=args.replication_seed,
        cap=cap,
        cf_rank_coef=float(args.cf_rank_coef),
        cf_rank_temp=float(args.cf_rank_temp),
        cf_rank_margin=float(args.cf_rank_margin),
        dry_run=True,
    )
    print(format_discovery_wave_markdown(plan), flush=True)
    print(f"Wrote plan JSON -> {plan['plan_json_path']}", flush=True)
    print(f"Wrote plan MD   -> {plan['plan_md_path']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
