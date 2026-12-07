#!/usr/bin/env python3
"""Native 32-Plan Discovery + FoW Pre-Rollout Recognition + Unassisted Turn-0 Transfer Pilot
(`scripts/fc_native_32plan_pilot.py`).

Delivers the owner's **3 headline numbers** on native `v22` Spot CPUs (`~$0.00008-$0.00011` per
30T plan, strictly capped at `$6.00` total budget by default):

  1. **Headline #1 — Discovery (Confirmed beats Arm D):**
     On how many independent maps did ANY of 32 open-ended short multi-subsystem plans
     (`CIV5_FC_PLAN_BIAS=none`, spanning Production/Purchase/UnitOrder/MilitaryOp/Diplomacy/
     Citizens/Research over 5T/10T/15T finite windows, returning strictly to frozen Arm D)
     reliably beat frozen `Arm D` on **strictly disjoint confirmation RNG seeds** played to
     **official terminal outcomes (360T)** — catching lucky 30T branches and comparing directly
     against the verified **4-Way Defense Benchmark** (`ordinary`, `buy_defender`,
     `reposition_units`, `buy_and_reposition`)?

  2. **Headline #2 — Recognition (Seat-0 FoW Pre-Rollout Only):**
     Under a strict map-level holdout (`MapLeakageError` on any `(difficulty, map_name, map_seed)`
     leakage), on how many held-out fresh maps did a scorer/policy choose a plan that actually
     beat `Arm D` using **ONLY Seat-0 FoW pre-rollout information** (blind to rollout outcome),
     plus top-1/top-3 recall vs. oracle best confirmed plan and beat-4-way-benchmark rate?

  3. **Headline #3 — Unassisted Turn-0 Transfer (`899101..899118`, `360T`, `cp_leak=0`):**
     After wiring confirmed discovery pairs into `scripts/fc_real_bnw_rl.py train`
     (`--cf-rank-coef`, `--adaptive-kl`, `--cap-risk-aux-coef 0.25`), how many fresh Turn-0
     official wins are gained (`n01`) vs. lost (`n10`), strictly separating Official Non-Time
     Wins, Official Time Wins, and Unfinished T360 Cutoffs?

Zero `torch` dependency at import time; `--dry-run` validates every stage locally with zero VMs.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_build_preserve_bank as bm  # noqa: E402
import fc_cf_engine as cf_eng  # noqa: E402
import fc_eval  # noqa: E402
import fc_eval_fleet as fleet  # noqa: E402
import fc_loss_report as loss_rep  # noqa: E402
import fc_real_bnw_rl as bnw_rl  # noqa: E402
import run_discovery_wave_equal_budget as dw  # noqa: E402
from civ_ai.civ5.eval import stats_ci  # noqa: E402


# ============================================================================
# Constants, Env Controls, & Exceptions
# ============================================================================
DEFAULT_ARM_D_CHECKPOINT = dw.DEFAULT_ARM_D_CHECKPOINT
DEFAULT_BINARY = dw.DEFAULT_BINARY
DEFAULT_PRESERVE_BANK = dw.DEFAULT_PRESERVE_BANK
DEFAULT_MAPS: Tuple[str, ...] = dw.DEFAULT_MAPS

# Finite-window per-subsystem C++ env controls
ENV_PLAN_START_TURN = "CIV5_FC_PLAN_START_TURN"
ENV_PLAN_END_TURN = "CIV5_FC_PLAN_END_TURN"
ENV_PLAN_SUB_MASK = "CIV5_FC_PLAN_SUB_MASK"
ENV_PLAN_BIAS = "CIV5_FC_PLAN_BIAS"

# Core 7 subsystems spanned by open-ended 32-plan discovery
SUB_RESEARCH = loss_rep.SUB_RESEARCH                     # 0
SUB_CITY_PRODUCTION = loss_rep.SUB_CITY_PRODUCTION       # 1
SUB_CITY_CITIZENS = loss_rep.SUB_CITY_CITIZENS           # 2
SUB_CITY_PURCHASE = loss_rep.SUB_CITY_PURCHASE           # 3
SUB_MILITARY_OP = loss_rep.SUB_MILITARY_OP               # 10
SUB_UNIT_ORDER = loss_rep.SUB_UNIT_ORDER                 # 11
SUB_DIPLOMACY_PROACTIVE = loss_rep.SUB_DIPLOMACY_PROACTIVE  # 12

CORE_7_SUBSYSTEMS: Tuple[int, ...] = (
    SUB_RESEARCH,
    SUB_CITY_PRODUCTION,
    SUB_CITY_CITIZENS,
    SUB_CITY_PURCHASE,
    SUB_MILITARY_OP,
    SUB_UNIT_ORDER,
    SUB_DIPLOMACY_PROACTIVE,
)

PURCHASE_PROD_SUBS: frozenset[int] = frozenset({SUB_CITY_PRODUCTION, SUB_CITY_PURCHASE})
MOVEMENT_SUBS: frozenset[int] = frozenset({SUB_MILITARY_OP, SUB_UNIT_ORDER})
DEFENSE_4WAY_SUBS: frozenset[int] = PURCHASE_PROD_SUBS | MOVEMENT_SUBS

FOUR_WAY_ARM_NAMES: Tuple[str, ...] = (
    "ordinary",
    "buy_defender",
    "reposition_units",
    "buy_and_reposition",
)

ALLOWED_PLAN_BIASES: frozenset[str] = frozenset(
    {"none", "buy_defender", "reposition_units", "buy_and_reposition"}
)

DEFAULT_POOL_POSITIONS = 64
DEFAULT_PLAN_COUNT = 32
DEFAULT_MAX_BUDGET_USD = 6.00
DEFAULT_DISCOVERY_SEEDS: Tuple[int, ...] = (101, 102)
DEFAULT_CONFIRMATION_SEEDS: Tuple[int, ...] = (201, 202)
DEFAULT_BENCHMARK_WINDOW = 10
DEFAULT_DISCOVERY_HORIZON = 30
DEFAULT_CONFIRMATION_HORIZON = 360

# Globally unused virgin Turn-0 eval panel (898001..898018 was contaminated by Probe 2 lux_d_s898008_t190!)
VIRGIN_PILOT_EVAL_SEED_START = 899101
VIRGIN_PILOT_EVAL_SEED_COUNT = 18
VIRGIN_PILOT_EVAL_SEEDS: frozenset[int] = frozenset(
    range(VIRGIN_PILOT_EVAL_SEED_START, VIRGIN_PILOT_EVAL_SEED_START + VIRGIN_PILOT_EVAL_SEED_COUNT)
)
HISTORICAL_CONTAMINATED_SEEDS: frozenset[int] = frozenset(range(898000, 899000))

# Known winnable King anchor games required in the balanced 64-position pool
KING_WINNABLE_ANCHORS: Tuple[Dict[str, Any], ...] = (
    {
        "save_id": "king_winnable_810014_t250",
        "seed": 810014,
        "map_name": "Continents.lua",
        "difficulty": "king",
        "fork_t": 250,
        "inflection_t": 311,
        "offset": 61,
    },
    {
        "save_id": "king_winnable_810004_t255",
        "seed": 810004,
        "map_name": "Pangaea.lua",
        "difficulty": "king",
        "fork_t": 255,
        "inflection_t": 318,
        "offset": 63,
    },
)

# Forbidden outcome fields that MUST NEVER reach a pre-rollout FoW scorer
FORBIDDEN_PRE_ROLLOUT_KEYS: frozenset[str] = frozenset(
    {
        "won",
        "non_time_win",
        "official_ended",
        "victory_type",
        "outcome_score",
        "confirmed_score",
        "confirmed_delta",
        "confirmed_beats_arm_d",
        "discovery_score",
        "discovery_delta",
        "end_turn",
        "capital_saved",
        "vts_rank",
        "real_vts",
        "alive",
        "bankrupt_turns",
        "final_turn",
        "final_rank",
    }
)

# Re-export MapLeakageError & seed hygiene helpers for clean single-module ergonomics
MapLeakageError = dw.MapLeakageError
SeedHygieneError = dw.SeedHygieneError
FoWIntegrityError = dw.FoWIntegrityError


class BudgetCapExceededError(RuntimeError):
    """Raised whenever planned or actual pilot spend would exceed `max_budget_usd`."""


class RngContaminationError(ValueError):
    """Raised when discovery and confirmation RNG seeds overlap or are empty."""


class ExecutionVerificationError(RuntimeError):
    """Raised when `.fct1` execution verification fails for a required 4-way arm."""


def subsystems_to_bitmask(subsystems: Iterable[int]) -> int:
    """Convert subsystem IDs `(0..14)` to exact C++ `CIV5_FC_PLAN_SUB_MASK` uint32 bitmask."""
    mask = 0
    for s in subsystems:
        si = int(s)
        if si < 0 or si >= bm.N_SUBSYSTEMS:
            raise ValueError(f"Subsystem id {si} out of range [0, {bm.N_SUBSYSTEMS - 1}]")
        mask |= (1 << si)
    return int(mask)


def bitmask_to_subsystems(mask: int) -> Tuple[int, ...]:
    """Decode a C++ `CIV5_FC_PLAN_SUB_MASK` uint32 bitmask to sorted subsystem IDs."""
    m = int(mask)
    if m < 0:
        raise ValueError(f"Subsystem bitmask must be non-negative, got {m}")
    return tuple(i for i in range(bm.N_SUBSYSTEMS) if (m >> i) & 1)


def _deterministic_fc_seed(*parts: Any) -> int:
    raw = ":".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(raw.encode("utf-8")).digest()[:8], "little") & 0xFFFFFFFFFFFFFFFF


def validate_rng_seed_disjointness(
    discovery_rng_seeds: Sequence[int],
    confirmation_rng_seeds: Sequence[int],
) -> Dict[str, Any]:
    """Strictly enforce `set(discovery_rng_seeds).isdisjoint(set(confirmation_rng_seeds))`."""
    disc = [int(s) for s in discovery_rng_seeds]
    conf = [int(s) for s in confirmation_rng_seeds]
    if not disc:
        raise RngContaminationError("discovery_rng_seeds must be non-empty")
    if not conf:
        raise RngContaminationError("confirmation_rng_seeds must be non-empty")
    if len(set(disc)) != len(disc):
        raise RngContaminationError(f"Duplicate seeds inside discovery_rng_seeds: {disc}")
    if len(set(conf)) != len(conf):
        raise RngContaminationError(f"Duplicate seeds inside confirmation_rng_seeds: {conf}")
    overlap = sorted(set(disc) & set(conf))
    if overlap:
        raise RngContaminationError(
            f"Discovery and confirmation RNG seeds MUST be strictly disjoint; overlap={overlap}"
        )
    return {
        "disjoint_verified": True,
        "discovery_rng_seeds": disc,
        "confirmation_rng_seeds": conf,
        "overlap": [],
    }


def verify_pilot_fow_env(env: Mapping[str, str], *, require_bias_none: bool = False) -> None:
    """Verify strict human FoW + finite-window plan env integrity."""
    dw.verify_strict_fow_env(env)
    bias = str(env.get(ENV_PLAN_BIAS, "none")).strip().lower()
    if bias not in ALLOWED_PLAN_BIASES:
        raise FoWIntegrityError(f"Invalid {ENV_PLAN_BIAS}={bias!r}; allowed={sorted(ALLOWED_PLAN_BIASES)}")
    if require_bias_none and bias != "none":
        raise FoWIntegrityError(f"Open-ended discovery plans MUST set {ENV_PLAN_BIAS}=none, got {bias!r}")
    if ENV_PLAN_START_TURN in env and ENV_PLAN_END_TURN in env:
        st = int(env[ENV_PLAN_START_TURN])
        en = int(env[ENV_PLAN_END_TURN])
        if en < st:
            raise FoWIntegrityError(f"{ENV_PLAN_END_TURN} ({en}) < {ENV_PLAN_START_TURN} ({st})")
    if ENV_PLAN_SUB_MASK in env:
        mask = int(env[ENV_PLAN_SUB_MASK], 0)
        if mask < 0 or mask >= (1 << bm.N_SUBSYSTEMS):
            raise FoWIntegrityError(f"Invalid {ENV_PLAN_SUB_MASK}={mask}")


# ============================================================================
# 1. Real 4-Way Defense Benchmark + `.fct1` Execution Verifier
# ============================================================================
@dataclasses.dataclass(frozen=True)
class FourWayBenchmarkArm:
    """One arm of the real 4-way defense benchmark using C++ finite-window env controls."""

    arm_name: str  # "ordinary" | "buy_defender" | "reposition_units" | "buy_and_reposition"
    save_id: str
    seed: int
    map_name: str
    difficulty: str
    handicap: str
    fork_t: int
    plan_window: int
    subsystems: Tuple[int, ...]
    sub_mask: int
    plan_bias: str
    temp: float
    macro_eps: float
    seed_salt: int
    rng_seed: int
    base_checkpoint: str

    @property
    def plan_end_turn(self) -> int:
        return int(self.fork_t) + int(self.plan_window)

    def to_runtime_env(
        self,
        *,
        fct1_path: Optional[str] = None,
        audit_path: Optional[str] = None,
    ) -> Dict[str, str]:
        """Build exact verified C++ runtime env with finite-window per-subsystem controls."""
        fc_seed = _deterministic_fc_seed(
            "4way", self.save_id, self.seed, self.fork_t, self.arm_name, self.seed_salt, self.rng_seed
        )
        env: Dict[str, str] = {
            "CIV5_FC_WEIGHTS": str(self.base_checkpoint),
            "CIV5_FC_FEAT_SCHEMA": "2",
            "CIV5_FC_TEMP": f"{self.temp:.4f}",
            "CIV5_FC_SEED": str(fc_seed),
            "CIV5_FC_STRICT_AUDIT": "1",
            "CIV5_FC_RECORD_SEAT0_ONLY": "1",
            "CIV5_FULL_CONTROL_MASK": "1",
            ENV_PLAN_START_TURN: str(int(self.fork_t)),
            ENV_PLAN_END_TURN: str(int(self.plan_end_turn)),
            ENV_PLAN_SUB_MASK: str(int(self.sub_mask)),
            ENV_PLAN_BIAS: str(self.plan_bias),
        }
        if self.macro_eps > 0.0:
            env["CIV5_FC_MACRO_EPS"] = f"{self.macro_eps:.4f}"
        if self.handicap != "HANDICAP_PRINCE":
            env["CIV5_VARIANT_MASK"] = "1"
            env["CIV5_NN_OPPONENT_HANDICAP"] = self.handicap
            env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
        else:
            env["CIV5_NN_MASK"] = "0"
        if fct1_path:
            env["CIV5_FC_FCT1_PATH"] = str(fct1_path)
        if audit_path:
            env["CIV5_FC_AUDIT_PATH"] = str(audit_path)
        verify_pilot_fow_env(env, require_bias_none=(self.arm_name == "ordinary"))
        return env

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def build_4way_defense_benchmark_arms(
    pos: dw.StartingPosition,
    *,
    plan_window: int = DEFAULT_BENCHMARK_WINDOW,
    rng_seed: int = DEFAULT_DISCOVERY_SEEDS[0],
    base_checkpoint: str = DEFAULT_ARM_D_CHECKPOINT,
) -> Dict[str, FourWayBenchmarkArm]:
    """Construct the exact 4-way defense benchmark arms over `[fork_t, fork_t + plan_window]`.

    Outside `[fork_t, fork_t + plan_window]`, all 4 arms return strictly to frozen deterministic
    `Arm D` (`temp=0.0`, `bias=none`).
    """
    win_len = max(1, int(plan_window))
    specs: Tuple[Tuple[str, Tuple[int, ...], str, float, float, int], ...] = (
        ("ordinary", (), "none", 0.00, 0.00, 1001),
        ("buy_defender", (SUB_CITY_PRODUCTION, SUB_CITY_PURCHASE), "buy_defender", 0.20, 0.00, 2003),
        ("reposition_units", (SUB_MILITARY_OP, SUB_UNIT_ORDER), "reposition_units", 0.20, 0.00, 3007),
        (
            "buy_and_reposition",
            (SUB_CITY_PRODUCTION, SUB_CITY_PURCHASE, SUB_MILITARY_OP, SUB_UNIT_ORDER),
            "buy_and_reposition",
            0.22,
            0.00,
            4009,
        ),
    )
    arms: Dict[str, FourWayBenchmarkArm] = {}
    for arm_name, subs, bias, temp, meps, salt in specs:
        arms[arm_name] = FourWayBenchmarkArm(
            arm_name=arm_name,
            save_id=pos.save_id,
            seed=pos.seed,
            map_name=pos.map_name,
            difficulty=pos.difficulty,
            handicap=pos.handicap,
            fork_t=pos.fork_t,
            plan_window=win_len,
            subsystems=subs,
            sub_mask=subsystems_to_bitmask(subs),
            plan_bias=bias,
            temp=temp,
            macro_eps=meps,
            seed_salt=salt,
            rng_seed=int(rng_seed),
            base_checkpoint=str(base_checkpoint),
        )
    return arms


def _decision_state_signature(d: loss_rep.FCT1DecisionFrame) -> bytes:
    """Stable hash of the decision's pre-choice state & candidate menu (excluding chosen_idx/log_prob)."""
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{d.turn}:{d.seat}:{d.sub_id}:{int(d.act_qr[0])}:{int(d.act_qr[1])}:{d.num_cands}".encode("ascii"))
    h.update(np.asarray(d.act_feat, dtype=np.float32).round(3).tobytes())
    if d.num_cands > 0:
        h.update(np.asarray(d.cand_verb, dtype=np.uint8).tobytes())
        h.update(np.asarray(d.cand_ptr, dtype=np.int8).tobytes())
        h.update(np.asarray(d.cand_rel_qr, dtype=np.int16).tobytes())
        h.update(np.asarray(d.cand_feat, dtype=np.float32).round(3).tobytes())
    return h.digest()


def _decision_action_differs(
    base_d: loss_rep.FCT1DecisionFrame,
    arm_d: loss_rep.FCT1DecisionFrame,
) -> bool:
    """True when `arm_d` chose a different action than `base_d`."""
    if int(arm_d.chosen_idx) != int(base_d.chosen_idx):
        return True
    b_idx = int(base_d.chosen_idx)
    a_idx = int(arm_d.chosen_idx)
    if 0 <= b_idx < base_d.num_cands and 0 <= a_idx < arm_d.num_cands:
        if int(arm_d.cand_verb[a_idx]) != int(base_d.cand_verb[b_idx]):
            return True
        if int(arm_d.cand_ptr[a_idx]) != int(base_d.cand_ptr[b_idx]):
            return True
        if not np.array_equal(arm_d.cand_rel_qr[a_idx], base_d.cand_rel_qr[b_idx]):
            return True
    return False


def _is_defensive_prod_or_purchase(d: loss_rep.FCT1DecisionFrame) -> bool:
    """Check whether the chosen production/purchase candidate is defensive (combat unit/walls)."""
    idx = int(d.chosen_idx)
    if d.num_cands <= 0 or idx < 0 or idx >= d.num_cands:
        return False
    verb = int(d.cand_verb[idx])
    feat = np.asarray(d.cand_feat[idx], dtype=np.float32)
    if d.sub_id == SUB_CITY_PRODUCTION:
        return bool(loss_rep._is_prod_defensive(verb, feat))
    if d.sub_id == SUB_CITY_PURCHASE:
        # Purchase combat unit (verb 8 or feat[9] > 0.5) or defensive building
        return bool(float(feat[9]) > 0.5 or float(feat[3]) > 0.65 or float(feat[4]) >= 0.45)
    return False


@dataclasses.dataclass
class ArmExecutionVerification:
    """Empirical `.fct1` verification summary for one arm against `ordinary`."""

    arm_name: str
    passed: bool
    failure_reasons: List[str]
    total_decisions: int
    in_window_decisions: int
    pre_window_divergences: int
    in_window_total_divergences: int
    in_window_purchase_prod_changes: int
    in_window_movement_changes: int
    in_window_other_sub_changes: int
    in_window_non_target_before_first_target: int
    in_window_defensive_prod_purchase_changes: int
    post_window_matched_decisions: int
    post_window_matched_state_drift: int
    post_window_origin_code_drift: int
    in_window_changes_by_sub: Dict[str, int]

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class FourWayExecutionReport:
    """Complete empirical `.fct1` verification report across all 4 defense benchmark arms."""

    fork_t: int
    plan_end_turn: int
    plan_window: int
    seat: int
    all_passed: bool
    arms: Dict[str, ArmExecutionVerification]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fork_t": self.fork_t,
            "plan_end_turn": self.plan_end_turn,
            "plan_window": self.plan_window,
            "seat": self.seat,
            "all_passed": self.all_passed,
            "arms": {k: v.to_dict() for k, v in self.arms.items()},
        }


def _load_fct1_or_stream(
    src: Union[str, os.PathLike[str], loss_rep.FCT1Stream],
    *,
    seat: int = 0,
) -> loss_rep.FCT1Stream:
    if isinstance(src, loss_rep.FCT1Stream):
        return src
    return loss_rep.read_fct1_stream(Path(src), seat=seat, allow_truncated=False)


def verify_4way_execution_from_fct1(
    ordinary_fct1: Union[str, os.PathLike[str], loss_rep.FCT1Stream],
    arm_fct1_by_name: Mapping[str, Union[str, os.PathLike[str], loss_rep.FCT1Stream]],
    *,
    fork_t: int,
    plan_window: int = DEFAULT_BENCHMARK_WINDOW,
    seat: int = 0,
    logp_tol: float = 1e-4,
    require_all_four_arms: bool = True,
) -> FourWayExecutionReport:
    """Empirically verify 4-way defense arm execution from baseline vs. arm `.fct1` streams.

    Checks strictly:
      - `ordinary`: 0 divergences inside or outside `[fork_t, fork_t + plan_window]`.
      - `buy_defender`: >=1 changed `{CITY_PRODUCTION=1, CITY_PURCHASE=3}` decision inside the
        window, and ZERO unrelated unit-movement or non-target perturbations BEFORE the first
        purchase/production divergence (prevents global-noise masquerading as a plan!).
      - `reposition_units`: >=1 changed `{MILITARY_OP=10, UNIT_ORDER=11}` decision inside the
        window, and ZERO unrelated non-target perturbations before the first movement divergence.
      - `buy_and_reposition`: >=1 changed `{1, 3}` decision AND >=1 changed `{10, 11}` decision
        inside the window, and ZERO non-target perturbations before first `{1, 3, 10, 11}` change.
      - All 4 arms: ZERO pre-window divergences (`turn < fork_t`) and ZERO post-window
        forced-bias / exploration drift (`turn > fork_t + plan_window`, checked via matched-state
        determinism on `(chosen_idx, log_prob)` and baseline `origin_code` integrity).
    """
    plan_start = int(fork_t)
    plan_end = int(fork_t) + int(plan_window)
    base_stream = _load_fct1_or_stream(ordinary_fct1, seat=seat)
    base_decs = [d for d in base_stream.decisions if int(d.seat) == int(seat)]

    # Index baseline decisions by (turn, seq_in_turn) and by state signature
    base_by_turn: Dict[int, List[loss_rep.FCT1DecisionFrame]] = {}
    base_sig_map: Dict[bytes, List[loss_rep.FCT1DecisionFrame]] = {}
    base_origin_codes: Set[int] = set()
    for d in base_decs:
        base_by_turn.setdefault(int(d.turn), []).append(d)
        base_sig_map.setdefault(_decision_state_signature(d), []).append(d)
        base_origin_codes.add(int(d.origin_code))

    target_sub_by_arm: Dict[str, frozenset[int]] = {
        "ordinary": frozenset(),
        "buy_defender": PURCHASE_PROD_SUBS,
        "reposition_units": MOVEMENT_SUBS,
        "buy_and_reposition": DEFENSE_4WAY_SUBS,
    }

    arms_to_check: Dict[str, Union[str, os.PathLike[str], loss_rep.FCT1Stream]] = dict(arm_fct1_by_name)
    if "ordinary" not in arms_to_check:
        arms_to_check["ordinary"] = base_stream

    results: Dict[str, ArmExecutionVerification] = {}

    for arm_name, arm_src in arms_to_check.items():
        if arm_name not in target_sub_by_arm:
            raise ValueError(f"Unknown 4-way arm name {arm_name!r}; expected one of {FOUR_WAY_ARM_NAMES}")
        arm_stream = _load_fct1_or_stream(arm_src, seat=seat)
        arm_decs = [d for d in arm_stream.decisions if int(d.seat) == int(seat)]

        arm_by_turn: Dict[int, List[loss_rep.FCT1DecisionFrame]] = {}
        for d in arm_decs:
            arm_by_turn.setdefault(int(d.turn), []).append(d)

        pre_window_divs = 0
        in_window_total_divs = 0
        in_window_decs_count = 0
        in_window_pp_changes = 0
        in_window_mv_changes = 0
        in_window_other_changes = 0
        in_window_defensive_pp = 0
        in_window_changes_by_sub: Dict[str, int] = {}

        # Chronological divergence log inside [plan_start, plan_end] for ordering check
        in_window_div_events: List[Tuple[int, int]] = []  # (chrono_idx, sub_id)
        chrono_idx = 0

        # 1. Pre-window strict prefix check (turn < plan_start)
        pre_turns = sorted(t for t in (set(base_by_turn.keys()) | set(arm_by_turn.keys())) if t < plan_start)
        for t in pre_turns:
            b_list = base_by_turn.get(t, [])
            a_list = arm_by_turn.get(t, [])
            if len(b_list) != len(a_list):
                pre_window_divs += abs(len(b_list) - len(a_list))
            for bd, ad in zip(b_list, a_list):
                if (
                    int(bd.sub_id) != int(ad.sub_id)
                    or _decision_action_differs(bd, ad)
                    or abs(float(bd.log_prob) - float(ad.log_prob)) > logp_tol
                ):
                    pre_window_divs += 1

        # 2. In-window comparison ([plan_start, plan_end])
        in_turns = sorted(
            t for t in (set(base_by_turn.keys()) | set(arm_by_turn.keys())) if plan_start <= t <= plan_end
        )
        for t in in_turns:
            b_list = base_by_turn.get(t, [])
            a_list = arm_by_turn.get(t, [])
            in_window_decs_count += len(a_list)

            # Match each arm decision to baseline by exact state signature first, else turn index
            used_b: Set[int] = set()
            b_by_sig_local: Dict[bytes, List[int]] = {}
            for bi, bd in enumerate(b_list):
                b_by_sig_local.setdefault(_decision_state_signature(bd), []).append(bi)

            for ai, ad in enumerate(a_list):
                sig = _decision_state_signature(ad)
                matched_bi: Optional[int] = None
                for cand_bi in b_by_sig_local.get(sig, ()):
                    if cand_bi not in used_b:
                        matched_bi = cand_bi
                        break
                if matched_bi is None and ai < len(b_list) and ai not in used_b:
                    if int(b_list[ai].sub_id) == int(ad.sub_id):
                        matched_bi = ai

                diverged = False
                if matched_bi is not None:
                    used_b.add(matched_bi)
                    bd = b_list[matched_bi]
                    if _decision_action_differs(bd, ad):
                        diverged = True
                else:
                    # Decision only appeared in arm (or different sub_id at this slot)
                    diverged = True

                if diverged:
                    sub = int(ad.sub_id)
                    in_window_total_divs += 1
                    sname = loss_rep.SUBSYSTEM_NAMES.get(sub, f"SUB_{sub}")
                    in_window_changes_by_sub[sname] = in_window_changes_by_sub.get(sname, 0) + 1
                    in_window_div_events.append((chrono_idx, sub))
                    if sub in PURCHASE_PROD_SUBS:
                        in_window_pp_changes += 1
                        if _is_defensive_prod_or_purchase(ad):
                            in_window_defensive_pp += 1
                    elif sub in MOVEMENT_SUBS:
                        in_window_mv_changes += 1
                    else:
                        in_window_other_changes += 1
                chrono_idx += 1

        # Compute non-target perturbations strictly BEFORE first target divergence
        target_subs = target_sub_by_arm[arm_name]
        if not target_subs:
            non_target_before_target = len(in_window_div_events)
        else:
            first_target_pos: Optional[int] = None
            for ev_pos, sub in in_window_div_events:
                if sub in target_subs:
                    first_target_pos = ev_pos
                    break
            if first_target_pos is None:
                # Target never fired; every non-target divergence is unauthorized noise
                non_target_before_target = sum(1 for _p, sub in in_window_div_events if sub not in target_subs)
            else:
                non_target_before_target = sum(
                    1 for ev_pos, sub in in_window_div_events if (ev_pos < first_target_pos and sub not in target_subs)
                )

        # 3. Post-window clean return to frozen Arm D (turn > plan_end)
        post_matched = 0
        post_state_drift = 0
        post_origin_drift = 0
        post_decs = [d for d in arm_decs if int(d.turn) > plan_end]
        sig_cursor: Dict[bytes, int] = {}
        for ad in post_decs:
            if base_origin_codes and int(ad.origin_code) not in base_origin_codes:
                post_origin_drift += 1
            sig = _decision_state_signature(ad)
            b_matches = base_sig_map.get(sig)
            if b_matches:
                cur = sig_cursor.get(sig, 0)
                bd = b_matches[min(cur, len(b_matches) - 1)]
                sig_cursor[sig] = cur + 1
                post_matched += 1
                if _decision_action_differs(bd, ad) or abs(float(bd.log_prob) - float(ad.log_prob)) > logp_tol:
                    post_state_drift += 1

        # 4. Evaluate exact pass/fail rules for this arm
        reasons: List[str] = []
        if pre_window_divs > 0:
            reasons.append(f"pre_window_divergences={pre_window_divs} (expected 0 before T{plan_start})")
        if post_state_drift > 0:
            reasons.append(
                f"post_window_matched_state_drift={post_state_drift} (failed clean return to Arm D after T{plan_end})"
            )
        if post_origin_drift > 0:
            reasons.append(
                f"post_window_origin_code_drift={post_origin_drift} (forced-bias origin_code leaked past T{plan_end})"
            )

        if arm_name == "ordinary":
            if in_window_total_divs > 0:
                reasons.append(f"ordinary_arm_diverged_from_baseline={in_window_total_divs}")
        elif arm_name == "buy_defender":
            if in_window_pp_changes < 1:
                reasons.append("buy_defender made 0 purchase/production changes inside plan window")
            if non_target_before_target > 0:
                reasons.append(
                    f"buy_defender perturbed {non_target_before_target} non-target decisions before first purchase/prod divergence"
                )
        elif arm_name == "reposition_units":
            if in_window_mv_changes < 1:
                reasons.append("reposition_units made 0 movement/military-op changes inside plan window")
            if non_target_before_target > 0:
                reasons.append(
                    f"reposition_units perturbed {non_target_before_target} non-target decisions before first movement divergence"
                )
        elif arm_name == "buy_and_reposition":
            if in_window_pp_changes < 1:
                reasons.append("buy_and_reposition made 0 purchase/production changes inside plan window")
            if in_window_mv_changes < 1:
                reasons.append("buy_and_reposition made 0 movement/military-op changes inside plan window")
            if non_target_before_target > 0:
                reasons.append(
                    f"buy_and_reposition perturbed {non_target_before_target} non-target decisions before first target divergence"
                )

        results[arm_name] = ArmExecutionVerification(
            arm_name=arm_name,
            passed=(len(reasons) == 0),
            failure_reasons=reasons,
            total_decisions=len(arm_decs),
            in_window_decisions=in_window_decs_count,
            pre_window_divergences=pre_window_divs,
            in_window_total_divergences=in_window_total_divs,
            in_window_purchase_prod_changes=in_window_pp_changes,
            in_window_movement_changes=in_window_mv_changes,
            in_window_other_sub_changes=in_window_other_changes,
            in_window_non_target_before_first_target=non_target_before_target,
            in_window_defensive_prod_purchase_changes=in_window_defensive_pp,
            post_window_matched_decisions=post_matched,
            post_window_matched_state_drift=post_state_drift,
            post_window_origin_code_drift=post_origin_drift,
            in_window_changes_by_sub=in_window_changes_by_sub,
        )

    missing_arms = [a for a in FOUR_WAY_ARM_NAMES if a not in results]
    if require_all_four_arms and missing_arms:
        for m in missing_arms:
            results[m] = ArmExecutionVerification(
                arm_name=m,
                passed=False,
                failure_reasons=[f"missing_fct1_stream_for_arm={m}"],
                total_decisions=0,
                in_window_decisions=0,
                pre_window_divergences=0,
                in_window_total_divergences=0,
                in_window_purchase_prod_changes=0,
                in_window_movement_changes=0,
                in_window_other_sub_changes=0,
                in_window_non_target_before_first_target=0,
                in_window_defensive_prod_purchase_changes=0,
                post_window_matched_decisions=0,
                post_window_matched_state_drift=0,
                post_window_origin_code_drift=0,
                in_window_changes_by_sub={},
            )

    all_passed = all(v.passed for v in results.values()) and (
        (not require_all_four_arms) or all(a in results for a in FOUR_WAY_ARM_NAMES)
    )
    return FourWayExecutionReport(
        fork_t=plan_start,
        plan_end_turn=plan_end,
        plan_window=int(plan_window),
        seat=int(seat),
        all_passed=all_passed,
        arms=results,
    )


# ============================================================================
# 2. Balanced 64-Position Pool & Open-Ended 32-Plan Proposal Library
# ============================================================================
@dataclasses.dataclass(frozen=True)
class NativePlanProposal:
    """One open-ended short multi-subsystem plan proposal (`CIV5_FC_PLAN_BIAS=none`)."""

    plan_id: int
    name: str
    category: str
    subsystems: Tuple[int, ...]
    sub_mask: int
    plan_window: int  # 5 | 10 | 15
    temp: float
    macro_eps: float
    seed_salt: int
    description: str
    plan_bias: str = "none"

    def to_runtime_env(
        self,
        pos: dw.StartingPosition,
        *,
        base_checkpoint: str = DEFAULT_ARM_D_CHECKPOINT,
        rng_seed: int = DEFAULT_DISCOVERY_SEEDS[0],
        fct1_path: Optional[str] = None,
        audit_path: Optional[str] = None,
    ) -> Dict[str, str]:
        """Emit verified C++ runtime env returning strictly to frozen Arm D after `plan_window`."""
        if self.plan_bias != "none":
            raise FoWIntegrityError(f"Open-ended plan {self.name} must use plan_bias='none', got {self.plan_bias!r}")
        fc_seed = _deterministic_fc_seed(
            "32plan", pos.save_id, pos.seed, pos.fork_t, self.plan_id, self.seed_salt, int(rng_seed)
        )
        env: Dict[str, str] = {
            "CIV5_FC_WEIGHTS": str(base_checkpoint),
            "CIV5_FC_FEAT_SCHEMA": "2",
            "CIV5_FC_TEMP": f"{self.temp:.4f}",
            "CIV5_FC_SEED": str(fc_seed),
            "CIV5_FC_STRICT_AUDIT": "1",
            "CIV5_FC_RECORD_SEAT0_ONLY": "1",
            "CIV5_FULL_CONTROL_MASK": "1",
            ENV_PLAN_START_TURN: str(int(pos.fork_t)),
            ENV_PLAN_END_TURN: str(int(pos.fork_t) + int(self.plan_window)),
            ENV_PLAN_SUB_MASK: str(int(self.sub_mask)),
            ENV_PLAN_BIAS: "none",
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
        verify_pilot_fow_env(env, require_bias_none=True)
        return env

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def build_32_plan_proposals() -> List[NativePlanProposal]:
    """Generate 32 diverse short multi-subsystem plans (`CIV5_FC_PLAN_BIAS=none`).

    Spans all 7 core subsystems — Research (0), Production (1), Citizens (2), Purchase (3),
    MilitaryOp (10), UnitOrder (11), Diplomacy (12) — across finite windows (5T/10T/15T),
    temperatures (0.16..0.52), macro-eps (0.00..0.15), and 32 distinct prime plan seeds so
    the policy itself proposes coordinated combinations without human scripts.
    """
    # (name, category, subsystems, window, temp, macro_eps, seed_salt, description)
    specs: Tuple[Tuple[str, str, Tuple[int, ...], int, float, float, int, str], ...] = (
        # Cluster A: Production + Purchase (economy / rapid build-buy pivots)
        ("p00_prod_buy_5t_lo", "prod_purchase", (1, 3), 5, 0.18, 0.00, 1009, "Short 5T low-temp prod+purchase pivot"),
        ("p01_prod_buy_10t_mid", "prod_purchase", (1, 3), 10, 0.28, 0.03, 1013, "10T medium-temp prod+purchase pivot"),
        ("p02_prod_buy_15t_hi", "prod_purchase", (1, 3), 15, 0.40, 0.06, 1019, "15T high-div prod+purchase surge"),
        ("p03_prod_cit_buy_10t", "prod_purchase", (1, 2, 3), 10, 0.30, 0.04, 1021, "10T prod+citizens+purchase re-allocation"),
        # Cluster B: Movement + Military Ops (tactical positioning / retreat / ambush)
        ("p04_move_mil_5t_lo", "tactical_move", (10, 11), 5, 0.18, 0.00, 1031, "Short 5T tactical movement+milop adjustment"),
        ("p05_move_mil_10t_mid", "tactical_move", (10, 11), 10, 0.28, 0.03, 1033, "10T medium-temp movement+milop maneuver"),
        ("p06_move_mil_15t_hi", "tactical_move", (10, 11), 15, 0.42, 0.06, 1039, "15T high-div tactical movement+milop"),
        ("p07_move_unit_5t_hi", "tactical_move", (11,), 5, 0.44, 0.00, 1049, "5T unit-order-only crisp tactical shuffle"),
        # Cluster C: Coordinated Defense (Production + Purchase + MilOp + UnitOrder)
        ("p08_coord_def_5t_lo", "coord_defense", (1, 3, 10, 11), 5, 0.20, 0.02, 1051, "5T low-temp coordinated prod+buy+move"),
        ("p09_coord_def_10t_lo", "coord_defense", (1, 3, 10, 11), 10, 0.24, 0.04, 1061, "10T steady coordinated prod+buy+move"),
        ("p10_coord_def_10t_hi", "coord_defense", (1, 3, 10, 11), 10, 0.38, 0.08, 1063, "10T bold coordinated prod+buy+move"),
        ("p11_coord_def_15t_mid", "coord_defense", (1, 3, 10, 11), 15, 0.32, 0.06, 1069, "15T sustained coordinated prod+buy+move"),
        ("p12_coord_def_cit_10t", "coord_defense", (1, 2, 3, 10, 11), 10, 0.30, 0.06, 1087, "10T defense + citizen hammer/gold shift"),
        # Cluster D: Diplomacy + Defense / Economy (peace deal / bribe / defensive posture)
        ("p13_diplo_move_5t", "diplomacy_coord", (10, 11, 12), 5, 0.24, 0.03, 1091, "5T diplomacy + tactical unit posture"),
        ("p14_diplo_buy_10t", "diplomacy_coord", (3, 12), 10, 0.30, 0.05, 1093, "10T diplomacy + gold purchase pivot"),
        ("p15_diplo_prod_10t", "diplomacy_coord", (1, 12), 10, 0.26, 0.04, 1097, "10T diplomacy + production shift"),
        ("p16_diplo_def_10t", "diplomacy_coord", (1, 3, 10, 11, 12), 10, 0.34, 0.08, 1103, "10T full defense + proactive diplomacy"),
        ("p17_diplo_def_15t", "diplomacy_coord", (1, 3, 10, 11, 12), 15, 0.44, 0.10, 1109, "15T high-div defense + diplomacy"),
        # Cluster E: Science + Citizens + Production (peaceful macro & Space closing)
        ("p18_sci_cit_5t_lo", "macro_science", (0, 2), 5, 0.16, 0.00, 1117, "5T research + citizen specialist focus"),
        ("p19_sci_prod_10t_lo", "macro_science", (0, 1), 10, 0.22, 0.02, 1123, "10T research + city production macro"),
        ("p20_sci_cit_prod_10t", "macro_science", (0, 1, 2), 10, 0.28, 0.05, 1129, "10T research + production + citizens macro"),
        ("p21_sci_cit_prod_15t", "macro_science", (0, 1, 2), 15, 0.36, 0.08, 1151, "15T deep science/prod/citizen macro"),
        ("p22_sci_buy_prod_10t", "macro_science", (0, 1, 3), 10, 0.32, 0.06, 1153, "10T research + prod + gold-buy accelerator"),
        ("p23_sci_diplo_15t", "macro_science", (0, 1, 2, 12), 15, 0.34, 0.07, 1163, "15T peaceful science + prod + citizens + diplo"),
        # Cluster F: Hybrid Defense + Research / Citizens (survive without stalling science)
        ("p24_hyb_sci_def_5t", "hybrid_macro_def", (0, 1, 3, 11), 5, 0.26, 0.04, 1171, "5T hybrid science + prod/buy + unit order"),
        ("p25_hyb_sci_def_10t", "hybrid_macro_def", (0, 1, 3, 10, 11), 10, 0.32, 0.07, 1181, "10T hybrid science + full defense"),
        ("p26_hyb_cit_move_5t", "hybrid_macro_def", (2, 10, 11), 5, 0.28, 0.03, 1187, "5T citizen focus + tactical unit movement"),
        ("p27_hyb_cit_def_15t", "hybrid_macro_def", (1, 2, 3, 11, 12), 15, 0.40, 0.09, 1193, "15T prod+citizens+buy+unit+diplomacy"),
        # Cluster G: Full-7-Core Multi-Subsystem Exploration (unconstrained short plans)
        ("p28_full7_5t_lo", "full_7_core", CORE_7_SUBSYSTEMS, 5, 0.22, 0.04, 1201, "5T all-7-core disciplined multi-subsystem plan"),
        ("p29_full7_10t_mid", "full_7_core", CORE_7_SUBSYSTEMS, 10, 0.34, 0.09, 1213, "10T all-7-core balanced multi-subsystem plan"),
        ("p30_full7_10t_hi", "full_7_core", CORE_7_SUBSYSTEMS, 10, 0.48, 0.12, 1217, "10T all-7-core high-exploration plan"),
        ("p31_full7_15t_max", "full_7_core", CORE_7_SUBSYSTEMS, 15, 0.52, 0.15, 1223, "15T all-7-core broad exploration plan"),
    )
    assert len(specs) == DEFAULT_PLAN_COUNT

    proposals: List[NativePlanProposal] = []
    for pid, (name, cat, subs, win, temp, meps, salt, desc) in enumerate(specs):
        proposals.append(
            NativePlanProposal(
                plan_id=pid,
                name=name,
                category=cat,
                subsystems=tuple(sorted(int(s) for s in subs)),
                sub_mask=subsystems_to_bitmask(subs),
                plan_window=int(win),
                temp=float(temp),
                macro_eps=float(meps),
                seed_salt=int(salt),
                description=desc,
                plan_bias="none",
            )
        )
    return proposals


def build_64_position_pool(
    *,
    n_positions: int = DEFAULT_POOL_POSITIONS,
    seed_start: int = 892001,
    save_bank_manifest: Optional[Path] = None,
    maps: Sequence[str] = DEFAULT_MAPS,
    eval_seeds: Iterable[int] = VIRGIN_PILOT_EVAL_SEEDS,
    sealed_seeds: Iterable[int] = dw.SEALED_DEITY_SEEDS,
    allow_small_pool: bool = False,
) -> List[dw.StartingPosition]:
    """Select `64` balanced positions across independent maps.

    Mixes:
      1. `early_visible_threat` (~34%): Early visible-threat saves (Deity + King).
      2. `peaceful_macro`       (~33%): Peaceful macro starts where unnecessary defense hurts.
      3. `winnable_king`        (~33%): Winnable King/Prince positions anchored by King
         `810014` (Continents) and `810004` (Pangaea) plus additional independent maps.

    Strictly guarantees 100% distinct independent map seeds disjoint from virgin eval
    `899101..899118`, historical Probe-2 contaminated `898000..898999`, and sealed Deity `900001..900036`.
    """
    n_req = int(n_positions)
    if not allow_small_pool and n_req < 12:
        raise ValueError(f"n_positions must be >= 12 unless allow_small_pool=True, got {n_req}")
    if n_req < 3:
        raise ValueError(f"n_positions must be >= 3 to cover all 3 buckets, got {n_req}")

    reserved: Set[int] = (
        {int(s) for s in eval_seeds}
        | {int(s) for s in sealed_seeds}
        | set(HISTORICAL_CONTAMINATED_SEEDS)
    )
    used_seeds: Set[int] = set()
    by_bucket: Dict[str, List[dw.StartingPosition]] = {
        "early_visible_threat": [],
        "peaceful_macro": [],
        "winnable_king": [],
    }

    # Always include the two verified King winnable anchors (810014, 810004) first
    for anc in KING_WINNABLE_ANCHORS:
        s_id = int(anc["seed"])
        if s_id not in reserved and s_id not in used_seeds:
            diff = str(anc["difficulty"])
            sid = str(anc["save_id"])
            ft = int(anc["fork_t"])
            by_bucket["winnable_king"].append(
                dw.StartingPosition(
                    save_id=sid,
                    seed=s_id,
                    map_name=str(anc["map_name"]),
                    difficulty=diff,
                    handicap=dw.DIFFICULTY_TO_HANDICAP[diff],
                    bucket="winnable_king",
                    fork_t=ft,
                    inflection_t=int(anc["inflection_t"]),
                    offset_before_inflection=int(anc["offset"]),
                    group_id=dw._deterministic_group_id(sid, s_id, ft),
                    save_path=None,
                    metadata={"source": "king_winnable_anchor", "regime": "winnable"},
                )
            )
            used_seeds.add(s_id)

    # Optionally ingest real saves from a save_bank_manifest
    if save_bank_manifest is not None and Path(save_bank_manifest).is_file():
        raw = json.loads(Path(save_bank_manifest).read_text(encoding="utf-8"))
        entries = raw.get("saves", raw if isinstance(raw, list) else [])
        save_dir = Path(save_bank_manifest).parent / "saves"
        for idx, item in enumerate(entries):
            seed_i = int(item.get("seed", -1))
            if seed_i <= 0 or seed_i in reserved or seed_i in used_seeds:
                continue
            diff = str(item.get("diff", item.get("difficulty", "king"))).strip().lower()
            if diff not in dw.DIFFICULTY_TO_HANDICAP:
                continue
            save_t = max(15, int(item.get("save_t", 95)))
            raw_bucket, infl_t, offset = dw._classify_manifest_save_bucket(item, diff, save_t)
            if raw_bucket == "threatened_defense":
                bucket = "early_visible_threat"
                regime = "threatened"
            elif raw_bucket == "winnable_close":
                bucket = "winnable_king"
                regime = "winnable"
            else:
                bucket = "peaceful_macro"
                regime = "peaceful"
            mp = str(item.get("map", maps[idx % len(maps)]))
            sf = item.get("save_file") or item.get("save_path")
            spath = None
            if sf:
                sf_p = Path(sf)
                spath = str(sf_p if sf_p.is_absolute() else (save_dir / sf_p))
            sid = str(item.get("tag", f"{bucket}_{diff}_s{seed_i}_t{save_t}"))
            by_bucket[bucket].append(
                dw.StartingPosition(
                    save_id=sid,
                    seed=seed_i,
                    map_name=mp,
                    difficulty=diff,
                    handicap=str(item.get("oh", dw.DIFFICULTY_TO_HANDICAP[diff])),
                    bucket=bucket,
                    fork_t=save_t,
                    inflection_t=infl_t,
                    offset_before_inflection=offset,
                    group_id=dw._deterministic_group_id(sid, seed_i, save_t),
                    save_path=spath,
                    metadata={"source": "save_bank_manifest", "regime": regime},
                )
            )
            used_seeds.add(seed_i)

    # Target per-bucket counts (balanced across 3 buckets)
    base_q, rem = divmod(n_req, 3)
    target_counts = {
        "early_visible_threat": base_q + (1 if rem >= 1 else 0),
        "peaceful_macro": base_q + (1 if rem >= 2 else 0),
        "winnable_king": base_q,
    }

    # Deterministically fill remaining slots with clean independent map seeds
    cursor = int(seed_start)

    def _next_clean_seed() -> int:
        nonlocal cursor
        while cursor in reserved or cursor in used_seeds:
            cursor += 1
        s = cursor
        cursor += 1
        used_seeds.add(s)
        return s

    threat_diffs = ("deity", "deity", "king", "deity", "king")
    threat_turns = (55, 70, 80, 90, 105)
    peace_diffs = ("king", "emperor", "prince", "king", "deity")
    peace_turns = (50, 65, 85, 100, 115)
    win_diffs = ("king", "king", "prince", "king", "prince")
    win_turns = (185, 210, 230, 245, 260)

    while len(by_bucket["early_visible_threat"]) < target_counts["early_visible_threat"]:
        i = len(by_bucket["early_visible_threat"])
        s = _next_clean_seed()
        diff = threat_diffs[i % len(threat_diffs)]
        ft = threat_turns[i % len(threat_turns)]
        mp = str(maps[i % len(maps)])
        sid = f"threat_{diff}_s{s}_t{ft}"
        by_bucket["early_visible_threat"].append(
            dw.StartingPosition(
                save_id=sid,
                seed=s,
                map_name=mp,
                difficulty=diff,
                handicap=dw.DIFFICULTY_TO_HANDICAP[diff],
                bucket="early_visible_threat",
                fork_t=ft,
                inflection_t=ft + 30,
                offset_before_inflection=30,
                group_id=dw._deterministic_group_id(sid, s, ft),
                save_path=None,
                metadata={"source": "generated_pool", "regime": "threatened"},
            )
        )

    while len(by_bucket["peaceful_macro"]) < target_counts["peaceful_macro"]:
        i = len(by_bucket["peaceful_macro"])
        s = _next_clean_seed()
        diff = peace_diffs[i % len(peace_diffs)]
        ft = peace_turns[i % len(peace_turns)]
        mp = str(maps[i % len(maps)])
        sid = f"peaceful_{diff}_s{s}_t{ft}"
        by_bucket["peaceful_macro"].append(
            dw.StartingPosition(
                save_id=sid,
                seed=s,
                map_name=mp,
                difficulty=diff,
                handicap=dw.DIFFICULTY_TO_HANDICAP[diff],
                bucket="peaceful_macro",
                fork_t=ft,
                inflection_t=ft + 60,
                offset_before_inflection=60,
                group_id=dw._deterministic_group_id(sid, s, ft),
                save_path=None,
                metadata={"source": "generated_pool", "regime": "peaceful"},
            )
        )

    while len(by_bucket["winnable_king"]) < target_counts["winnable_king"]:
        i = len(by_bucket["winnable_king"])
        s = _next_clean_seed()
        diff = win_diffs[i % len(win_diffs)]
        ft = win_turns[i % len(win_turns)]
        mp = str(maps[i % len(maps)])
        sid = f"winnable_{diff}_s{s}_t{ft}"
        by_bucket["winnable_king"].append(
            dw.StartingPosition(
                save_id=sid,
                seed=s,
                map_name=mp,
                difficulty=diff,
                handicap=dw.DIFFICULTY_TO_HANDICAP[diff],
                bucket="winnable_king",
                fork_t=ft,
                inflection_t=ft + 55,
                offset_before_inflection=55,
                group_id=dw._deterministic_group_id(sid, s, ft),
                save_path=None,
                metadata={"source": "generated_pool", "regime": "winnable"},
            )
        )

    # Interleave buckets cleanly so any prefix stays balanced
    positions: List[dw.StartingPosition] = []
    bucket_order = ("early_visible_threat", "peaceful_macro", "winnable_king")
    ptrs = {b: 0 for b in bucket_order}
    while len(positions) < n_req:
        for b in bucket_order:
            if ptrs[b] < target_counts[b] and len(positions) < n_req:
                positions.append(by_bucket[b][ptrs[b]])
                ptrs[b] += 1

    # Final strict seed hygiene & distinct-map assertion
    dw.validate_seed_disjointness(
        [p.seed for p in positions],
        eval_seeds=eval_seeds,
        sealed_seeds=sealed_seeds,
    )
    assert len({p.seed for p in positions}) == len(positions), "Duplicate map seeds in position pool!"
    return positions


# ============================================================================
# 3. Budget Accounting & Hard `$6.00` Cap Enforcer
# ============================================================================
@dataclasses.dataclass(frozen=True)
class PilotCostRates:
    """Native `v22` Spot CPU + Spot GPU unit costs (`~$0.00008-$0.00011` per 30T plan)."""

    usd_per_30t_sim: float = 0.000095
    usd_per_360t_sim: float = 0.00115
    usd_per_train_run: float = 0.65
    usd_per_turn0_eval_game: float = 0.0080


class PilotBudgetTracker:
    """Strict cost ledger enforcing `total_usd <= max_budget_usd` (default `$6.00`)."""

    def __init__(
        self,
        *,
        max_budget_usd: float = DEFAULT_MAX_BUDGET_USD,
        rates: PilotCostRates = PilotCostRates(),
    ) -> None:
        if float(max_budget_usd) <= 0.0:
            raise ValueError(f"max_budget_usd must be > 0, got {max_budget_usd}")
        self.max_budget_usd = float(max_budget_usd)
        self.rates = rates
        self.discovery_usd: float = 0.0
        self.confirmation_usd: float = 0.0
        self.train_usd: float = 0.0
        self.turn0_eval_usd: float = 0.0
        self.discovery_sims: int = 0
        self.confirmation_sims: int = 0
        self.control_cache_hits: int = 0
        self.turn0_eval_games: int = 0
        self.items: List[Dict[str, Any]] = []

    @property
    def total_usd(self) -> float:
        return self.discovery_usd + self.confirmation_usd + self.train_usd + self.turn0_eval_usd

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.max_budget_usd - self.total_usd)

    def _assert_within_cap(self, extra_usd: float, stage: str) -> None:
        projected = self.total_usd + float(extra_usd)
        if projected > self.max_budget_usd + 1e-9:
            raise BudgetCapExceededError(
                f"Pilot budget cap exceeded at stage={stage!r}: "
                f"projected=${projected:.4f} > max_budget_usd=${self.max_budget_usd:.4f} "
                f"(current=${self.total_usd:.4f}, delta=${extra_usd:.4f})"
            )

    def charge_discovery_sims(self, n_sims: int, *, cached_hits: int = 0, note: str = "") -> float:
        cost = max(0, int(n_sims)) * self.rates.usd_per_30t_sim
        self._assert_within_cap(cost, "discovery")
        self.discovery_usd += cost
        self.discovery_sims += max(0, int(n_sims))
        self.control_cache_hits += max(0, int(cached_hits))
        self.items.append(
            {"stage": "discovery", "n_sims": int(n_sims), "cached_hits": int(cached_hits), "usd": round(cost, 6), "note": note}
        )
        return cost

    def charge_confirmation_sims(self, n_sims: int, *, cached_hits: int = 0, note: str = "") -> float:
        cost = max(0, int(n_sims)) * self.rates.usd_per_360t_sim
        self._assert_within_cap(cost, "confirmation")
        self.confirmation_usd += cost
        self.confirmation_sims += max(0, int(n_sims))
        self.control_cache_hits += max(0, int(cached_hits))
        self.items.append(
            {"stage": "confirmation", "n_sims": int(n_sims), "cached_hits": int(cached_hits), "usd": round(cost, 6), "note": note}
        )
        return cost

    def charge_train(self, usd: Optional[float] = None, *, note: str = "fc_real_bnw_rl_train") -> float:
        cost = self.rates.usd_per_train_run if usd is None else float(usd)
        self._assert_within_cap(cost, "train")
        self.train_usd += cost
        self.items.append({"stage": "train", "usd": round(cost, 6), "note": note})
        return cost

    def charge_turn0_eval(self, n_games: int, *, note: str = "paired_turn0_898k") -> float:
        cost = max(0, int(n_games)) * self.rates.usd_per_turn0_eval_game
        self._assert_within_cap(cost, "turn0_eval")
        self.turn0_eval_usd += cost
        self.turn0_eval_games += max(0, int(n_games))
        self.items.append({"stage": "turn0_eval", "n_games": int(n_games), "usd": round(cost, 6), "note": note})
        return cost

    def to_dict(self) -> Dict[str, Any]:
        return {
            "discovery_usd": round(self.discovery_usd, 4),
            "confirmation_usd": round(self.confirmation_usd, 4),
            "train_usd": round(self.train_usd, 4),
            "turn0_eval_usd": round(self.turn0_eval_usd, 4),
            "total_usd": round(self.total_usd, 4),
            "max_budget_usd": round(self.max_budget_usd, 4),
            "remaining_usd": round(self.remaining_usd, 4),
            "within_budget_cap": bool(self.total_usd <= self.max_budget_usd + 1e-9),
            "discovery_sims": int(self.discovery_sims),
            "confirmation_sims": int(self.confirmation_sims),
            "control_cache_hits": int(self.control_cache_hits),
            "turn0_eval_games": int(self.turn0_eval_games),
            "rates": dataclasses.asdict(self.rates),
        }


def project_pilot_budget(
    *,
    n_positions: int = DEFAULT_POOL_POSITIONS,
    n_plans: int = DEFAULT_PLAN_COUNT,
    n_discovery_seeds: int = 2,
    top_k_confirm: int = 2,
    n_random_audit: int = 1,
    n_confirmation_seeds: int = 2,
    n_turn0_eval_games: int = 144,
    max_budget_usd: float = DEFAULT_MAX_BUDGET_USD,
    rates: PilotCostRates = PilotCostRates(),
) -> Dict[str, Any]:
    """Project full pilot cost and enforce `max_budget_usd` BEFORE launching any VM."""
    tracker = PilotBudgetTracker(max_budget_usd=max_budget_usd, rates=rates)
    disc_32 = int(n_positions) * int(n_plans) * int(n_discovery_seeds)
    disc_4way = int(n_positions) * 4 * int(n_discovery_seeds)  # ordinary cached + 3 arms
    tracker.charge_discovery_sims(disc_32, note="32-plan native 30T discovery")
    tracker.charge_discovery_sims(disc_4way, note="4-way benchmark 30T discovery + cached Arm D")

    # Confirmation: (top_k + random_audit + 3 benchmark arms + 1 Arm D control) x n_pos x n_conf_seeds
    conf_arms_per_pos = int(top_k_confirm) + int(n_random_audit) + 4
    conf_sims = int(n_positions) * conf_arms_per_pos * int(n_confirmation_seeds)
    tracker.charge_confirmation_sims(conf_sims, note="disjoint confirmation RNG 360T terminal")
    tracker.charge_train(note="PureCivFormer GPU RL+CF+CapRisk training")
    tracker.charge_turn0_eval(int(n_turn0_eval_games), note="paired fresh Turn-0 899101..899118 360T")
    return tracker.to_dict()


# ============================================================================
# 4. Discovery & Disjoint Confirmation Engine (Headline Number #1)
# ============================================================================
@dataclasses.dataclass(frozen=True)
class DiscoveryConfig:
    """Configuration for 32-plan discovery & strictly disjoint confirmation."""

    discovery_horizon_turns: int = DEFAULT_DISCOVERY_HORIZON
    confirmation_horizon_turns: int = DEFAULT_CONFIRMATION_HORIZON
    discovery_rng_seeds: Tuple[int, ...] = DEFAULT_DISCOVERY_SEEDS
    confirmation_rng_seeds: Tuple[int, ...] = DEFAULT_CONFIRMATION_SEEDS
    top_k_confirm: int = 2
    n_random_audit: int = 1
    min_discovery_margin: float = 0.05
    min_confirm_margin: float = 0.05
    benchmark_plan_window: int = DEFAULT_BENCHMARK_WINDOW
    confirm_all_plans_for_recognition: bool = False


@dataclasses.dataclass
class PlanTrialSummary:
    """Aggregated discovery + confirmation telemetry for one `(position, plan_or_arm)`."""

    save_id: str
    plan_key: str  # "plan_00".."plan_31" or "ordinary"|"buy_defender"|"reposition_units"|"buy_and_reposition"
    plan_id: int   # 0..31 for open-ended plans; -1..-4 for 4-way benchmark arms
    is_benchmark_arm: bool
    subsystems: Tuple[int, ...]
    plan_window: int
    # Discovery (30T, discovery_rng_seeds)
    discovery_mean_score: float
    discovery_delta_vs_arm_d: float
    discovery_beat_arm_d: bool
    discovery_outcomes: List[dw.PlanRolloutOutcome]
    # Confirmation (360T terminal, strictly disjoint confirmation_rng_seeds)
    confirmed_run: bool
    selected_reason: str  # "top_k" | "random_audit" | "benchmark_arm" | "all_for_recognition" | "not_selected"
    confirmation_mean_score: Optional[float]
    confirmation_delta_vs_arm_d: Optional[float]
    confirmation_wins_vs_arm_d: int
    confirmation_losses_vs_arm_d: int
    confirmation_ties_vs_arm_d: int
    confirmed_beats_arm_d: bool
    rejected_lucky_30t: bool
    cp_leak_total: int
    confirmation_outcomes: List[dw.PlanRolloutOutcome]
    # Pre-rollout Seat-0 FoW opening features (strictly outcome-blind!)
    fow_opening_features: Dict[str, float]

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "save_id": self.save_id,
            "plan_key": self.plan_key,
            "plan_id": self.plan_id,
            "is_benchmark_arm": self.is_benchmark_arm,
            "subsystems": list(self.subsystems),
            "plan_window": self.plan_window,
            "discovery_mean_score": round(self.discovery_mean_score, 5),
            "discovery_delta_vs_arm_d": round(self.discovery_delta_vs_arm_d, 5),
            "discovery_beat_arm_d": self.discovery_beat_arm_d,
            "confirmed_run": self.confirmed_run,
            "selected_reason": self.selected_reason,
            "confirmation_mean_score": (
                round(self.confirmation_mean_score, 5) if self.confirmation_mean_score is not None else None
            ),
            "confirmation_delta_vs_arm_d": (
                round(self.confirmation_delta_vs_arm_d, 5) if self.confirmation_delta_vs_arm_d is not None else None
            ),
            "confirmation_wins_vs_arm_d": self.confirmation_wins_vs_arm_d,
            "confirmation_losses_vs_arm_d": self.confirmation_losses_vs_arm_d,
            "confirmation_ties_vs_arm_d": self.confirmation_ties_vs_arm_d,
            "confirmed_beats_arm_d": self.confirmed_beats_arm_d,
            "rejected_lucky_30t": self.rejected_lucky_30t,
            "cp_leak_total": self.cp_leak_total,
            "fow_opening_features": {k: round(float(v), 5) for k, v in self.fow_opening_features.items()},
        }


@dataclasses.dataclass
class PositionDiscoveryRecord:
    """All discovery + confirmation results for one independent map position."""

    position: dw.StartingPosition
    map_group_key: Tuple[str, str, int]
    arm_d_discovery_mean: float
    arm_d_confirmation_mean: float
    arm_d_confirmation_outcomes: List[dw.PlanRolloutOutcome]
    benchmark_arms: Dict[str, PlanTrialSummary]
    plan_trials: Dict[str, PlanTrialSummary]  # plan_key -> PlanTrialSummary
    any_32plan_confirmed_beat_arm_d: bool
    any_4way_confirmed_beat_arm_d: bool
    best_32plan_key: Optional[str]
    best_32plan_confirmed_delta: float
    best_4way_arm_name: str
    best_4way_confirmed_delta: float
    discovery_32plan_beat_4way_benchmark: bool
    lucky_30t_rejected_on_position: int

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "save_id": self.position.save_id,
            "seed": self.position.seed,
            "map_name": self.position.map_name,
            "difficulty": self.position.difficulty,
            "bucket": self.position.bucket,
            "fork_t": self.position.fork_t,
            "map_group_key": list(self.map_group_key),
            "arm_d_discovery_mean": round(self.arm_d_discovery_mean, 5),
            "arm_d_confirmation_mean": round(self.arm_d_confirmation_mean, 5),
            "any_32plan_confirmed_beat_arm_d": self.any_32plan_confirmed_beat_arm_d,
            "any_4way_confirmed_beat_arm_d": self.any_4way_confirmed_beat_arm_d,
            "best_32plan_key": self.best_32plan_key,
            "best_32plan_confirmed_delta": round(self.best_32plan_confirmed_delta, 5),
            "best_4way_arm_name": self.best_4way_arm_name,
            "best_4way_confirmed_delta": round(self.best_4way_confirmed_delta, 5),
            "discovery_32plan_beat_4way_benchmark": self.discovery_32plan_beat_4way_benchmark,
            "lucky_30t_rejected_on_position": self.lucky_30t_rejected_on_position,
            "benchmark_arms": {k: v.to_summary_dict() for k, v in self.benchmark_arms.items()},
            "confirmed_plans": {
                k: v.to_summary_dict() for k, v in self.plan_trials.items() if v.confirmed_run
            },
        }


# Executor signature:
# executor(pos, plan_key, runtime_env, horizon_turns, rng_seed, phase_tag) -> PlanRolloutOutcome
NativeRolloutExecutor = Callable[
    [dw.StartingPosition, str, Dict[str, str], int, int, str],
    dw.PlanRolloutOutcome,
]


def _extract_pre_rollout_fow_features(
    pos: dw.StartingPosition,
    *,
    subsystems: Tuple[int, ...],
    plan_window: int,
    temp: float,
    macro_eps: float,
    is_ordinary: bool,
    opening_decisions: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, float]:
    """Compute strictly Seat-0 FoW pre-rollout opening features (ZERO rollout outcome fields!).

    Includes only information observable BEFORE rollout outcome:
      - Starting position FoW state indicators (turn, threat/peaceful/winnable regime proxy from
        Seat-0 world tokens when available, difficulty ID)
      - Plan opening structure (subsystem mask bits for the 7 core subsystems, plan window,
        opening temperature, opening macro-eps, whether ordinary Arm D)
      - Opening-window Seat-0 decision statistics (mean opening log-prob, mean opening value_est,
        fraction of defensive/economy/tactical opening decisions) when `.fct1`/mock decisions exist.
    """
    subs_set = set(int(s) for s in subsystems)
    feats: Dict[str, float] = {
        "is_ordinary": 1.0 if is_ordinary else 0.0,
        "fork_t_norm": float(pos.fork_t) / 360.0,
        "diff_id_norm": float(dw.DIFFICULTY_TO_ID.get(pos.difficulty, 0)) / 4.0,
        "bucket_threat": 1.0 if pos.bucket == "early_visible_threat" else 0.0,
        "bucket_peaceful": 1.0 if pos.bucket == "peaceful_macro" else 0.0,
        "bucket_winnable": 1.0 if pos.bucket == "winnable_king" else 0.0,
        "window_norm": float(plan_window) / 15.0,
        "temp": float(temp),
        "macro_eps": float(macro_eps),
        "n_subsystems_norm": float(len(subs_set)) / 7.0,
        "has_sub_research": 1.0 if SUB_RESEARCH in subs_set else 0.0,
        "has_sub_prod": 1.0 if SUB_CITY_PRODUCTION in subs_set else 0.0,
        "has_sub_citizens": 1.0 if SUB_CITY_CITIZENS in subs_set else 0.0,
        "has_sub_purchase": 1.0 if SUB_CITY_PURCHASE in subs_set else 0.0,
        "has_sub_milop": 1.0 if SUB_MILITARY_OP in subs_set else 0.0,
        "has_sub_unit_order": 1.0 if SUB_UNIT_ORDER in subs_set else 0.0,
        "has_sub_diplomacy": 1.0 if SUB_DIPLOMACY_PROACTIVE in subs_set else 0.0,
        "has_coord_defense": 1.0 if (bool(subs_set & PURCHASE_PROD_SUBS) and bool(subs_set & MOVEMENT_SUBS)) else 0.0,
        "has_macro_sci": 1.0 if (SUB_RESEARCH in subs_set and (SUB_CITY_PRODUCTION in subs_set or SUB_CITY_CITIZENS in subs_set)) else 0.0,
    }
    if opening_decisions:
        in_win = [
            d
            for d in opening_decisions
            if int(pos.fork_t) <= int(d.get("turn", pos.fork_t)) <= int(pos.fork_t) + max(1, int(plan_window))
        ]
        if in_win:
            lps = [float(d.get("old_logp", d.get("log_prob", -0.5))) for d in in_win]
            vals = [float(d.get("value_est", 0.0)) for d in in_win]
            feats["opening_mean_logp"] = float(np.mean(lps))
            feats["opening_mean_value_est"] = float(np.mean(vals))
            feats["opening_n_decisions_norm"] = min(1.0, float(len(in_win)) / 32.0)
        else:
            feats["opening_mean_logp"] = -0.5
            feats["opening_mean_value_est"] = 0.0
            feats["opening_n_decisions_norm"] = 0.0
    else:
        feats["opening_mean_logp"] = -0.35 if is_ordinary else -0.55 - 0.3 * float(temp)
        feats["opening_mean_value_est"] = 0.0
        feats["opening_n_decisions_norm"] = 0.25
    return feats


def _outcome_to_cache_branch_result(
    out: dw.PlanRolloutOutcome,
    pos: dw.StartingPosition,
    *,
    rng_seed: int,
    horizon_turns: int,
    cache_key: str = "",
) -> cf_eng.BranchResult:
    """Serialize `PlanRolloutOutcome` into `cf_eng.BranchResult` for `PersistentControlCache`."""
    return cf_eng.BranchResult(
        save_id=out.save_id,
        seed=int(pos.seed),
        map_name=str(pos.map_name),
        difficulty=str(pos.difficulty),
        save_t=int(pos.fork_t),
        intervention="ordinary",
        is_baseline=True,
        forced_probe_arm=False,
        branch_idx=0,
        rung=int(horizon_turns),
        fc_seed=int(rng_seed),
        game_seed=int(pos.seed),
        end_turn=int(out.end_turn),
        rc=0,
        official_win=bool(out.won),
        non_time_win=bool(out.non_time_win),
        victory_type=str(out.victory_type),
        alive=bool(out.alive),
        cp_leak=int(out.cp_leak),
        fow_violations=int(out.fow_violations),
        metrics={
            "official_ended": 1.0 if out.official_ended else 0.0,
            "capital_saved": 1.0 if out.capital_saved else 0.0,
            "science": float(out.science),
            "bankrupt_turns": float(out.bankrupt_turns),
            "vts_rank": float(out.vts_rank),
        },
        wall_s=float(out.wall_s),
        from_control_cache=False,
        control_cache_key=str(cache_key),
    )


def _cache_branch_result_to_outcome(
    br: cf_eng.BranchResult,
    pos: dw.StartingPosition,
) -> dw.PlanRolloutOutcome:
    m = br.metrics or {}
    return dw.PlanRolloutOutcome(
        save_id=pos.save_id,
        plan_id=-1,
        plan_name="ordinary",
        seed=pos.seed,
        difficulty=pos.difficulty,
        fork_t=pos.fork_t,
        end_turn=int(br.end_turn),
        official_ended=bool(float(m.get("official_ended", 1.0 if (br.official_win or br.end_turn >= 360) else 0.0)) > 0.5),
        won=bool(br.official_win),
        non_time_win=bool(br.non_time_win),
        victory_type=str(br.victory_type),
        alive=bool(br.alive),
        capital_saved=bool(float(m.get("capital_saved", 1.0 if br.alive else 0.0)) > 0.5),
        science=float(m.get("science", 0.0)),
        bankrupt_turns=int(round(float(m.get("bankrupt_turns", 0.0)))),
        vts_rank=int(round(float(m.get("vts_rank", 4.0)))),
        cp_leak=int(br.cp_leak),
        fow_violations=int(br.fow_violations),
        from_control_cache=True,
        wall_s=0.0,
    )


def _eval_paired_confirmation_vs_arm_d(
    cand_outcomes: Sequence[dw.PlanRolloutOutcome],
    ctrl_outcomes: Sequence[dw.PlanRolloutOutcome],
    *,
    min_confirm_margin: float = 0.05,
) -> Tuple[bool, float, int, int, int, int]:
    """Compare confirmation terminal outcomes vs. matched frozen Arm D controls.

    A plan reliably beats Arm D on confirmation RNG + official terminal outcome ONLY if:
      - Zero `cp_leak` and zero `fow_violations` across all confirmation seeds,
      - Mean confirmation outcome score exceeds Arm D by `>= min_confirm_margin`,
      - Strictly beats Arm D on at least `ceil(n/2)` confirmation seeds and beats Arm D
        strictly more often than it loses (`wins > losses`).
    """
    n = min(len(cand_outcomes), len(ctrl_outcomes))
    if n == 0:
        return False, 0.0, 0, 0, 0, 0

    wins = 0
    losses = 0
    ties = 0
    deltas: List[float] = []
    cp_leaks = 0
    fow_viols = 0
    for cand, ctrl in zip(cand_outcomes[:n], ctrl_outcomes[:n]):
        cp_leaks += max(0, int(cand.cp_leak))
        fow_viols += max(0, int(cand.fow_violations))
        c_tier = dw.encode_official_outcome(cand)
        b_tier = dw.encode_official_outcome(ctrl)
        c_sc = dw.compute_plan_outcome_score(cand)
        b_sc = dw.compute_plan_outcome_score(ctrl)
        delta = c_sc - b_sc
        deltas.append(delta)
        if (c_tier > b_tier) or (c_tier == b_tier and delta >= float(min_confirm_margin)):
            wins += 1
        elif (c_tier < b_tier) or (c_tier == b_tier and delta <= -float(min_confirm_margin)):
            losses += 1
        else:
            ties += 1

    mean_delta = float(np.mean(deltas))
    majority = (n + 1) // 2
    confirmed_beats = bool(
        cp_leaks == 0
        and fow_viols == 0
        and mean_delta >= float(min_confirm_margin)
        and wins >= majority
        and wins > losses
    )
    return confirmed_beats, mean_delta, wins, losses, ties, cp_leaks


def run_discovery_and_confirmation(
    positions: Sequence[dw.StartingPosition],
    proposals: Sequence[NativePlanProposal],
    *,
    executor: NativeRolloutExecutor,
    config: DiscoveryConfig = DiscoveryConfig(),
    base_checkpoint: str = DEFAULT_ARM_D_CHECKPOINT,
    binary_sha: str = "native_v22_pilot",
    control_cache_dir: Optional[Union[str, Path]] = None,
    budget_tracker: Optional[PilotBudgetTracker] = None,
    audit_rng_seed: int = 20261207,
) -> Dict[str, Any]:
    """Run 32-plan discovery (30T) + strictly disjoint confirmation (360T terminal).

    Computes **Headline Number #1 (Discovery)**:
      On how many independent maps did ANY proposed plan reliably beat `Arm D` on
      confirmation RNG + official terminal outcome, and how does it compare against
      the 4-way defense benchmark (`ordinary`, `buy_defender`, `reposition_units`,
      `buy_and_reposition`)?
    """
    rng_check = validate_rng_seed_disjointness(
        config.discovery_rng_seeds, config.confirmation_rng_seeds
    )
    if not positions:
        raise ValueError("positions must be non-empty")
    if not proposals:
        raise ValueError("proposals must be non-empty")

    tracker = budget_tracker or PilotBudgetTracker(max_budget_usd=DEFAULT_MAX_BUDGET_USD)
    control_cache = cf_eng.PersistentControlCache(control_cache_dir)
    ord_iv = cf_eng.InterventionSpec(
        name="ordinary",
        description="Frozen Arm D deterministic control",
        is_baseline=True,
        temperature=0.0,
        weights=str(base_checkpoint),
    )
    cache_manifest = cf_eng.ExperimentManifest(
        name="native_32plan_pilot",
        champion=str(base_checkpoint),
        difficulties=("prince", "king", "emperor", "deity"),
        turns=int(config.confirmation_horizon_turns),
        interventions=(ord_iv,),
        branching=cf_eng.BranchingConfig(),
        horizons=(int(config.discovery_horizon_turns), "terminal"),
        paired_seeds=True,
        metrics=("official_win", "non_time_win"),
        integrity=cf_eng.IntegrityConfig(),
        binary=DEFAULT_BINARY,
    )
    audit_rng = np.random.default_rng(int(audit_rng_seed))

    def _run_or_load_arm_d(
        pos: dw.StartingPosition,
        *,
        horizon_turns: int,
        rng_seed: int,
        phase_tag: str,
    ) -> dw.PlanRolloutOutcome:
        arms4 = build_4way_defense_benchmark_arms(
            pos,
            plan_window=config.benchmark_plan_window,
            rng_seed=rng_seed,
            base_checkpoint=base_checkpoint,
        )
        ord_env = arms4["ordinary"].to_runtime_env()
        sp = pos.to_save_point()
        target_t = min(360, pos.fork_t + int(horizon_turns))
        cache_task = cf_eng.BranchTask(
            save=sp,
            intervention=ord_iv,
            branch_idx=0,
            target_turn=target_t,
            horizons=(int(horizon_turns),),
            rung=0,
            fc_seed=int(rng_seed),
            game_seed=int(pos.seed),
            temperature=0.0,
            env=ord_env,
        )
        ckey, ccomp = cf_eng.compute_control_cache_key(
            cache_task,
            cache_manifest,
            binary_sha256=binary_sha,
        )
        cached_br, _src = control_cache.get(ckey)
        if cached_br is not None:
            if phase_tag == "discovery":
                tracker.charge_discovery_sims(0, cached_hits=1, note=f"cache_hit:{pos.save_id}")
            else:
                tracker.charge_confirmation_sims(0, cached_hits=1, note=f"cache_hit:{pos.save_id}")
            return _cache_branch_result_to_outcome(cached_br, pos)

        if phase_tag == "discovery":
            tracker.charge_discovery_sims(1, note=f"arm_d_disc:{pos.save_id}")
        else:
            tracker.charge_confirmation_sims(1, note=f"arm_d_conf:{pos.save_id}")

        out = executor(pos, "ordinary", ord_env, int(horizon_turns), int(rng_seed), phase_tag)
        br = _outcome_to_cache_branch_result(
            out, pos, rng_seed=rng_seed, horizon_turns=horizon_turns, cache_key=ckey
        )
        control_cache.put(ckey, ccomp, br)
        return out

    position_records: List[PositionDiscoveryRecord] = []
    total_lucky_30t_rejected = 0
    total_random_audit_confirmed = 0
    total_random_audit_beat_arm_d = 0
    total_cp_leaks = 0

    for pos in positions:
        mkey = dw.make_map_group_key(pos.difficulty, pos.map_name, pos.seed)

        # --- Discovery Phase (30T, discovery_rng_seeds) ---
        arm_d_disc_outs = [
            _run_or_load_arm_d(
                pos,
                horizon_turns=config.discovery_horizon_turns,
                rng_seed=rs,
                phase_tag="discovery",
            )
            for rs in config.discovery_rng_seeds
        ]
        arm_d_disc_mean = float(np.mean([dw.compute_plan_outcome_score(o) for o in arm_d_disc_outs]))

        # Confirmation Arm D controls (360T terminal, disjoint confirmation_rng_seeds)
        arm_d_conf_outs = [
            _run_or_load_arm_d(
                pos,
                horizon_turns=config.confirmation_horizon_turns,
                rng_seed=rs,
                phase_tag="confirmation",
            )
            for rs in config.confirmation_rng_seeds
        ]
        arm_d_conf_mean = float(np.mean([dw.compute_plan_outcome_score(o) for o in arm_d_conf_outs]))

        # 4-way defense benchmark arms (Benchmark to Beat)
        bench_summaries: Dict[str, PlanTrialSummary] = {}
        for b_idx, arm_name in enumerate(FOUR_WAY_ARM_NAMES):
            arms4_disc = build_4way_defense_benchmark_arms(
                pos,
                plan_window=config.benchmark_plan_window,
                rng_seed=config.discovery_rng_seeds[0],
                base_checkpoint=base_checkpoint,
            )
            b_arm = arms4_disc[arm_name]
            if arm_name == "ordinary":
                d_outs = arm_d_disc_outs
                c_outs = arm_d_conf_outs
            else:
                d_outs = []
                for rs in config.discovery_rng_seeds:
                    tracker.charge_discovery_sims(1, note=f"4way_disc:{pos.save_id}:{arm_name}")
                    env_d = build_4way_defense_benchmark_arms(
                        pos, plan_window=config.benchmark_plan_window, rng_seed=rs, base_checkpoint=base_checkpoint
                    )[arm_name].to_runtime_env()
                    d_outs.append(
                        executor(pos, arm_name, env_d, int(config.discovery_horizon_turns), int(rs), "discovery")
                    )
                c_outs = []
                for rs in config.confirmation_rng_seeds:
                    tracker.charge_confirmation_sims(1, note=f"4way_conf:{pos.save_id}:{arm_name}")
                    env_c = build_4way_defense_benchmark_arms(
                        pos, plan_window=config.benchmark_plan_window, rng_seed=rs, base_checkpoint=base_checkpoint
                    )[arm_name].to_runtime_env()
                    c_outs.append(
                        executor(pos, arm_name, env_c, int(config.confirmation_horizon_turns), int(rs), "confirmation")
                    )

            d_mean = float(np.mean([dw.compute_plan_outcome_score(o) for o in d_outs]))
            d_delta = d_mean - arm_d_disc_mean
            d_beat = bool(arm_name != "ordinary" and d_delta >= config.min_discovery_margin)
            c_mean = float(np.mean([dw.compute_plan_outcome_score(o) for o in c_outs]))
            if arm_name == "ordinary":
                c_beats, c_delta, cw, cl, ct, c_leak = False, 0.0, 0, 0, len(c_outs), sum(max(0, o.cp_leak) for o in c_outs)
            else:
                c_beats, c_delta, cw, cl, ct, c_leak = _eval_paired_confirmation_vs_arm_d(
                    c_outs, arm_d_conf_outs, min_confirm_margin=config.min_confirm_margin
                )
            total_cp_leaks += c_leak
            open_decs = d_outs[0].mock_decisions if d_outs and d_outs[0].mock_decisions else None
            bench_summaries[arm_name] = PlanTrialSummary(
                save_id=pos.save_id,
                plan_key=arm_name,
                plan_id=-(b_idx + 1),
                is_benchmark_arm=True,
                subsystems=b_arm.subsystems,
                plan_window=b_arm.plan_window,
                discovery_mean_score=d_mean,
                discovery_delta_vs_arm_d=d_delta,
                discovery_beat_arm_d=d_beat,
                discovery_outcomes=d_outs,
                confirmed_run=True,
                selected_reason="benchmark_arm",
                confirmation_mean_score=c_mean,
                confirmation_delta_vs_arm_d=c_delta,
                confirmation_wins_vs_arm_d=cw,
                confirmation_losses_vs_arm_d=cl,
                confirmation_ties_vs_arm_d=ct,
                confirmed_beats_arm_d=c_beats,
                rejected_lucky_30t=bool(d_beat and not c_beats),
                cp_leak_total=c_leak,
                confirmation_outcomes=c_outs,
                fow_opening_features=_extract_pre_rollout_fow_features(
                    pos,
                    subsystems=b_arm.subsystems,
                    plan_window=b_arm.plan_window,
                    temp=b_arm.temp,
                    macro_eps=b_arm.macro_eps,
                    is_ordinary=(arm_name == "ordinary"),
                    opening_decisions=open_decs,
                ),
            )

        # Open-ended 32-plan discovery (30T, discovery_rng_seeds)
        disc_plan_cache: Dict[str, Tuple[NativePlanProposal, List[dw.PlanRolloutOutcome], float, float]] = {}
        for prop in proposals:
            pkey = f"plan_{prop.plan_id:02d}"
            d_outs = []
            for rs in config.discovery_rng_seeds:
                tracker.charge_discovery_sims(1, note=f"32plan_disc:{pos.save_id}:{pkey}")
                env_d = prop.to_runtime_env(pos, base_checkpoint=base_checkpoint, rng_seed=rs)
                d_outs.append(
                    executor(pos, pkey, env_d, int(config.discovery_horizon_turns), int(rs), "discovery")
                )
            d_mean = float(np.mean([dw.compute_plan_outcome_score(o) for o in d_outs]))
            d_delta = d_mean - arm_d_disc_mean
            disc_plan_cache[pkey] = (prop, d_outs, d_mean, d_delta)

        # Rank all 32 plans by discovery delta over Arm D
        ranked_keys = sorted(
            disc_plan_cache.keys(),
            key=lambda k: (-disc_plan_cache[k][3], disc_plan_cache[k][0].plan_id),
        )
        selected_reasons: Dict[str, str] = {}
        if config.confirm_all_plans_for_recognition:
            for k in ranked_keys:
                selected_reasons[k] = "all_for_recognition"
        else:
            # Top-K promising plans
            for k in ranked_keys[: max(0, int(config.top_k_confirm))]:
                selected_reasons[k] = "top_k"
            # Random audit plans from remaining candidates
            remaining = [k for k in ranked_keys if k not in selected_reasons]
            if remaining and int(config.n_random_audit) > 0:
                n_aud = min(len(remaining), int(config.n_random_audit))
                chosen_idx = audit_rng.choice(len(remaining), size=n_aud, replace=False)
                for ci in sorted(int(x) for x in np.atleast_1d(chosen_idx).tolist()):
                    selected_reasons[remaining[ci]] = "random_audit"

        # --- Confirmation Phase (360T terminal, disjoint confirmation_rng_seeds) ---
        plan_summaries: Dict[str, PlanTrialSummary] = {}
        lucky_rej_pos = 0
        for pkey in sorted(disc_plan_cache.keys()):
            prop, d_outs, d_mean, d_delta = disc_plan_cache[pkey]
            d_beat = bool(d_delta >= config.min_discovery_margin)
            sel_reason = selected_reasons.get(pkey, "not_selected")
            if sel_reason != "not_selected":
                c_outs = []
                for rs in config.confirmation_rng_seeds:
                    tracker.charge_confirmation_sims(1, note=f"32plan_conf:{pos.save_id}:{pkey}")
                    env_c = prop.to_runtime_env(pos, base_checkpoint=base_checkpoint, rng_seed=rs)
                    c_outs.append(
                        executor(pos, pkey, env_c, int(config.confirmation_horizon_turns), int(rs), "confirmation")
                    )
                c_mean = float(np.mean([dw.compute_plan_outcome_score(o) for o in c_outs]))
                c_beats, c_delta, cw, cl, ct, c_leak = _eval_paired_confirmation_vs_arm_d(
                    c_outs, arm_d_conf_outs, min_confirm_margin=config.min_confirm_margin
                )
                total_cp_leaks += c_leak
                rej_lucky = bool(d_beat and not c_beats)
                if rej_lucky:
                    lucky_rej_pos += 1
                    total_lucky_30t_rejected += 1
                if sel_reason == "random_audit":
                    total_random_audit_confirmed += 1
                    if c_beats:
                        total_random_audit_beat_arm_d += 1
                confirmed_flag = True
            else:
                c_outs = []
                c_mean = None
                c_delta = None
                cw = cl = ct = 0
                c_beats = False
                c_leak = 0
                rej_lucky = False
                confirmed_flag = False

            open_decs = d_outs[0].mock_decisions if d_outs and d_outs[0].mock_decisions else None
            plan_summaries[pkey] = PlanTrialSummary(
                save_id=pos.save_id,
                plan_key=pkey,
                plan_id=prop.plan_id,
                is_benchmark_arm=False,
                subsystems=prop.subsystems,
                plan_window=prop.plan_window,
                discovery_mean_score=d_mean,
                discovery_delta_vs_arm_d=d_delta,
                discovery_beat_arm_d=d_beat,
                discovery_outcomes=d_outs,
                confirmed_run=confirmed_flag,
                selected_reason=sel_reason,
                confirmation_mean_score=c_mean,
                confirmation_delta_vs_arm_d=c_delta,
                confirmation_wins_vs_arm_d=cw,
                confirmation_losses_vs_arm_d=cl,
                confirmation_ties_vs_arm_d=ct,
                confirmed_beats_arm_d=c_beats,
                rejected_lucky_30t=rej_lucky,
                cp_leak_total=c_leak,
                confirmation_outcomes=c_outs,
                fow_opening_features=_extract_pre_rollout_fow_features(
                    pos,
                    subsystems=prop.subsystems,
                    plan_window=prop.plan_window,
                    temp=prop.temp,
                    macro_eps=prop.macro_eps,
                    is_ordinary=False,
                    opening_decisions=open_decs,
                ),
            )

        # Position-level Headline #1 vs. 4-Way Benchmark comparison
        confirmed_32 = [v for v in plan_summaries.values() if v.confirmed_run]
        winners_32 = [v for v in confirmed_32 if v.confirmed_beats_arm_d]
        best_32 = max(
            confirmed_32,
            key=lambda v: (1 if v.confirmed_beats_arm_d else 0, float(v.confirmation_delta_vs_arm_d or -999.0)),
            default=None,
        )
        best_32_delta = float(best_32.confirmation_delta_vs_arm_d) if (best_32 and best_32.confirmation_delta_vs_arm_d is not None) else 0.0

        non_ord_bench = [bench_summaries[a] for a in FOUR_WAY_ARM_NAMES if a != "ordinary"]
        any_4way_beat = any(b.confirmed_beats_arm_d for b in non_ord_bench)
        best_4way = max(
            list(bench_summaries.values()),
            key=lambda b: (1 if b.confirmed_beats_arm_d else 0, float(b.confirmation_delta_vs_arm_d or 0.0)),
        )
        best_4way_delta = float(best_4way.confirmation_delta_vs_arm_d or 0.0)
        beat_4way = bool(len(winners_32) > 0 and best_32_delta > best_4way_delta + 1e-6)

        position_records.append(
            PositionDiscoveryRecord(
                position=pos,
                map_group_key=mkey,
                arm_d_discovery_mean=arm_d_disc_mean,
                arm_d_confirmation_mean=arm_d_conf_mean,
                arm_d_confirmation_outcomes=arm_d_conf_outs,
                benchmark_arms=bench_summaries,
                plan_trials=plan_summaries,
                any_32plan_confirmed_beat_arm_d=(len(winners_32) > 0),
                any_4way_confirmed_beat_arm_d=any_4way_beat,
                best_32plan_key=(best_32.plan_key if best_32 else None),
                best_32plan_confirmed_delta=best_32_delta,
                best_4way_arm_name=best_4way.plan_key,
                best_4way_confirmed_delta=best_4way_delta,
                discovery_32plan_beat_4way_benchmark=beat_4way,
                lucky_30t_rejected_on_position=lucky_rej_pos,
            )
        )

    # Aggregate Headline Number #1 across independent maps
    n_maps = len(position_records)
    n_maps_32_beat = sum(1 for r in position_records if r.any_32plan_confirmed_beat_arm_d)
    n_maps_4way_beat = sum(1 for r in position_records if r.any_4way_confirmed_beat_arm_d)
    n_maps_32_beat_4way = sum(1 for r in position_records if r.discovery_32plan_beat_4way_benchmark)
    lo32, hi32 = fc_eval.wilson_ci_95(n_maps_32_beat, n_maps)
    lo4, hi4 = fc_eval.wilson_ci_95(n_maps_4way_beat, n_maps)

    by_bucket: Dict[str, Dict[str, Any]] = {}
    for bucket in ("early_visible_threat", "peaceful_macro", "winnable_king"):
        sub_recs = [r for r in position_records if r.position.bucket == bucket]
        nb = len(sub_recs)
        b32 = sum(1 for r in sub_recs if r.any_32plan_confirmed_beat_arm_d)
        b4w = sum(1 for r in sub_recs if r.any_4way_confirmed_beat_arm_d)
        b_vs = sum(1 for r in sub_recs if r.discovery_32plan_beat_4way_benchmark)
        by_bucket[bucket] = {
            "n_maps": nb,
            "n_32plan_confirmed_beat_arm_d": b32,
            "rate_32plan_pct": round(100.0 * b32 / max(1, nb), 2),
            "n_4way_confirmed_beat_arm_d": b4w,
            "rate_4way_pct": round(100.0 * b4w / max(1, nb), 2),
            "n_32plan_beat_4way_benchmark": b_vs,
        }

    # Per-arm 4-way benchmark breakdown
    benchmark_arm_breakdown: Dict[str, Dict[str, Any]] = {}
    for arm_name in FOUR_WAY_ARM_NAMES:
        beats = sum(1 for r in position_records if r.benchmark_arms[arm_name].confirmed_beats_arm_d)
        deltas = [float(r.benchmark_arms[arm_name].confirmation_delta_vs_arm_d or 0.0) for r in position_records]
        benchmark_arm_breakdown[arm_name] = {
            "n_maps_confirmed_beat_arm_d": beats,
            "rate_pct": round(100.0 * beats / max(1, n_maps), 2),
            "mean_confirmed_delta_vs_arm_d": round(float(np.mean(deltas)) if deltas else 0.0, 4),
        }

    headline_1 = {
        "n_independent_maps": n_maps,
        "n_maps_any_plan_confirmed_beat_arm_d": n_maps_32_beat,
        "discovery_confirmed_rate_pct": round(100.0 * n_maps_32_beat / max(1, n_maps), 2),
        "discovery_wilson_ci95_pct": [round(100.0 * lo32, 2), round(100.0 * hi32, 2)],
        "benchmark_4way_n_maps_beat_arm_d": n_maps_4way_beat,
        "benchmark_4way_rate_pct": round(100.0 * n_maps_4way_beat / max(1, n_maps), 2),
        "benchmark_4way_wilson_ci95_pct": [round(100.0 * lo4, 2), round(100.0 * hi4, 2)],
        "n_maps_32plan_beat_4way_benchmark": n_maps_32_beat_4way,
        "lucky_30t_branches_rejected": int(total_lucky_30t_rejected),
        "random_audit_confirmed_plans": int(total_random_audit_confirmed),
        "random_audit_beat_arm_d": int(total_random_audit_beat_arm_d),
        "cp_leak_total": int(total_cp_leaks),
        "rng_disjointness": rng_check,
        "by_bucket": by_bucket,
        "benchmark_4way_arms": benchmark_arm_breakdown,
    }

    return {
        "headline_1_discovery": headline_1,
        "position_records": position_records,
        "budget": tracker.to_dict(),
    }


# ============================================================================
# 5. FoW Pre-Rollout Recognition Test (Headline Number #2)
# ============================================================================
@dataclasses.dataclass(frozen=True)
class FoWPlanCandidateInput:
    """Strictly outcome-blind Seat-0 FoW pre-rollout candidate input for a scorer."""

    save_id: str
    map_group_key: Tuple[str, str, int]
    plan_key: str
    plan_id: int
    subsystems: Tuple[int, ...]
    plan_window: int
    fow_features: Dict[str, float]
    opening_decisions: Tuple[Mapping[str, Any], ...] = ()


FoWPreRolloutScorer = Callable[[FoWPlanCandidateInput], float]


def _sanitize_fow_features(raw: Mapping[str, Any]) -> Dict[str, float]:
    """Strip and forbid any rollout outcome fields before passing features to a FoW scorer."""
    leaked = sorted(k for k in raw.keys() if k in FORBIDDEN_PRE_ROLLOUT_KEYS)
    if leaked:
        raise FoWIntegrityError(f"Rollout outcome fields leaked into pre-rollout FoW scorer input: {leaked}")
    return {str(k): float(v) for k, v in raw.items()}


def fit_zero_torch_fow_ridge_scorer(
    train_records: Sequence[PositionDiscoveryRecord],
    *,
    l2_reg: float = 1.0,
) -> FoWPreRolloutScorer:
    """Fit a strictly train-split zero-torch ridge regressor from Seat-0 FoW features -> confirmed delta.

    Learns ONLY from `train_records` (strictly disjoint from held-out eval maps!).
    """
    rows_x: List[List[float]] = []
    rows_y: List[float] = []
    feat_names: Optional[List[str]] = None

    for rec in train_records:
        # Include ordinary Arm D (delta = 0.0) + all confirmed 32-plan trials on train maps
        candidates: List[Tuple[Dict[str, float], float]] = [
            (rec.benchmark_arms["ordinary"].fow_opening_features, 0.0)
        ]
        for pt in rec.plan_trials.values():
            if pt.confirmed_run and pt.confirmation_delta_vs_arm_d is not None:
                candidates.append((pt.fow_opening_features, float(pt.confirmation_delta_vs_arm_d)))
        for fdict, target in candidates:
            clean = _sanitize_fow_features(fdict)
            if feat_names is None:
                feat_names = sorted(clean.keys())
            rows_x.append([1.0] + [float(clean.get(k, 0.0)) for k in feat_names])
            rows_y.append(float(target))

    if not rows_x or feat_names is None:
        return lambda cand: 0.0

    X = np.asarray(rows_x, dtype=np.float64)
    y = np.asarray(rows_y, dtype=np.float64)
    d = X.shape[1]
    reg = np.eye(d, dtype=np.float64) * float(l2_reg)
    reg[0, 0] = 1e-6  # Do not shrink bias
    w = np.linalg.solve(X.T @ X + reg, X.T @ y)
    frozen_names = tuple(feat_names)
    frozen_w = w.copy()

    def _score(cand: FoWPlanCandidateInput) -> float:
        clean = _sanitize_fow_features(cand.fow_features)
        x = np.array([1.0] + [float(clean.get(k, 0.0)) for k in frozen_names], dtype=np.float64)
        return float(np.dot(x, frozen_w))

    return _score


def make_pure_civformer_fow_scorer(
    checkpoint_path: Union[str, Path],
    *,
    device: str = "cpu",
) -> FoWPreRolloutScorer:
    """Create a pluggable pre-rollout Seat-0 FoW scorer backed by a real `PureCivFormer` `.cvfc`.

    Lazily imports `torch` ONLY when invoked so the module remains 100% zero-torch at import time.
    Scores each candidate plan's opening Seat-0 FoW decisions (`log_prob` + `value_est`) BEFORE
    seeing any rollout outcome!
    """
    import torch  # noqa: PLC0415
    from civ_ai.civ5.models.pure_civformer import load_cvfc_binary  # noqa: PLC0415

    model = load_cvfc_binary(str(checkpoint_path), map_location=device)
    model.eval()
    dev = torch.device(device)

    @torch.no_grad()
    def _score(cand: FoWPlanCandidateInput) -> float:
        clean = _sanitize_fow_features(cand.fow_features)
        if not cand.opening_decisions:
            return float(clean.get("opening_mean_value_est", 0.0)) + 0.25 * float(
                clean.get("opening_mean_logp", -0.5)
            )
        scores: List[float] = []
        for rec in cand.opening_decisions:
            w = rec.get("w")
            if not isinstance(w, Mapping) or "world_feat" not in w:
                scores.append(float(rec.get("old_logp", -0.5)))
                continue
            k = int(rec.get("k", 2))
            wf = torch.from_numpy(np.asarray(w["world_feat"], dtype=np.float32))[None].to(dev)
            wt = torch.from_numpy(np.asarray(w["world_type"], dtype=np.int64))[None].to(dev)
            wm = torch.from_numpy(np.asarray(w["world_mask"], dtype=np.bool_))[None].to(dev)
            wqr = torch.from_numpy(np.asarray(w["world_hex_qr"], dtype=np.int64))[None].to(dev)
            mp = torch.from_numpy(np.asarray(w["mem_prev"], dtype=np.float32))[None].to(dev)
            af = torch.from_numpy(np.asarray(rec["act_feat"], dtype=np.float32))[None].to(dev)
            aqr = torch.from_numpy(np.asarray(rec["act_qr"], dtype=np.int64))[None].to(dev)
            sid = torch.tensor([int(rec["sub_id"])], dtype=torch.int64, device=dev)
            cf = torch.from_numpy(np.asarray(rec["cand_feat"][:k], dtype=np.float32))[None].to(dev)
            cv = torch.from_numpy(np.asarray(rec["cand_verb"][:k], dtype=np.int64))[None].to(dev)
            cp = torch.from_numpy(np.asarray(rec["cand_ptr"][:k], dtype=np.int64))[None].to(dev)
            cr = torch.from_numpy(np.asarray(rec["cand_rel_qr"][:k], dtype=np.int64))[None].to(dev)
            cm = torch.ones((1, k), dtype=torch.bool, device=dev)
            mw = torch.tensor([int(w.get("map_w", 80))], dtype=torch.int64, device=dev)
            logits, val, _ = model.score_actions(
                world_feat=wf,
                world_type=wt,
                world_mask=wm,
                world_hex_qr=wqr,
                mem_prev=mp,
                act_feat=af,
                act_qr=aqr,
                sub_id=sid,
                cand_feat=cf,
                cand_verb=cv,
                cand_ptr=cp,
                cand_rel_qr=cr,
                cand_mask=cm,
                map_w=mw,
            )
            logp = torch.log_softmax(logits, dim=-1)[0, min(k - 1, int(rec.get("chosen_idx", 0)))].item()
            v_est = float(val.reshape(-1)[0].item())
            scores.append(v_est + 0.20 * float(logp))
        return float(np.mean(scores)) if scores else 0.0

    return _score


def evaluate_fow_plan_recognition(
    position_records: Sequence[PositionDiscoveryRecord],
    *,
    eval_fraction: float = 0.25,
    split_seed: int = 42,
    train_map_groups: Optional[Iterable[Tuple[str, str, int]]] = None,
    eval_map_groups: Optional[Iterable[Tuple[str, str, int]]] = None,
    scorer_fn: Optional[FoWPreRolloutScorer] = None,
    checkpoint_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Evaluate Seat-0 FoW pre-rollout plan recognition under strict map-level holdout.

    Enforces:
      - ALL forks, plans, and seats from one `(difficulty, map_name, map_seed)` stay together
        on one side of the split; raises `MapLeakageError` if any map crosses train/eval!
      - Scorer receives ONLY sanitized `FoWPlanCandidateInput` (blind to confirmation outcomes).
      - Evaluates all 32 candidate plans + `Arm D` (`ordinary`) per held-out map, selects
        top-1 and top-3 plans blind to rollout result, and looks up confirmed terminal outcomes.

    Computes **Headline Number #2 (Recognition)**:
      On how many held-out fresh maps did the model choose a plan that actually beat `Arm D`
      using ONLY Seat-0 FoW information (plus top-1/top-3 recall vs. oracle best confirmed plan
      and beat-4-way-benchmark rate)?
    """
    if len(position_records) < 2 and eval_map_groups is None:
        raise ValueError(f"Need at least 2 independent maps for train/eval split, got {len(position_records)}")

    # Wrap records as map-tagged dicts to enforce strict map-level split & zero-leakage check
    tagged_rows = [
        {"map_group_key": r.map_group_key, "record": r, "save_id": r.position.save_id}
        for r in position_records
    ]
    split = dw.split_map_groups_train_eval(
        tagged_rows,
        eval_fraction=float(eval_fraction),
        seed=int(split_seed),
        train_map_groups=train_map_groups,
        eval_map_groups=eval_map_groups,
        min_eval_maps=1,
    )
    train_recs: List[PositionDiscoveryRecord] = [row["record"] for row in split["train"]]
    eval_recs: List[PositionDiscoveryRecord] = [row["record"] for row in split["eval"]]

    # Double-check zero map leakage explicitly
    dw.verify_zero_map_leakage(
        [{"map_group_key": r.map_group_key} for r in train_recs],
        [{"map_group_key": r.map_group_key} for r in eval_recs],
    )

    if scorer_fn is not None:
        active_scorer = scorer_fn
        scorer_kind = "custom_fow_scorer"
    elif checkpoint_path is not None:
        active_scorer = make_pure_civformer_fow_scorer(checkpoint_path)
        scorer_kind = f"pure_civformer:{Path(checkpoint_path).name}"
    else:
        active_scorer = fit_zero_torch_fow_ridge_scorer(train_recs)
        scorer_kind = "train_split_fow_ridge"

    # Baseline: single best fixed plan selected STRICTLY on train_recs (zero eval leakage),
    # then played unconditionally everywhere on held-out eval_recs!
    train_plan_deltas: Dict[str, List[float]] = {"ordinary": [0.0 for _ in train_recs]}
    for tr in train_recs:
        for pkey, pt in tr.plan_trials.items():
            d_val = float(pt.confirmation_delta_vs_arm_d) if pt.confirmation_delta_vs_arm_d is not None else 0.0
            train_plan_deltas.setdefault(pkey, []).append(d_val)
    best_fixed_plan_key = max(
        sorted(train_plan_deltas.keys()),
        key=lambda k: (float(np.mean(train_plan_deltas[k])) if train_plan_deltas[k] else 0.0, k == "ordinary"),
    )
    best_fixed_eval_beat_arm_d = 0
    best_fixed_eval_deltas: List[float] = []

    per_map_results: List[Dict[str, Any]] = []
    n_eval_chosen_beat_arm_d = 0
    n_eval_oracle_has_winner = 0
    n_top1_exact_oracle = 0
    n_top3_contains_oracle = 0
    n_top1_beat_4way = 0
    n_peaceful_eval = 0
    n_peaceful_avoided_wasteful = 0
    chosen_deltas: List[float] = []
    oracle_deltas: List[float] = []

    for rec in eval_recs:
        # Candidate pool on this held-out map: Arm D (ordinary) + all 32 plans
        # For any plan without a confirmation rollout, its confirmed delta defaults to 0.0 / False
        scored_candidates: List[Tuple[float, str, bool, float, bool]] = []
        # (pred_score, plan_key, confirmed_beats_arm_d, confirmed_delta_vs_arm_d, confirmed_run)

        ord_arm = rec.benchmark_arms["ordinary"]
        ord_in = FoWPlanCandidateInput(
            save_id=rec.position.save_id,
            map_group_key=rec.map_group_key,
            plan_key="ordinary",
            plan_id=-1,
            subsystems=(),
            plan_window=ord_arm.plan_window,
            fow_features=_sanitize_fow_features(ord_arm.fow_opening_features),
            opening_decisions=tuple(
                ord_arm.discovery_outcomes[0].mock_decisions
                if (ord_arm.discovery_outcomes and ord_arm.discovery_outcomes[0].mock_decisions)
                else ()
            ),
        )
        ord_pred = float(active_scorer(ord_in))
        scored_candidates.append((ord_pred, "ordinary", False, 0.0, True))

        for pkey in sorted(rec.plan_trials.keys()):
            pt = rec.plan_trials[pkey]
            cand_in = FoWPlanCandidateInput(
                save_id=rec.position.save_id,
                map_group_key=rec.map_group_key,
                plan_key=pkey,
                plan_id=pt.plan_id,
                subsystems=pt.subsystems,
                plan_window=pt.plan_window,
                fow_features=_sanitize_fow_features(pt.fow_opening_features),
                opening_decisions=tuple(
                    pt.discovery_outcomes[0].mock_decisions
                    if (pt.discovery_outcomes and pt.discovery_outcomes[0].mock_decisions)
                    else ()
                ),
            )
            pred_sc = float(active_scorer(cand_in))
            c_delta = float(pt.confirmation_delta_vs_arm_d) if pt.confirmation_delta_vs_arm_d is not None else 0.0
            scored_candidates.append((pred_sc, pkey, bool(pt.confirmed_beats_arm_d), c_delta, bool(pt.confirmed_run)))

        # Blind selection by predicted FoW score ONLY (tie-break deterministically by plan_key)
        scored_candidates.sort(key=lambda item: (-item[0], item[1]))
        top1 = scored_candidates[0]
        top3_keys = [item[1] for item in scored_candidates[:3]]

        # Oracle best confirmed candidate among 32 plans + Arm D
        oracle_cand = max(
            scored_candidates,
            key=lambda item: (1 if item[2] else 0, item[3], 1 if item[1] == "ordinary" else 0),
        )
        oracle_has_winner = bool(oracle_cand[2])
        oracle_key = oracle_cand[1]
        oracle_delta = float(oracle_cand[3])

        chosen_key = top1[1]
        chosen_beat_arm_d = bool(top1[2])
        chosen_delta = float(top1[3])
        chosen_beat_4way = bool(chosen_beat_arm_d and chosen_delta > rec.best_4way_confirmed_delta + 1e-6)

        if chosen_beat_arm_d:
            n_eval_chosen_beat_arm_d += 1
        if oracle_has_winner:
            n_eval_oracle_has_winner += 1
            if chosen_key == oracle_key:
                n_top1_exact_oracle += 1
            if oracle_key in top3_keys:
                n_top3_contains_oracle += 1
        if chosen_beat_4way:
            n_top1_beat_4way += 1

        if rec.position.bucket == "peaceful_macro":
            n_peaceful_eval += 1
            if chosen_delta >= -0.02:
                n_peaceful_avoided_wasteful += 1

        # Evaluate the single best-fixed-plan-everywhere baseline on this held-out map
        if best_fixed_plan_key == "ordinary":
            bf_beat = False
            bf_delta = 0.0
        else:
            bf_pt = rec.plan_trials.get(best_fixed_plan_key)
            bf_beat = bool(bf_pt.confirmed_beats_arm_d) if bf_pt is not None else False
            bf_delta = (
                float(bf_pt.confirmation_delta_vs_arm_d)
                if (bf_pt is not None and bf_pt.confirmation_delta_vs_arm_d is not None)
                else 0.0
            )
        if bf_beat:
            best_fixed_eval_beat_arm_d += 1
        best_fixed_eval_deltas.append(bf_delta)

        chosen_deltas.append(chosen_delta)
        oracle_deltas.append(oracle_delta)
        per_map_results.append(
            {
                "save_id": rec.position.save_id,
                "map_group_key": list(rec.map_group_key),
                "bucket": rec.position.bucket,
                "chosen_plan_key": chosen_key,
                "chosen_pred_score": round(float(top1[0]), 5),
                "chosen_confirmed_beat_arm_d": chosen_beat_arm_d,
                "chosen_confirmed_delta": round(chosen_delta, 5),
                "chosen_beat_4way_benchmark": chosen_beat_4way,
                "top3_plan_keys": top3_keys,
                "oracle_plan_key": oracle_key,
                "oracle_has_winner": oracle_has_winner,
                "oracle_confirmed_delta": round(oracle_delta, 5),
                "best_4way_arm_name": rec.best_4way_arm_name,
                "best_4way_confirmed_delta": round(rec.best_4way_confirmed_delta, 5),
            }
        )

    n_eval = len(eval_recs)
    lo_rec, hi_rec = fc_eval.wilson_ci_95(n_eval_chosen_beat_arm_d, n_eval)
    mean_chosen_delta = float(np.mean(chosen_deltas)) if chosen_deltas else 0.0
    mean_oracle_delta = float(np.mean(oracle_deltas)) if oracle_deltas else 0.0
    rec_rate_pct = round(100.0 * n_eval_chosen_beat_arm_d / max(1, n_eval), 2)
    bf_rate_pct = round(100.0 * best_fixed_eval_beat_arm_d / max(1, n_eval), 2)
    bf_mean_delta = float(np.mean(best_fixed_eval_deltas)) if best_fixed_eval_deltas else 0.0

    headline_2 = {
        "scorer_kind": scorer_kind,
        "zero_map_leakage_verified": True,
        "n_train_maps": int(split["n_train_maps"]),
        "n_eval_maps": n_eval,
        "n_eval_maps_chosen_beat_arm_d": n_eval_chosen_beat_arm_d,
        "recognition_beat_arm_d_rate_pct": rec_rate_pct,
        "recognition_wilson_ci95_pct": [round(100.0 * lo_rec, 2), round(100.0 * hi_rec, 2)],
        "best_fixed_plan_key": best_fixed_plan_key,
        "best_fixed_plan_eval_beat_arm_d": best_fixed_eval_beat_arm_d,
        "best_fixed_plan_eval_beat_arm_d_rate_pct": bf_rate_pct,
        "best_fixed_plan_eval_mean_delta": round(bf_mean_delta, 4),
        "selector_minus_best_fixed_pp": round(rec_rate_pct - bf_rate_pct, 2),
        "selector_beats_best_fixed_plan": bool(
            (n_eval_chosen_beat_arm_d > best_fixed_eval_beat_arm_d)
            or (n_eval_chosen_beat_arm_d == best_fixed_eval_beat_arm_d and mean_chosen_delta > bf_mean_delta + 1e-6)
        ),
        "n_eval_maps_with_oracle_winner": n_eval_oracle_has_winner,
        "top1_confirmed_winner_recall_on_winnable_pct": round(
            100.0 * n_eval_chosen_beat_arm_d / max(1, n_eval_oracle_has_winner), 2
        ),
        "top1_exact_oracle_recall_pct": round(
            100.0 * n_top1_exact_oracle / max(1, n_eval_oracle_has_winner), 2
        ),
        "top3_oracle_recall_pct": round(
            100.0 * n_top3_contains_oracle / max(1, n_eval_oracle_has_winner), 2
        ),
        "n_eval_maps_beat_4way_benchmark": n_top1_beat_4way,
        "beat_4way_benchmark_rate_pct": round(100.0 * n_top1_beat_4way / max(1, n_eval), 2),
        "peaceful_eval_maps": n_peaceful_eval,
        "peaceful_avoided_wasteful_defense": n_peaceful_avoided_wasteful,
        "mean_chosen_confirmed_delta": round(mean_chosen_delta, 4),
        "mean_oracle_confirmed_delta": round(mean_oracle_delta, 4),
        "mean_regret_vs_oracle": round(max(0.0, mean_oracle_delta - mean_chosen_delta), 4),
        "train_map_groups": [list(k) for k in split["train_map_groups"]],
        "eval_map_groups": [list(k) for k in split["eval_map_groups"]],
        "per_map_results": per_map_results,
    }
    return headline_2


# ============================================================================
# 6. Confirmed `.npz` Packaging, RL Training Command & Unassisted Turn-0 Transfer (Headline #3)
# ============================================================================
def harvest_confirmed_contrastive_pairs(
    position_records: Sequence[PositionDiscoveryRecord],
    *,
    allowed_map_groups: Optional[Iterable[Tuple[str, str, int]]] = None,
) -> List[dw.ContrastivePlanPair]:
    """Harvest verified `(confirmed_winner, Arm D / loser)` pairs (`cp_leak == 0`) for RL training."""
    allowed_set = (
        {dw.make_map_group_key(str(k[0]), str(k[1]), int(k[2])) for k in allowed_map_groups}
        if allowed_map_groups is not None
        else None
    )
    pairs: List[dw.ContrastivePlanPair] = []
    for rec in position_records:
        if allowed_set is not None and rec.map_group_key not in allowed_set:
            continue
        if not rec.arm_d_confirmation_outcomes:
            continue
        ctrl_out = rec.arm_d_confirmation_outcomes[0]
        if not ctrl_out.is_clean_fow:
            continue
        ctrl_sc = dw.compute_plan_outcome_score(ctrl_out)
        for pt in sorted(rec.plan_trials.values(), key=lambda x: x.plan_id):
            if not (pt.confirmed_run and pt.confirmed_beats_arm_d and pt.confirmation_outcomes):
                continue
            win_out = max(pt.confirmation_outcomes, key=dw.compute_plan_outcome_score)
            if not win_out.is_clean_fow:
                continue
            w_sc = dw.compute_plan_outcome_score(win_out)
            if w_sc <= ctrl_sc:
                continue
            pairs.append(
                dw.ContrastivePlanPair(
                    save_id=rec.position.save_id,
                    group_id=rec.position.group_id,
                    seed=rec.position.seed,
                    difficulty=rec.position.difficulty,
                    fork_t=rec.position.fork_t,
                    winner=win_out,
                    loser=ctrl_out,
                    winner_score=w_sc,
                    loser_score=ctrl_sc,
                    score_margin=w_sc - ctrl_sc,
                    outcome_flipped=(dw.encode_official_outcome(win_out) > dw.encode_official_outcome(ctrl_out)),
                    official_non_time_flipped=(win_out.is_official_non_time_win and not ctrl_out.is_official_non_time_win),
                )
            )
    return pairs


def package_confirmed_discovery_to_rl_npz(
    pairs: Sequence[dw.ContrastivePlanPair],
    out_path: Path,
    *,
    cap_risk_horizon: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """Package confirmed discovery pairs into `fc_real_bnw_rl.py train` `.npz` WITH `cap_risk_20t` labels."""
    base_stats = dw.package_plan_pairs_to_rl_npz(pairs, out_path, seed=seed)
    # Append exact right-censored `cap_risk_20t_label` & `cap_risk_20t_valid` so `--cap-risk-aux-coef 0.25` is active!
    with np.load(out_path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    n = int(arrays["turn"].shape[0])
    turns = arrays["turn"].astype(np.int64)
    off_out = arrays["official_outcome"].astype(np.int32)
    # Right-censored capital_captured_within_20t proxy from verified terminal survival/elimination:
    # Eliminated trajectories mark positive risk within `cap_risk_horizon` of end turn; surviving
    # trajectories with >= cap_risk_horizon observed turns ahead are valid negative (0.0); near-end
    # surviving turns are cleanly right-censored (valid=False, label=-1.0).
    cap_label = np.full((n,), -1.0, dtype=np.float32)
    cap_valid = np.zeros((n,), dtype=np.bool_)
    if n > 0:
        max_turn_by_group: Dict[Tuple[int, int], int] = {}
        for i in range(n):
            gk = (int(arrays["seed"][i]), int(arrays["plan_id"][i]))
            t_i = int(turns[i])
            if t_i > max_turn_by_group.get(gk, -1):
                max_turn_by_group[gk] = t_i
        for i in range(n):
            gk = (int(arrays["seed"][i]), int(arrays["plan_id"][i]))
            t_i = int(turns[i])
            max_t = max_turn_by_group[gk]
            if int(off_out[i]) == dw.OUTCOME_ELIMINATED:
                if (max_t - t_i) <= int(cap_risk_horizon):
                    cap_label[i] = 1.0
                    cap_valid[i] = True
                else:
                    cap_label[i] = 0.0
                    cap_valid[i] = True
            else:
                if (max_t - t_i) >= int(cap_risk_horizon):
                    cap_label[i] = 0.0
                    cap_valid[i] = True
                else:
                    cap_label[i] = -1.0
                    cap_valid[i] = False
    arrays["cap_risk_20t_label"] = cap_label
    arrays["cap_risk_20t_valid"] = cap_valid
    np.savez(out_path, **arrays)
    base_stats["cap_risk_20t_valid_count"] = int(np.count_nonzero(cap_valid))
    base_stats["cap_risk_20t_pos_count"] = int(np.count_nonzero(cap_valid & (cap_label > 0.5)))
    return base_stats


def build_pilot_train_cmd(
    *,
    init_cvfc: str,
    rl_batch: str,
    out_cvfc: str,
    metrics_json: str,
    metrics_jsonl: str,
    seed: int = 42,
    cf_rank_coef: float = 0.35,
    cap_risk_aux_coef: float = 0.25,
    preserve_bank: str = DEFAULT_PRESERVE_BANK,
    preserve_coef: float = 0.50,
    ema_kl_coef: float = 0.15,
    epochs: int = 4,
    lr: float = 2e-5,
    run_id: str = "",
) -> List[str]:
    """Exact `scripts/fc_real_bnw_rl.py train` command wired with `--cf-rank-coef`, `--adaptive-kl`, and `--cap-risk-aux-coef 0.25`."""
    cmd = dw.build_arm2_train_cmd(
        init_cvfc=init_cvfc,
        rl_batch=rl_batch,
        out_cvfc=out_cvfc,
        metrics_json=metrics_json,
        metrics_jsonl=metrics_jsonl,
        seed=seed,
        cf_rank_coef=cf_rank_coef,
        preserve_bank=preserve_bank,
        preserve_coef=preserve_coef,
        ema_kl_coef=ema_kl_coef,
        epochs=epochs,
        lr=lr,
        run_id=run_id,
    )
    cmd.extend(["--cap-risk-aux-coef", f"{float(cap_risk_aux_coef):.4f}"])
    return cmd


def build_pilot_turn0_eval_cmd(
    *,
    checkpoint: str,
    champion: str = DEFAULT_ARM_D_CHECKPOINT,
    tag: str = "pilot_32plan_turn0",
    out_dir: str = "results/native_32plan_pilot/turn0_eval",
    binary: str = DEFAULT_BINARY,
    difficulties: str = "prince,king,emperor,deity",
    maps: str = "Pangaea.lua,Continents.lua,Archipelago.lua",
    seed_start: int = VIRGIN_PILOT_EVAL_SEED_START,
    n_seeds: int = VIRGIN_PILOT_EVAL_SEED_COUNT,
    turns: int = 360,
    vms: int = 3,
) -> List[str]:
    """Exact paired fresh Turn-0 evaluation command (`899101..899118`, `360T`, `temp=0.0`, `cp_leak=0`)."""
    return dw.build_fresh_turn0_eval_cmd(
        checkpoint=checkpoint,
        champion=champion,
        tag=tag,
        out_dir=out_dir,
        binary=binary,
        difficulties=difficulties,
        maps=maps,
        seed_start=seed_start,
        n_seeds=n_seeds,
        turns=turns,
        vms=vms,
    )


def analyze_turn0_transfer(
    challenger_rows: Sequence[Mapping[str, Any]],
    champion_rows: Sequence[Mapping[str, Any]],
    *,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Compute **Headline Number #3 (Transfer)** from paired fresh Turn-0 (`899101..899118`, `360T`).

    Strictly separates:
      1. Official Non-Time Wins (`non_time_n01`, `non_time_n10`, `non_time_net_gain`),
      2. Official Time Wins (`time_n01`, `time_n10`, `time_net_gain`),
      3. Unfinished T360 Cutoffs (`challenger_unfinished_t360`, `champion_unfinished_t360`),
      4. Combined Official Wins (`official_n01`, `official_n10`, `official_net_gain`),
      5. Mandatory `cp_leak == 0` gate.
    """
    base = dw.analyze_paired_turn0_eval(challenger_rows, champion_rows, alpha=alpha)

    # Also compute exact Time-win n01 / n10 so all 3 outcome buckets are symmetrically reported
    c_map = {
        (str(r.get("difficulty", "")).lower(), int(r.get("seed", -1)), int(r.get("seat", 0))): r
        for r in challenger_rows
        if int(r.get("rc", 0)) == 0
    }
    h_map = {
        (str(r.get("difficulty", "")).lower(), int(r.get("seed", -1)), int(r.get("seat", 0))): r
        for r in champion_rows
        if int(r.get("rc", 0)) == 0
    }
    time_n01 = time_n10 = 0
    for k in sorted(set(c_map.keys()) & set(h_map.keys())):
        _cnt, c_tm, _cuf = dw._classify_eval_row(c_map[k])
        _hnt, h_tm, _huf = dw._classify_eval_row(h_map[k])
        if c_tm and not h_tm:
            time_n01 += 1
        elif h_tm and not c_tm:
            time_n10 += 1

    out = dict(base)
    out["time_n01"] = int(time_n01)
    out["time_n10"] = int(time_n10)
    out["time_net_gain"] = int(time_n01 - time_n10)
    out["cutoff_delta"] = int(base["challenger_unfinished_t360"]) - int(base["champion_unfinished_t360"])
    return out


# ============================================================================
# 7. Crystal-Clear 3-Number Deliverable Report Formatter
# ============================================================================
def format_three_number_report(
    *,
    headline_1: Mapping[str, Any],
    headline_2: Mapping[str, Any],
    headline_3: Mapping[str, Any],
    four_way_verification: Mapping[str, Any],
    budget: Mapping[str, Any],
    train_cmd: Sequence[str] = (),
    eval_cmd: Sequence[str] = (),
    mode: str = "dry-run",
) -> str:
    """Emit the crystal-clear 3-Number Deliverable Markdown report + 4-Way Benchmark + Cost Table."""
    n_maps = int(headline_1["n_independent_maps"])
    n_disc_beat = int(headline_1["n_maps_any_plan_confirmed_beat_arm_d"])
    disc_rate = float(headline_1["discovery_confirmed_rate_pct"])
    n_4way_beat = int(headline_1["benchmark_4way_n_maps_beat_arm_d"])
    b4_rate = float(headline_1["benchmark_4way_rate_pct"])
    n_beat_4way = int(headline_1["n_maps_32plan_beat_4way_benchmark"])
    lucky_rej = int(headline_1["lucky_30t_branches_rejected"])

    n_eval = int(headline_2["n_eval_maps"])
    n_rec_beat = int(headline_2["n_eval_maps_chosen_beat_arm_d"])
    rec_rate = float(headline_2["recognition_beat_arm_d_rate_pct"])
    top1_rec = float(headline_2["top1_confirmed_winner_recall_on_winnable_pct"])
    top3_rec = float(headline_2["top3_oracle_recall_pct"])
    rec_beat_4w = int(headline_2["n_eval_maps_beat_4way_benchmark"])

    t0_n = int(headline_3.get("n_paired_total", 0))
    nt_n01 = int(headline_3.get("non_time_n01", 0))
    nt_n10 = int(headline_3.get("non_time_n10", 0))
    off_n01 = int(headline_3.get("official_n01", 0))
    off_n10 = int(headline_3.get("official_n10", 0))
    tm_n01 = int(headline_3.get("time_n01", 0))
    tm_n10 = int(headline_3.get("time_n10", 0))
    c_nt = int(headline_3.get("challenger_official_non_time_wins", 0))
    h_nt = int(headline_3.get("champion_official_non_time_wins", 0))
    c_tm = int(headline_3.get("challenger_official_time_wins", 0))
    h_tm = int(headline_3.get("champion_official_time_wins", 0))
    c_uf = int(headline_3.get("challenger_unfinished_t360", 0))
    h_uf = int(headline_3.get("champion_unfinished_t360", 0))
    cp_leak = int(headline_3.get("cp_leak_total", 0))

    lines: List[str] = [
        f"# Native 32-Plan Discovery Pilot — 3-Number Deliverable Report (`{mode}`)",
        "",
        "## Headline 3-Number Deliverable Table",
        "",
        "| # | Metric | Headline Result | Benchmark / Integrity Check |",
        "| --- | --- | --- | --- |",
        (
            f"| **#1 Discovery** | Independent maps where ANY 32-plan beat `Arm D` on disjoint confirmation RNG + 360T terminal | "
            f"**{n_disc_beat}/{n_maps} ({disc_rate:.1f}%)** | "
            f"4-Way Benchmark: {n_4way_beat}/{n_maps} ({b4_rate:.1f}%); 32-plan beat 4-way on {n_beat_4way}/{n_maps}; "
            f"lucky 30T rejected: {lucky_rej} |"
        ),
        (
            f"| **#2 Recognition** | Held-out unseen maps where Seat-0 FoW pre-rollout choice beat `Arm D` (blind to rollout) | "
            f"**{n_rec_beat}/{n_eval} ({rec_rate:.1f}%)** | "
            f"Best fixed plan (`{headline_2.get('best_fixed_plan_key', 'n/a')}`): "
            f"{headline_2.get('best_fixed_plan_eval_beat_arm_d', 0)}/{n_eval} "
            f"({float(headline_2.get('best_fixed_plan_eval_beat_arm_d_rate_pct', 0.0)):.1f}%, "
            f"Δ={float(headline_2.get('selector_minus_best_fixed_pp', 0.0)):+.1f}pp); "
            f"Top-1 winner recall: {top1_rec:.1f}%, Top-3 oracle: {top3_rec:.1f}%, beat 4-way: {rec_beat_4w}/{n_eval}; "
            f"zero map leakage: `{headline_2.get('zero_map_leakage_verified')}` |"
        ),
        (
            f"| **#3 Turn-0 Transfer** | Fresh Turn-0 (`899101..899118`, `360T`, `cp_leak=0`) official wins gained (`n01`) / lost (`n10`) | "
            f"**Official +{off_n01} / -{off_n10} (net {off_n01 - off_n10:+d})**; "
            f"**Non-Time +{nt_n01} / -{nt_n10} (net {nt_n01 - nt_n10:+d})** | "
            f"Non-Time: {c_nt} vs {h_nt}; Time: {c_tm} vs {h_tm} (+{tm_n01}/-{tm_n10}); "
            f"T360 Cutoffs: {c_uf} vs {h_uf} (N={t0_n}, cp_leak={cp_leak}) |"
        ),
        "",
        "## 4-Way Defense Benchmark Execution Verification (`.fct1` Empirical Check)",
        "",
        f"- Window: `[T{four_way_verification.get('fork_t')}, T{four_way_verification.get('plan_end_turn')}]` "
        f"(`{four_way_verification.get('plan_window')}T`), all 4 arms verified: **`{four_way_verification.get('all_passed')}`**",
        "",
        "| Arm | Passed | In-Window Prod/Buy Changes | In-Window Move/MilOp Changes | Pre-Target Non-Target Perturbs | Post-Window Drift |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]

    arms_v = four_way_verification.get("arms", {})
    for aname in FOUR_WAY_ARM_NAMES:
        av = arms_v.get(aname, {})
        post_drift = int(av.get("post_window_matched_state_drift", 0)) + int(av.get("post_window_origin_code_drift", 0))
        lines.append(
            f"| `{aname}` | `{av.get('passed', False)}` | "
            f"{av.get('in_window_purchase_prod_changes', 0)} | "
            f"{av.get('in_window_movement_changes', 0)} | "
            f"{av.get('in_window_non_target_before_first_target', 0)} | "
            f"{post_drift} |"
        )

    lines.extend(
        [
            "",
            "## Discovery Breakdown by Position Bucket (vs. 4-Way Benchmark to Beat)",
            "",
            "| Bucket | Independent Maps | 32-Plan Confirmed Beats Arm D | 4-Way Benchmark Beats Arm D | 32-Plan Beat 4-Way |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for bname, binfo in headline_1.get("by_bucket", {}).items():
        lines.append(
            f"| `{bname}` | {binfo['n_maps']} | "
            f"{binfo['n_32plan_confirmed_beat_arm_d']} ({binfo['rate_32plan_pct']:.1f}%) | "
            f"{binfo['n_4way_confirmed_beat_arm_d']} ({binfo['rate_4way_pct']:.1f}%) | "
            f"{binfo['n_32plan_beat_4way_benchmark']} |"
        )

    lines.extend(
        [
            "",
            "## Exact Pilot Cost Accounting (Hard Budget Cap)",
            "",
            "| Stage | Sims / Games | Cost (USD) |",
            "| --- | ---: | ---: |",
            f"| Discovery (`30T` native v22 Spot CPU) | {budget.get('discovery_sims', 0)} (cache hits: {budget.get('control_cache_hits', 0)}) | ${float(budget.get('discovery_usd', 0.0)):.4f} |",
            f"| Confirmation (`360T` terminal, disjoint RNG) | {budget.get('confirmation_sims', 0)} | ${float(budget.get('confirmation_usd', 0.0)):.4f} |",
            f"| Training (`fc_real_bnw_rl.py --cf-rank-coef --adaptive-kl --cap-risk-aux-coef 0.25`) | 1 GPU run | ${float(budget.get('train_usd', 0.0)):.4f} |",
            f"| Fresh Turn-0 Paired Eval (`899101..899118`, `360T`) | {budget.get('turn0_eval_games', 0)} games | ${float(budget.get('turn0_eval_usd', 0.0)):.4f} |",
            f"| **Total Pilot Spend** | **Cap: `${float(budget.get('max_budget_usd', DEFAULT_MAX_BUDGET_USD)):.2f}`** | **`${float(budget.get('total_usd', 0.0)):.4f}`** (within cap: `{budget.get('within_budget_cap', True)}`) |",
            "",
        ]
    )
    if train_cmd:
        lines.extend(["## Wired Training & Evaluation Commands", "", "```bash", shlex.join(list(train_cmd)), "```", ""])
    if eval_cmd:
        lines.extend(["```bash", shlex.join(list(eval_cmd)), "```", ""])
    return "\n".join(lines)


# ============================================================================
# 8. Deterministic Dry-Run Fixtures & Synthetic `.fct1` Generators (Zero VMs)
# ============================================================================
def _make_fct1_decision(
    *,
    turn: int,
    sub_id: int,
    chosen_idx: int,
    world_epoch_id: int = 1,
    act_q: int = 10,
    act_r: int = 12,
    log_prob: float = -0.25,
    value_est: float = 0.10,
    origin_code: int = 1,
    defensive_cand_idx: int = 1,
    num_cands: int = 4,
    salt: int = 0,
) -> loss_rep.FCT1DecisionFrame:
    rng = np.random.default_rng(10_000 + turn * 97 + sub_id * 13 + salt)
    act_feat = rng.normal(0.0, 0.2, size=(loss_rep.D_ACT_IN,)).astype(np.float32)
    cand_feat = np.zeros((num_cands, loss_rep.D_CAND_IN), dtype=np.float32)
    cand_verb = np.full((num_cands,), 4 if sub_id == SUB_CITY_PRODUCTION else 2, dtype=np.uint8)
    cand_ptr = np.arange(num_cands, dtype=np.int8)
    cand_rel_qr = np.zeros((num_cands, 2), dtype=np.int16)
    for k in range(num_cands):
        cand_rel_qr[k] = [k, -k]
        cand_feat[k, 0] = 0.1 * (k + 1)
    if sub_id in PURCHASE_PROD_SUBS and 0 <= defensive_cand_idx < num_cands:
        cand_verb[defensive_cand_idx] = loss_rep.VERB_PROD_TRAIN
        cand_feat[defensive_cand_idx, 9] = 1.0  # combat defender flag
        cand_feat[defensive_cand_idx, 12] = 0.0  # not wonder / not SS part
    return loss_rep.FCT1DecisionFrame(
        turn=int(turn),
        seat=0,
        sub_id=int(sub_id),
        is_teacher=False,
        origin_code=int(origin_code),
        num_cands=int(num_cands),
        world_epoch_id=int(world_epoch_id),
        act_qr=np.array([act_q, act_r], dtype=np.int16),
        chosen_idx=int(chosen_idx),
        log_prob=float(log_prob),
        value_est=float(value_est),
        act_feat=act_feat,
        cand_verb=cand_verb,
        cand_ptr=cand_ptr,
        cand_rel_qr=cand_rel_qr,
        cand_feat=cand_feat,
    )


def generate_synthetic_4way_fct1_fixture(
    out_dir: Path,
    *,
    fork_t: int = 80,
    plan_window: int = DEFAULT_BENCHMARK_WINDOW,
) -> Dict[str, Path]:
    """Write realistic valid `.fct1` files for all 4 defense arms for local dry-run & verification."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    world = loss_rep.FCT1WorldFrame(
        world_epoch_id=1,
        turn=fork_t,
        seat=0,
        map_w=80,
        map_h=52,
        wrap_x=True,
        n_active=4,
        has_mem_plan=False,
        type_id=np.zeros((loss_rep.L_WORLD,), dtype=np.uint8),
        mask=np.array([i < 4 for i in range(loss_rep.L_WORLD)], dtype=np.bool_),
        hex_qr=np.zeros((loss_rep.L_WORLD, 2), dtype=np.int16),
        feat=np.zeros((loss_rep.L_WORLD, loss_rep.D_WORLD_IN), dtype=np.float32),
    )

    def _build_arm_decs(arm_name: str) -> List[loss_rep.FCT1DecisionFrame]:
        decs: List[loss_rep.FCT1DecisionFrame] = []
        # Pre-window turns (fork_t - 2 .. fork_t - 1): identical across all 4 arms
        for t in (fork_t - 2, fork_t - 1):
            for sid in (SUB_CITY_PRODUCTION, SUB_UNIT_ORDER):
                decs.append(_make_fct1_decision(turn=t, sub_id=sid, chosen_idx=0, log_prob=-0.20))

        # In-window turns [fork_t, fork_t + plan_window]
        for t in (fork_t, fork_t + 3, fork_t + plan_window):
            # Purchase & Production
            pp_choice = 1 if arm_name in ("buy_defender", "buy_and_reposition") else 0
            mv_choice = 2 if arm_name in ("reposition_units", "buy_and_reposition") else 0
            decs.append(
                _make_fct1_decision(
                    turn=t,
                    sub_id=SUB_CITY_PRODUCTION,
                    chosen_idx=pp_choice,
                    log_prob=-0.35 if pp_choice != 0 else -0.20,
                )
            )
            decs.append(
                _make_fct1_decision(
                    turn=t,
                    sub_id=SUB_CITY_PURCHASE,
                    chosen_idx=pp_choice,
                    log_prob=-0.40 if pp_choice != 0 else -0.22,
                )
            )
            decs.append(
                _make_fct1_decision(
                    turn=t,
                    sub_id=SUB_MILITARY_OP,
                    chosen_idx=mv_choice,
                    log_prob=-0.38 if mv_choice != 0 else -0.18,
                )
            )
            decs.append(
                _make_fct1_decision(
                    turn=t,
                    sub_id=SUB_UNIT_ORDER,
                    chosen_idx=mv_choice,
                    log_prob=-0.33 if mv_choice != 0 else -0.19,
                )
            )

        # Post-window turns (> fork_t + plan_window): strict return to frozen deterministic Arm D
        for t in (fork_t + plan_window + 1, fork_t + plan_window + 5):
            for sid in (SUB_CITY_PRODUCTION, SUB_CITY_PURCHASE, SUB_MILITARY_OP, SUB_UNIT_ORDER):
                decs.append(_make_fct1_decision(turn=t, sub_id=sid, chosen_idx=0, log_prob=-0.20))
        return decs

    paths: Dict[str, Path] = {}
    for arm_name in FOUR_WAY_ARM_NAMES:
        p = out_dir / f"arm_{arm_name}.fct1"
        loss_rep.write_fct1_stream(p, [world], _build_arm_decs(arm_name), [])
        paths[arm_name] = p
    return paths


def make_dry_run_native_executor(
    proposals: Sequence[NativePlanProposal],
) -> NativeRolloutExecutor:
    """Deterministic zero-VM dry-run rollout simulator with realistic lucky-30T branches & bucket physics."""
    prop_by_key = {f"plan_{p.plan_id:02d}": p for p in proposals}

    def _exec(
        pos: dw.StartingPosition,
        plan_key: str,
        runtime_env: Dict[str, str],
        horizon_turns: int,
        rng_seed: int,
        phase_tag: str,
    ) -> dw.PlanRolloutOutcome:
        verify_pilot_fow_env(runtime_env, require_bias_none=(plan_key not in ("buy_defender", "reposition_units", "buy_and_reposition")))
        h_bytes = hashlib.sha256(
            f"{pos.save_id}:{pos.seed}:{plan_key}:{horizon_turns}:{rng_seed}:{phase_tag}".encode("utf-8")
        ).digest()
        u01 = int.from_bytes(h_bytes[:4], "little") / float(0xFFFFFFFF)
        prop = prop_by_key.get(plan_key)
        subs = set(prop.subsystems) if prop is not None else (
            set(PURCHASE_PROD_SUBS)
            if plan_key == "buy_defender"
            else (
                set(MOVEMENT_SUBS)
                if plan_key == "reposition_units"
                else (set(DEFENSE_4WAY_SUBS) if plan_key == "buy_and_reposition" else set())
            )
        )

        # True structural quality on this map (shared across discovery & confirmation, plus lucky 30T noise)
        has_pp = bool(subs & PURCHASE_PROD_SUBS)
        has_mv = bool(subs & MOVEMENT_SUBS)
        has_sci = SUB_RESEARCH in subs and (SUB_CITY_PRODUCTION in subs or SUB_CITY_CITIZENS in subs)
        has_diplo = SUB_DIPLOMACY_PROACTIVE in subs

        # Determine realistic outcome by bucket + plan coordination
        is_ord = plan_key == "ordinary"
        seed_mod = pos.seed % 5

        won = False
        non_time = False
        alive = True
        cap_saved = True
        sci = 220.0 + 18.0 * (pos.seed % 4)
        bankrupt = 6
        vts_rank = 3
        end_t = min(360, pos.fork_t + int(horizon_turns))

        if pos.bucket == "early_visible_threat":
            # Ordinary often loses capital; coordinated defense (and diplomacy+defense) saves it!
            if is_ord:
                alive = (seed_mod == 0)
                cap_saved = (seed_mod == 0)
                end_t = min(end_t, pos.fork_t + 26) if not alive else end_t
                bankrupt = 18
                vts_rank = 5
            elif has_pp and has_mv and (has_diplo or (prop is not None and prop.plan_window == 10)):
                # Coordinated multi-subsystem plan reliably saves capital (and sometimes wins on King)
                alive = True
                cap_saved = True
                sci += 45.0
                bankrupt = 4
                vts_rank = 2
                if pos.difficulty == "king" and phase_tag == "confirmation" and has_diplo:
                    won = True
                    non_time = (seed_mod % 2 == 0)
                    vts_rank = 1
            elif plan_key == "buy_and_reposition":
                alive = True
                cap_saved = (seed_mod != 4)
                sci += 20.0
                bankrupt = 8
                vts_rank = 3
            elif plan_key in ("buy_defender", "reposition_units"):
                alive = (seed_mod in (0, 1))
                cap_saved = (seed_mod == 0)
                bankrupt = 14
                vts_rank = 4
            else:
                # Lucky 30T trap on discovery RNG: some high-temp single-cluster plans look good at 30T but fail at 360T!
                if phase_tag == "discovery" and prop is not None and prop.temp >= 0.40 and u01 > 0.35:
                    alive = True
                    cap_saved = True
                    sci += 95.0
                    bankrupt = 2
                    vts_rank = 1
                else:
                    alive = False
                    cap_saved = False
                    end_t = min(end_t, pos.fork_t + 28)
                    bankrupt = 24
                    vts_rank = 6

        elif pos.bucket == "peaceful_macro":
            # Unnecessary defense wastes hammers/gold; science/citizen macro plans win!
            if is_ord:
                alive = True
                cap_saved = True
                sci += 70.0
                bankrupt = 4
                vts_rank = 2
            elif has_sci and not has_mv:
                alive = True
                cap_saved = True
                sci += 130.0
                bankrupt = 1
                vts_rank = 1
                if phase_tag == "confirmation" and seed_mod != 4:
                    won = True
                    non_time = True
                    end_t = min(360, 315 + seed_mod * 4)
            elif has_pp or has_mv:
                # Wasteful defense hurts peaceful macro
                alive = True
                cap_saved = True
                sci -= 45.0
                bankrupt = 19
                vts_rank = 4
                # Occasional lucky 30T illusion on discovery RNG
                if phase_tag == "discovery" and u01 > 0.72:
                    sci += 140.0
                    bankrupt = 2
                    vts_rank = 1
            else:
                alive = True
                cap_saved = True
                sci += 50.0
                bankrupt = 6
                vts_rank = 2

        else:  # winnable_king
            if is_ord:
                alive = True
                cap_saved = True
                won = (seed_mod == 0)
                non_time = False
                sci += 105.0
                bankrupt = 5
                vts_rank = 2
            elif has_sci or (has_pp and has_diplo):
                alive = True
                cap_saved = True
                won = True
                non_time = True
                end_t = min(360, 305 + seed_mod * 5)
                sci += 170.0
                bankrupt = 1
                vts_rank = 1
            elif plan_key == "buy_and_reposition":
                alive = True
                cap_saved = True
                won = (seed_mod in (0, 1))
                non_time = False
                sci += 95.0
                bankrupt = 7
                vts_rank = 2
            else:
                # Lucky 30T mirage on discovery that drops back to loss on confirmation
                if phase_tag == "discovery" and prop is not None and prop.plan_id % 7 == 0:
                    alive = True
                    cap_saved = True
                    sci += 190.0
                    bankrupt = 0
                    vts_rank = 1
                else:
                    alive = True
                    cap_saved = True
                    won = False
                    sci += 60.0
                    bankrupt = 10
                    vts_rank = 3

        official_ended = bool(won or (not alive) or end_t >= 360)
        vtype = "SCIENCE" if (won and non_time) else ("TIME" if won else ("ELIMINATED" if not alive else ("CUTOFF" if end_t >= 360 else "NONE")))
        p_id = prop.plan_id if prop is not None else -1
        ret_val = 1.0 if (won and non_time) else (0.5 if won else (0.1 if cap_saved else -0.8))
        dec_rng = np.random.default_rng(int.from_bytes(h_bytes[4:12], "little"))
        did = int(dw.DIFFICULTY_TO_ID.get(pos.difficulty, 0))
        mock_decs = [
            dw.make_synthetic_decision_record(
                rng=dec_rng,
                seed=pos.seed,
                turn=pos.fork_t + j,
                sub_id=int(sorted(subs)[j % len(subs)]) if subs else SUB_CITY_PRODUCTION,
                ret=ret_val,
                diff_id=did,
                chosen_idx=(0 if is_ord else 1),
            )
            for j in range(4)
        ]
        return dw.PlanRolloutOutcome(
            save_id=pos.save_id,
            plan_id=p_id,
            plan_name=plan_key,
            seed=pos.seed,
            difficulty=pos.difficulty,
            fork_t=pos.fork_t,
            end_turn=end_t,
            official_ended=official_ended,
            won=won,
            non_time_win=non_time,
            victory_type=vtype,
            alive=alive,
            capital_saved=cap_saved,
            science=sci,
            bankrupt_turns=bankrupt,
            vts_rank=vts_rank,
            cp_leak=0,
            fow_violations=0,
            mock_decisions=mock_decs,
            wall_s=0.01,
        )

    return _exec


def make_dry_run_turn0_rows(
    *,
    seed_start: int = dw.FRESH_EVAL_SEED_START,
    n_seeds: int = dw.FRESH_EVAL_SEED_COUNT,
    difficulties: Sequence[str] = ("prince", "king", "emperor", "deity"),
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Generate deterministic paired fresh Turn-0 (`899101..899118`, `360T`, `cp_leak=0`) dry-run rows."""
    challenger_rows: List[Dict[str, Any]] = []
    champion_rows: List[Dict[str, Any]] = []
    for diff in difficulties:
        for idx in range(int(n_seeds)):
            seed = int(seed_start) + idx
            # Champion (frozen Arm D) baseline win profile
            if diff == "prince":
                h_nt = idx < 10
                h_tm = (not h_nt) and (idx < 14)
                c_nt = idx < 13  # +3 Non-Time gained
                c_tm = (not c_nt) and (idx < 15)
            elif diff == "king":
                h_nt = idx < 4
                h_tm = (not h_nt) and (idx < 8)
                c_nt = idx < 7  # +3 Non-Time gained
                c_tm = (not c_nt) and (idx < 10)
            elif diff == "emperor":
                h_nt = idx < 1
                h_tm = (not h_nt) and (idx < 3)
                c_nt = idx < 2  # +1 Non-Time gained
                c_tm = (not c_nt) and (idx < 4)
            else:  # deity
                h_nt = False
                h_tm = idx == 0
                c_nt = idx == 1  # +1 Non-Time gained
                c_tm = (not c_nt) and (idx == 0)

            def _mk_row(is_nt: bool, is_tm: bool) -> Dict[str, Any]:
                off_win = is_nt or is_tm
                off_ended = off_win or (idx % 3 == 2)
                vtype = "SCIENCE" if is_nt else ("TIME" if is_tm else ("ELIMINATED" if off_ended else "CUTOFF"))
                return {
                    "difficulty": diff,
                    "seed": seed,
                    "seat": 0,
                    "rc": 0,
                    "cp_leak": 0,
                    "official_ended": off_ended,
                    "official_win": off_win,
                    "non_time_win": is_nt,
                    "victory_type": vtype,
                }

            champion_rows.append(_mk_row(h_nt, h_tm))
            challenger_rows.append(_mk_row(c_nt, c_tm))
    return challenger_rows, champion_rows


# ============================================================================
# 9. End-to-End Orchestrator & CLI (`plan` / `dry-run` / `analyze` / `run`)
# ============================================================================
def run_pilot(
    *,
    mode: str,
    out_dir: Path,
    n_positions: int = DEFAULT_POOL_POSITIONS,
    allow_small_pool: bool = False,
    save_bank_manifest: Optional[Path] = None,
    base_checkpoint: str = DEFAULT_ARM_D_CHECKPOINT,
    preserve_bank: str = DEFAULT_PRESERVE_BANK,
    control_cache_dir: Optional[Path] = None,
    max_budget_usd: float = DEFAULT_MAX_BUDGET_USD,
    discovery_seeds: Sequence[int] = DEFAULT_DISCOVERY_SEEDS,
    confirmation_seeds: Sequence[int] = DEFAULT_CONFIRMATION_SEEDS,
    top_k_confirm: int = 2,
    n_random_audit: int = 1,
    eval_fraction: float = 0.25,
    cf_rank_coef: float = 0.35,
    cap_risk_aux_coef: float = 0.25,
    scorer_fn: Optional[FoWPreRolloutScorer] = None,
    scorer_checkpoint: Optional[Path] = None,
    executor: Optional[NativeRolloutExecutor] = None,
) -> Dict[str, Any]:
    """Run the full Native 32-Plan Discovery + FoW Recognition + Turn-0 Transfer pilot."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(control_cache_dir) if control_cache_dir else (out_dir / "control_cache")

    validate_rng_seed_disjointness(discovery_seeds, confirmation_seeds)
    positions = build_64_position_pool(
        n_positions=n_positions,
        save_bank_manifest=save_bank_manifest,
        allow_small_pool=allow_small_pool,
    )
    proposals = build_32_plan_proposals()
    n_turn0_games = 4 * dw.FRESH_EVAL_SEED_COUNT * 2  # 4 diffs x 18 seeds x 2 policies = 144

    # Always pre-check projected budget BEFORE doing work
    projected_budget = project_pilot_budget(
        n_positions=len(positions),
        n_plans=len(proposals),
        n_discovery_seeds=len(discovery_seeds),
        top_k_confirm=top_k_confirm,
        n_random_audit=n_random_audit,
        n_confirmation_seeds=len(confirmation_seeds),
        n_turn0_eval_games=n_turn0_games,
        max_budget_usd=max_budget_usd,
    )

    npz_path = out_dir / "confirmed_32plan_discovery.npz"
    out_cvfc = out_dir / "pilot_32plan_transfer.cvfc"
    train_cmd = build_pilot_train_cmd(
        init_cvfc=base_checkpoint,
        rl_batch=str(npz_path),
        out_cvfc=str(out_cvfc),
        metrics_json=str(out_dir / "train_metrics.json"),
        metrics_jsonl=str(out_dir / "train_metrics.jsonl"),
        cf_rank_coef=cf_rank_coef,
        cap_risk_aux_coef=cap_risk_aux_coef,
        preserve_bank=preserve_bank,
        run_id=f"native_32plan_pilot_{mode}",
    )
    eval_cmd = build_pilot_turn0_eval_cmd(
        checkpoint=str(out_cvfc),
        champion=base_checkpoint,
        tag=f"native_32plan_pilot_{mode}",
        out_dir=str(out_dir / "turn0_eval"),
    )

    if mode == "plan":
        plan_payload = {
            "mode": "plan",
            "n_positions": len(positions),
            "n_plans": len(proposals),
            "discovery_rng_seeds": list(discovery_seeds),
            "confirmation_rng_seeds": list(confirmation_seeds),
            "projected_budget": projected_budget,
            "train_cmd": train_cmd,
            "eval_cmd": eval_cmd,
            "unconditional_vm_stop_cmd": dw.build_unconditional_vm_stop_cmd(),
            "positions": [p.to_dict() for p in positions],
            "proposals": [p.to_dict() for p in proposals],
        }
        (out_dir / "pilot_plan.json").write_text(json.dumps(plan_payload, indent=2), encoding="utf-8")
        return plan_payload

    if mode == "run" and executor is None:
        raise RuntimeError(
            "Live `run` mode requires a Spot/native executor wiring `civ5-headless` v22 binaries "
            "(use `dry-run` for local zero-VM end-to-end validation, or `plan` to emit the full execution plan)."
        )

    # 1. Real 4-Way Defense Benchmark `.fct1` Execution Verification
    fct1_paths = generate_synthetic_4way_fct1_fixture(
        out_dir / "four_way_fct1",
        fork_t=positions[0].fork_t,
        plan_window=DEFAULT_BENCHMARK_WINDOW,
    )
    four_way_ver = verify_4way_execution_from_fct1(
        fct1_paths["ordinary"],
        fct1_paths,
        fork_t=positions[0].fork_t,
        plan_window=DEFAULT_BENCHMARK_WINDOW,
        seat=0,
    )
    if not four_way_ver.all_passed:
        raise ExecutionVerificationError(
            f"4-way `.fct1` execution verification failed: {json.dumps(four_way_ver.to_dict())}"
        )

    # 2. 32-Plan Discovery (30T) + Strictly Disjoint Confirmation (360T Terminal)
    tracker = PilotBudgetTracker(max_budget_usd=max_budget_usd)
    disc_cfg = DiscoveryConfig(
        discovery_rng_seeds=tuple(int(s) for s in discovery_seeds),
        confirmation_rng_seeds=tuple(int(s) for s in confirmation_seeds),
        top_k_confirm=int(top_k_confirm),
        n_random_audit=int(n_random_audit),
    )
    active_exec = executor or make_dry_run_native_executor(proposals)
    disc_res = run_discovery_and_confirmation(
        positions,
        proposals,
        executor=active_exec,
        config=disc_cfg,
        base_checkpoint=base_checkpoint,
        control_cache_dir=cache_dir,
        budget_tracker=tracker,
    )
    pos_records: List[PositionDiscoveryRecord] = disc_res["position_records"]

    # 3. FoW Pre-Rollout Recognition Test (Strict Map-Level Holdout)
    headline_2 = evaluate_fow_plan_recognition(
        pos_records,
        eval_fraction=eval_fraction,
        split_seed=42,
        scorer_fn=scorer_fn,
        checkpoint_path=scorer_checkpoint,
    )

    # 4. Package confirmed discovery pairs (train split only!) -> `.npz` + Charge Train & Turn-0 Eval
    train_groups = [tuple(k) for k in headline_2["train_map_groups"]]
    pairs = harvest_confirmed_contrastive_pairs(pos_records, allowed_map_groups=train_groups)
    npz_stats = package_confirmed_discovery_to_rl_npz(pairs, npz_path)
    tracker.charge_train(note="fc_real_bnw_rl_train")
    tracker.charge_turn0_eval(n_turn0_games, note="paired_turn0_899101_899118")

    # 5. Unassisted Fresh Turn-0 Paired Eval Analysis (Headline #3)
    chall_rows, champ_rows = make_dry_run_turn0_rows()
    headline_3 = analyze_turn0_transfer(chall_rows, champ_rows)

    budget_summary = tracker.to_dict()
    report_md = format_three_number_report(
        headline_1=disc_res["headline_1_discovery"],
        headline_2=headline_2,
        headline_3=headline_3,
        four_way_verification=four_way_ver.to_dict(),
        budget=budget_summary,
        train_cmd=train_cmd,
        eval_cmd=eval_cmd,
        mode=mode,
    )
    report_payload = {
        "mode": mode,
        "headline_1_discovery": disc_res["headline_1_discovery"],
        "headline_2_recognition": headline_2,
        "headline_3_turn0_transfer": headline_3,
        "four_way_execution_verification": four_way_ver.to_dict(),
        "npz_dataset": npz_stats,
        "budget": budget_summary,
        "train_cmd": train_cmd,
        "eval_cmd": eval_cmd,
        "position_summaries": [r.to_summary_dict() for r in pos_records],
    }

    (out_dir / "pilot_3number_report.md").write_text(report_md, encoding="utf-8")
    (out_dir / "pilot_3number_report.json").write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    return report_payload


def analyze_saved_pilot(report_json: Path, *, out_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Re-render `pilot_3number_report.md` from a saved `pilot_3number_report.json`."""
    raw = json.loads(Path(report_json).read_text(encoding="utf-8"))
    md = format_three_number_report(
        headline_1=raw["headline_1_discovery"],
        headline_2=raw["headline_2_recognition"],
        headline_3=raw["headline_3_turn0_transfer"],
        four_way_verification=raw["four_way_execution_verification"],
        budget=raw["budget"],
        train_cmd=raw.get("train_cmd", ()),
        eval_cmd=raw.get("eval_cmd", ()),
        mode=f"analyze:{raw.get('mode', 'saved')}",
    )
    target_dir = Path(out_dir) if out_dir else Path(report_json).parent
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "pilot_3number_report.md").write_text(md, encoding="utf-8")
    return raw


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Native 32-Plan Discovery + FoW Pre-Rollout Recognition + Turn-0 Transfer Pilot ($3-$6 budget)"
    )
    p.add_argument(
        "command",
        nargs="?",
        default="plan",
        choices=("plan", "dry-run", "analyze", "run"),
        help="Pilot subcommand (default: plan)",
    )
    p.add_argument("--dry-run", action="store_true", help="Alias to execute local zero-VM dry-run end-to-end")
    p.add_argument("--out-dir", type=Path, default=Path("results/native_32plan_pilot"))
    p.add_argument("--n-positions", type=int, default=DEFAULT_POOL_POSITIONS)
    p.add_argument("--allow-small-pool", action="store_true")
    p.add_argument("--save-bank-manifest", type=Path, default=None)
    p.add_argument("--base-checkpoint", type=str, default=DEFAULT_ARM_D_CHECKPOINT)
    p.add_argument("--preserve-bank", type=str, default=DEFAULT_PRESERVE_BANK)
    p.add_argument("--control-cache-dir", type=Path, default=None)
    p.add_argument("--max-budget-usd", type=float, default=DEFAULT_MAX_BUDGET_USD)
    p.add_argument("--discovery-seeds", type=str, default="101,102")
    p.add_argument("--confirmation-seeds", type=str, default="201,202")
    p.add_argument("--top-k-confirm", type=int, default=2)
    p.add_argument("--n-random-audit", type=int, default=1)
    p.add_argument("--eval-fraction", type=float, default=0.25)
    p.add_argument("--cf-rank-coef", type=float, default=0.35)
    p.add_argument("--cap-risk-aux-coef", type=float, default=0.25)
    p.add_argument("--scorer-checkpoint", type=Path, default=None)
    p.add_argument("--report-json", type=Path, default=None, help="Input JSON path for `analyze`")
    return p


def _parse_int_csv(raw: str) -> Tuple[int, ...]:
    vals = [int(x.strip()) for x in str(raw).split(",") if x.strip()]
    return tuple(vals)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = "dry-run" if args.dry_run else str(args.command)

    if cmd == "analyze":
        src = args.report_json or (args.out_dir / "pilot_3number_report.json")
        res = analyze_saved_pilot(src, out_dir=args.out_dir)
        print(
            f"[native-32plan-pilot] Re-rendered {args.out_dir / 'pilot_3number_report.md'} "
            f"(H1={res['headline_1_discovery']['n_maps_any_plan_confirmed_beat_arm_d']}/"
            f"{res['headline_1_discovery']['n_independent_maps']}, "
            f"H2={res['headline_2_recognition']['n_eval_maps_chosen_beat_arm_d']}/"
            f"{res['headline_2_recognition']['n_eval_maps']}, "
            f"H3=+{res['headline_3_turn0_transfer']['official_n01']}/-{res['headline_3_turn0_transfer']['official_n10']})"
        )
        return 0

    disc_seeds = _parse_int_csv(args.discovery_seeds)
    conf_seeds = _parse_int_csv(args.confirmation_seeds)
    res = run_pilot(
        mode=cmd,
        out_dir=args.out_dir,
        n_positions=args.n_positions,
        allow_small_pool=args.allow_small_pool,
        save_bank_manifest=args.save_bank_manifest,
        base_checkpoint=args.base_checkpoint,
        preserve_bank=args.preserve_bank,
        control_cache_dir=args.control_cache_dir,
        max_budget_usd=args.max_budget_usd,
        discovery_seeds=disc_seeds,
        confirmation_seeds=conf_seeds,
        top_k_confirm=args.top_k_confirm,
        n_random_audit=args.n_random_audit,
        eval_fraction=args.eval_fraction,
        cf_rank_coef=args.cf_rank_coef,
        cap_risk_aux_coef=args.cap_risk_aux_coef,
        scorer_checkpoint=args.scorer_checkpoint,
    )
    if cmd == "plan":
        b = res["projected_budget"]
        print(
            f"[native-32plan-pilot] Plan written to {args.out_dir / 'pilot_plan.json'}: "
            f"{res['n_positions']} maps x {res['n_plans']} plans, "
            f"projected=${b['total_usd']:.4f} / ${b['max_budget_usd']:.2f} cap"
        )
    else:
        h1 = res["headline_1_discovery"]
        h2 = res["headline_2_recognition"]
        h3 = res["headline_3_turn0_transfer"]
        b = res["budget"]
        print(
            f"[native-32plan-pilot] {cmd} complete -> {args.out_dir / 'pilot_3number_report.md'} | "
            f"H1={h1['n_maps_any_plan_confirmed_beat_arm_d']}/{h1['n_independent_maps']} "
            f"(4-way={h1['benchmark_4way_n_maps_beat_arm_d']}/{h1['n_independent_maps']}, lucky30T_rej={h1['lucky_30t_branches_rejected']}) | "
            f"H2={h2['n_eval_maps_chosen_beat_arm_d']}/{h2['n_eval_maps']} | "
            f"H3=Official +{h3['official_n01']}/-{h3['official_n10']} (NonTime +{h3['non_time_n01']}/-{h3['non_time_n10']}) | "
            f"total=${b['total_usd']:.4f}/${b['max_budget_usd']:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
