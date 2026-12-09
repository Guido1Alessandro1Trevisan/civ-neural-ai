#!/usr/bin/env python3
"""Budget-Matched 2x2 Architecture Factorial Runner (`L=64 vs VarLen 64..192` x `BPTT=1 vs BPTT=k`).

Runs a strictly controlled 2x2 factorial experiment from a **single frozen starting checkpoint**
(default `s22_pi0001.cvfc` `DEV_ANCHOR`, SHA-256 verified) across 4 arms:
  - **Arm A (Control):**     `L=64` (`v25_3`) + `BPTT=1`
  - **Arm B (Obs Isolated):** `VarLen 64..192` (`v26_varlen`) + `BPTT=1`
  - **Arm C (Mem Isolated):** `L=64` (`v25_3`) + `BPTT=8` (configurable `8 / 16 / 32`)
  - **Arm D (Interaction):**  `VarLen 64..192` (`v26_varlen`) + `BPTT=8` (configurable `8 / 16 / 32`)

Core scientific invariants enforced in code (`assert_arm_config_parity`):
  1. Single frozen starting checkpoint + identical SHA-256 across all 4 arms.
  2. Equal sample budget (`sample_budget_decisions`, `sample_budget_episodes`, `n_rl_iters`)
     AND identical PPO/KL/reward hyperparameters across all 4 arms.
  3. Untouched virgin evaluation seed panel strictly disjoint from training seeds AND
     from the sealed `900001..900036` benchmark panel.
  4. Equal-dollar efficiency logging: exact wall time, CPU+GPU Spot USD, T0-to-victory
     win rate by `difficulty x map`, capital survival, X-ray NC/Edu/K/D milestones,
     held-out `val_EV` & `val_cf_pairwise_acc`, and **win lift per 100k samples & per dollar**.
  5. Safe-by-default execution: `--dry-run` runs locally with zero VMs; live execution
     requires explicit `--execute --confirm-live-spend`.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

try:
    from fc_online_rl import DEFAULT_CPU_FLEET as _ONLINE_RL_CPU_FLEET

    DEFAULT_ALL_CPU_VMS: Tuple[str, ...] = tuple(vm.name for vm in _ONLINE_RL_CPU_FLEET)
except Exception:
    DEFAULT_ALL_CPU_VMS = (
        "civ5-rl-exp4",
        "civ5-rl-big-w4",
        "civ5-rl-big-w2",
        "civ5-rl-big-s1",
        "civ5-rl-big-e5",
        "civ5-rl-big-c1",
        "civ5-rl-big-e1",
        "civ5-rl-big-e4",
        "civ5-rl-big-e5n",
        "civ5-rl-big-s1n",
        "civ5-rl-big-w4n",
        "civ5-rl-exp2",
        "civ5-rl-exp3",
        "civ5-rl-train-1",
        "civ5-rl-big-c3",
        "civ5-rl-big-e2",
        "civ5-rl-big-e4c",
        "civ5-rl-big-w4c",
        "civ5-rl-n2-c1a",
        "civ5-rl-n2-e1d",
        "civ5-rl-n2-e4a",
        "civ5-rl-n2-w1b",
        "civ5-rl-n2-w2b",
        "civ5-rl-n2-w3a",
    )

DEFAULT_DEV_ANCHOR_CVFC = (
    "/home/guido/civ/runs/online_rl/s22_v25_2_fixed_ppo_clean/checkpoints/pi_0001.cvfc"
)
DEFAULT_BINARY_V25_3 = "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v25_3-avx2"
DEFAULT_BINARY_V26_VARLEN = "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v26_varlen-avx2"
DEFAULT_GPU_VM = "civ5-rl-learner"
DEFAULT_GAMES_PER_VM = 48
DEFAULT_N_RL_ITERS = 6
DEFAULT_SAMPLE_BUDGET_DECISIONS = 1_080_000
DEFAULT_SAMPLE_BUDGET_EPISODES = 864
DEFAULT_LR = 1e-5
DEFAULT_ANCHOR_MODE = "dual_anchor"
DEFAULT_CURRICULUM_STAGE = "all4_balanced"
DEFAULT_MIN_T100_CITIES = 3.0
DEFAULT_SHARED_GPU_QUEUE = True
DEFAULT_ACTOR_MODE = "stream"
VALID_ACTOR_MODES: Tuple[str, ...] = ("stream", "batch")
DEFAULT_BPTT_BURN_IN = 4
SEALED_EVAL_SEED_MIN = 900001
SEALED_EVAL_SEED_MAX = 900036

VALID_BPTT_TREATMENTS: Tuple[int, ...] = (8, 16, 32)
DEFAULT_DIFFICULTIES: Tuple[str, ...] = ("prince", "king", "emperor", "deity")
DEFAULT_MAPS: Tuple[str, ...] = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")

# Verified GCP Spot hourly cost defaults (matching civ5-controller fleet ledger)
DEFAULT_CPU_VM_SPOT_USD_PER_HR = 0.58  # e.g., n2d-highcpu-128 Spot
DEFAULT_CPU_VM_COUNT = len(DEFAULT_ALL_CPU_VMS)
DEFAULT_CPU_VMS_CSV = ",".join(DEFAULT_ALL_CPU_VMS)
DEFAULT_PARALLEL_ARMS = True
DEFAULT_GPU_SPOT_USD_PER_HR = 1.45  # e.g., A100-40GB / L4 burst weighted Spot


class FactorialParityError(ValueError):
    """Raised loudly if the 2x2 arms violate single-anchor, equal-sample, or seed-isolation parity."""


@dataclasses.dataclass(frozen=True)
class EvalCellMetrics:
    """Turn-0-to-victory unseen-map metrics for one `(difficulty, map_name)` cell."""

    difficulty: str
    map_name: str
    n_games: int
    official_wins: int
    non_time_wins: int
    time_wins: int
    cap_survived: int
    mean_t200_sci: float
    mean_bankrupt_turns: float
    mean_nc_turn: Optional[float] = None
    mean_edu_turn: Optional[float] = None
    mean_combat_kd_ratio: Optional[float] = None
    cp_leak: int = 0

    @property
    def official_win_rate(self) -> float:
        return (self.official_wins / self.n_games) if self.n_games > 0 else 0.0

    @property
    def non_time_win_rate(self) -> float:
        return (self.non_time_wins / self.n_games) if self.n_games > 0 else 0.0

    @property
    def cap_survival_rate(self) -> float:
        return (self.cap_survived / self.n_games) if self.n_games > 0 else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "difficulty": self.difficulty,
            "map_name": self.map_name,
            "n_games": int(self.n_games),
            "official_wins": int(self.official_wins),
            "non_time_wins": int(self.non_time_wins),
            "time_wins": int(self.time_wins),
            "official_win_rate": round(self.official_win_rate, 4),
            "non_time_win_rate": round(self.non_time_win_rate, 4),
            "cap_survived": int(self.cap_survived),
            "cap_survival_rate": round(self.cap_survival_rate, 4),
            "mean_t200_sci": round(float(self.mean_t200_sci), 2),
            "mean_bankrupt_turns": round(float(self.mean_bankrupt_turns), 2),
            "mean_nc_turn": round(float(self.mean_nc_turn), 1) if self.mean_nc_turn is not None else None,
            "mean_edu_turn": round(float(self.mean_edu_turn), 1) if self.mean_edu_turn is not None else None,
            "mean_combat_kd_ratio": (
                round(float(self.mean_combat_kd_ratio), 3)
                if self.mean_combat_kd_ratio is not None
                else None
            ),
            "cp_leak": int(self.cp_leak),
        }


@dataclasses.dataclass(frozen=True)
class SharedFactorialConfig:
    """Frozen experimental invariants shared verbatim across all 4 factorial arms."""

    experiment_id: str = "arch_factorial_2x2_v1"
    frozen_anchor_cvfc: str = DEFAULT_DEV_ANCHOR_CVFC
    frozen_anchor_sha256: str = ""
    anchor_mode: str = DEFAULT_ANCHOR_MODE
    frozen_ref_cvfc: str = ""  # defaults to frozen_anchor_cvfc when empty
    curriculum_stage: str = DEFAULT_CURRICULUM_STAGE
    min_t100_cities: float = DEFAULT_MIN_T100_CITIES
    bptt_treatment_steps: int = 8
    sample_budget_decisions: int = DEFAULT_SAMPLE_BUDGET_DECISIONS
    sample_budget_episodes: int = DEFAULT_SAMPLE_BUDGET_EPISODES
    n_rl_iters: int = DEFAULT_N_RL_ITERS
    train_seed_base: int = 1_850_001
    eval_seed_base: int = 940_001
    eval_seeds_per_cell: int = 3  # 4 diffs x 3 maps x 3 = 36 virgin T0 games
    difficulties: Tuple[str, ...] = DEFAULT_DIFFICULTIES
    maps: Tuple[str, ...] = DEFAULT_MAPS
    reward_mode: str = "deity_v4_monotone"
    gamma_turn: float = 0.9985
    gae_lambda: float = 0.95
    lr: float = DEFAULT_LR
    kl_beta: float = 0.18
    epochs_per_iter: int = 3
    minibatch_size: int = 1024
    budget_cap_usd: float = 180.0
    cpu_vm_count: int = DEFAULT_CPU_VM_COUNT
    cpu_vms: str = DEFAULT_CPU_VMS_CSV
    gpu_vm: str = DEFAULT_GPU_VM
    shared_gpu_queue: bool = DEFAULT_SHARED_GPU_QUEUE
    actor_mode: str = DEFAULT_ACTOR_MODE
    games_per_vm: int = DEFAULT_GAMES_PER_VM
    bptt_burn_in: int = DEFAULT_BPTT_BURN_IN
    cpu_vm_spot_usd_per_hr: float = DEFAULT_CPU_VM_SPOT_USD_PER_HR
    gpu_spot_usd_per_hr: float = DEFAULT_GPU_SPOT_USD_PER_HR
    binary_v25_3: str = DEFAULT_BINARY_V25_3
    binary_v26_varlen: str = DEFAULT_BINARY_V26_VARLEN


def resolve_cpu_vms_spec(cpu_vms: str, cpu_vm_count: int) -> Tuple[str, int]:
    """Normalize `--cpu-vms` (count or comma-separated VM names) into `(cli_arg, count)`."""
    raw = str(cpu_vms or "").strip()
    if not raw:
        cnt = max(1, int(cpu_vm_count))
        return str(cnt), cnt
    if raw.isdigit():
        cnt = max(1, int(raw))
        return str(cnt), cnt
    names = [x.strip() for x in raw.split(",") if x.strip()]
    if not names:
        cnt = max(1, int(cpu_vm_count))
        return str(cnt), cnt
    return ",".join(names), len(names)


@dataclasses.dataclass(frozen=True)
class FactorialArmSpec:
    """Full specification for one arm in the 2x2 architecture factorial."""

    arm_id: str  # "A" | "B" | "C" | "D"
    arm_name: str
    factor_obs: str  # "L64" | "VarLen_64_192"
    factor_bptt: int  # 1 | 8 | 16 | 32
    engine_profile: str  # "v25_3" | "v26_varlen"
    binary_path: str
    world_min_tokens: int
    world_max_tokens: int
    varlen_tokens: bool
    bptt_steps: int
    frozen_anchor_cvfc: str
    frozen_anchor_sha256: str
    sample_budget_decisions: int
    sample_budget_episodes: int
    n_rl_iters: int
    train_seed_base: int
    eval_seed_base: int
    eval_seeds_per_cell: int
    difficulties: Tuple[str, ...]
    maps: Tuple[str, ...]
    reward_mode: str
    gamma_turn: float
    gae_lambda: float
    lr: float
    kl_beta: float
    epochs_per_iter: int
    minibatch_size: int
    bptt_burn_in: int = 0
    anchor_mode: str = DEFAULT_ANCHOR_MODE
    frozen_ref_cvfc: str = ""
    curriculum_stage: str = DEFAULT_CURRICULUM_STAGE
    min_t100_cities: float = DEFAULT_MIN_T100_CITIES
    cpu_vms: str = str(DEFAULT_CPU_VM_COUNT)
    cpu_vm_count: int = DEFAULT_CPU_VM_COUNT
    gpu_vm: str = DEFAULT_GPU_VM
    shared_gpu_queue: bool = DEFAULT_SHARED_GPU_QUEUE
    actor_mode: str = DEFAULT_ACTOR_MODE
    games_per_vm: int = DEFAULT_GAMES_PER_VM
    budget_cap_usd: float = 180.0

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class FactorialArmOutcome:
    """Measured compute, training, and virgin T0-to-victory eval outcomes for one arm."""

    arm_id: str
    arm_name: str
    factor_obs: str
    factor_bptt: int
    samples_trained: int
    episodes_trained: int
    wall_s: float
    cpu_wall_s: float
    gpu_wall_s: float
    cpu_usd: float
    gpu_usd: float
    total_usd: float
    val_explained_variance: float
    val_cap_risk_auroc: float
    val_win_brier: float
    val_cf_pairwise_acc: Optional[float]
    final_checkpoint: str
    eval_cells: Tuple[EvalCellMetrics, ...]
    cp_leak: int = 0
    dry_run: bool = False
    attempted_updates: int = 0
    accepted_updates: int = 0
    rollbacks: int = 0
    decisions_per_turn: Optional[float] = None
    halted: bool = False
    halt_reason: str = ""

    def aggregate_eval(self) -> Dict[str, Any]:
        tot_g = sum(c.n_games for c in self.eval_cells)
        tot_w = sum(c.official_wins for c in self.eval_cells)
        tot_nt = sum(c.non_time_wins for c in self.eval_cells)
        tot_t = sum(c.time_wins for c in self.eval_cells)
        tot_cap = sum(c.cap_survived for c in self.eval_cells)
        tot_cp_leak = int(self.cp_leak) + sum(c.cp_leak for c in self.eval_cells)

        def _weighted_mean(attr: str) -> Optional[float]:
            num = 0.0
            den = 0
            for c in self.eval_cells:
                val = getattr(c, attr)
                if val is not None and c.n_games > 0:
                    num += float(val) * c.n_games
                    den += c.n_games
            return (num / den) if den > 0 else None

        by_diff: Dict[str, Dict[str, Any]] = {}
        for diff in sorted({c.difficulty for c in self.eval_cells}):
            dc = [c for c in self.eval_cells if c.difficulty == diff]
            dg = sum(c.n_games for c in dc)
            dw = sum(c.official_wins for c in dc)
            dnt = sum(c.non_time_wins for c in dc)
            dcap = sum(c.cap_survived for c in dc)
            by_diff[diff] = {
                "n_games": dg,
                "official_win_rate": round(dw / dg, 4) if dg else 0.0,
                "non_time_win_rate": round(dnt / dg, 4) if dg else 0.0,
                "cap_survival_rate": round(dcap / dg, 4) if dg else 0.0,
            }

        by_map: Dict[str, Dict[str, Any]] = {}
        for m in sorted({c.map_name for c in self.eval_cells}):
            mc = [c for c in self.eval_cells if c.map_name == m]
            mg = sum(c.n_games for c in mc)
            mw = sum(c.official_wins for c in mc)
            mnt = sum(c.non_time_wins for c in mc)
            mcap = sum(c.cap_survived for c in mc)
            by_map[m] = {
                "n_games": mg,
                "official_win_rate": round(mw / mg, 4) if mg else 0.0,
                "non_time_win_rate": round(mnt / mg, 4) if mg else 0.0,
                "cap_survival_rate": round(mcap / mg, 4) if mg else 0.0,
            }

        mean_nc = _weighted_mean("mean_nc_turn")
        mean_edu = _weighted_mean("mean_edu_turn")
        mean_kd = _weighted_mean("mean_combat_kd_ratio")
        mean_sci = _weighted_mean("mean_t200_sci") or 0.0
        mean_bkr = _weighted_mean("mean_bankrupt_turns") or 0.0

        return {
            "n_games": tot_g,
            "official_wins": tot_w,
            "non_time_wins": tot_nt,
            "time_wins": tot_t,
            "official_win_rate": round(tot_w / tot_g, 4) if tot_g else 0.0,
            "non_time_win_rate": round(tot_nt / tot_g, 4) if tot_g else 0.0,
            "cap_survival_rate": round(tot_cap / tot_g, 4) if tot_g else 0.0,
            "mean_t200_sci": round(mean_sci, 2),
            "mean_bankrupt_turns": round(mean_bkr, 2),
            "xray_mean_nc_turn": round(mean_nc, 1) if mean_nc is not None else None,
            "xray_mean_edu_turn": round(mean_edu, 1) if mean_edu is not None else None,
            "xray_mean_combat_kd_ratio": round(mean_kd, 3) if mean_kd is not None else None,
            "cp_leak": tot_cp_leak,
            "by_difficulty": by_diff,
            "by_map": by_map,
            "cells": [c.to_dict() for c in self.eval_cells],
        }


# ============================================================================
# 1. Frozen Anchor Verification & 4-Arm Construction + Parity Enforcement
# ============================================================================

def compute_file_sha256(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_anchor(
    anchor_path: Union[str, Path],
    *,
    expected_sha256: str = "",
    allow_synthetic_in_dry_run: bool = False,
) -> Dict[str, Any]:
    """Verify the single frozen starting checkpoint exists and matches its SHA-256 digest."""
    p = Path(anchor_path)
    if p.is_file():
        actual_sha = compute_file_sha256(p)
        if expected_sha256 and actual_sha.lower() != expected_sha256.strip().lower():
            raise FactorialParityError(
                f"Frozen anchor SHA-256 mismatch for {p}: actual={actual_sha}, expected={expected_sha256}"
            )
        return {
            "path": str(p),
            "exists": True,
            "sha256": actual_sha,
            "synthetic_dry_run": False,
        }

    if allow_synthetic_in_dry_run:
        synth = expected_sha256.strip().lower() or hashlib.sha256(str(p).encode("utf-8")).hexdigest()
        return {
            "path": str(p),
            "exists": False,
            "sha256": synth,
            "synthetic_dry_run": True,
        }

    raise FactorialParityError(
        f"Frozen starting anchor checkpoint not found: {p} "
        "(live execution requires a verified frozen .cvfc file on disk)."
    )


def build_factorial_2x2_arms(cfg: SharedFactorialConfig) -> List[FactorialArmSpec]:
    """Construct the exact 4 controlled arms (A/B/C/D) from one SharedFactorialConfig."""
    bptt_k = int(cfg.bptt_treatment_steps)
    if bptt_k not in VALID_BPTT_TREATMENTS:
        raise FactorialParityError(
            f"bptt_treatment_steps must be one of {VALID_BPTT_TREATMENTS}, got {bptt_k}"
        )
    if not cfg.frozen_anchor_sha256:
        raise FactorialParityError("SharedFactorialConfig.frozen_anchor_sha256 must be populated before arm build")
    eff_actor_mode = str(cfg.actor_mode or DEFAULT_ACTOR_MODE).strip().lower()
    if eff_actor_mode not in VALID_ACTOR_MODES:
        raise FactorialParityError(
            f"actor_mode must be one of {VALID_ACTOR_MODES}, got {cfg.actor_mode!r}"
        )

    cpu_vms_arg, eff_cpu_cnt = resolve_cpu_vms_spec(cfg.cpu_vms, cfg.cpu_vm_count)
    bptt_bi = max(0, int(cfg.bptt_burn_in))
    resolved_frozen_ref = str(cfg.frozen_ref_cvfc or cfg.frozen_anchor_cvfc)
    common = dict(
        frozen_anchor_cvfc=cfg.frozen_anchor_cvfc,
        frozen_anchor_sha256=cfg.frozen_anchor_sha256,
        anchor_mode=str(cfg.anchor_mode),
        frozen_ref_cvfc=resolved_frozen_ref,
        curriculum_stage=str(cfg.curriculum_stage),
        min_t100_cities=float(cfg.min_t100_cities),
        sample_budget_decisions=int(cfg.sample_budget_decisions),
        sample_budget_episodes=int(cfg.sample_budget_episodes),
        n_rl_iters=int(cfg.n_rl_iters),
        train_seed_base=int(cfg.train_seed_base),
        eval_seed_base=int(cfg.eval_seed_base),
        eval_seeds_per_cell=int(cfg.eval_seeds_per_cell),
        difficulties=tuple(cfg.difficulties),
        maps=tuple(cfg.maps),
        reward_mode=str(cfg.reward_mode),
        gamma_turn=float(cfg.gamma_turn),
        gae_lambda=float(cfg.gae_lambda),
        lr=float(cfg.lr),
        kl_beta=float(cfg.kl_beta),
        epochs_per_iter=int(cfg.epochs_per_iter),
        minibatch_size=int(cfg.minibatch_size),
        cpu_vms=cpu_vms_arg,
        cpu_vm_count=eff_cpu_cnt,
        gpu_vm=str(cfg.gpu_vm or DEFAULT_GPU_VM),
        shared_gpu_queue=bool(cfg.shared_gpu_queue),
        actor_mode=eff_actor_mode,
        games_per_vm=max(1, int(cfg.games_per_vm)),
        budget_cap_usd=float(cfg.budget_cap_usd),
    )

    arms = [
        FactorialArmSpec(
            arm_id="A",
            arm_name="armA_L64_bptt1",
            factor_obs="L64",
            factor_bptt=1,
            engine_profile="v25_3",
            binary_path=cfg.binary_v25_3,
            world_min_tokens=64,
            world_max_tokens=64,
            varlen_tokens=False,
            bptt_steps=1,
            bptt_burn_in=0,
            **common,
        ),
        FactorialArmSpec(
            arm_id="B",
            arm_name="armB_varlen_bptt1",
            factor_obs="VarLen_64_192",
            factor_bptt=1,
            engine_profile="v26_varlen",
            binary_path=cfg.binary_v26_varlen,
            world_min_tokens=64,
            world_max_tokens=192,
            varlen_tokens=True,
            bptt_steps=1,
            bptt_burn_in=0,
            **common,
        ),
        FactorialArmSpec(
            arm_id="C",
            arm_name=f"armC_L64_bptt{bptt_k}",
            factor_obs="L64",
            factor_bptt=bptt_k,
            engine_profile="v25_3",
            binary_path=cfg.binary_v25_3,
            world_min_tokens=64,
            world_max_tokens=64,
            varlen_tokens=False,
            bptt_steps=bptt_k,
            bptt_burn_in=bptt_bi,
            **common,
        ),
        FactorialArmSpec(
            arm_id="D",
            arm_name=f"armD_varlen_bptt{bptt_k}",
            factor_obs="VarLen_64_192",
            factor_bptt=bptt_k,
            engine_profile="v26_varlen",
            binary_path=cfg.binary_v26_varlen,
            world_min_tokens=64,
            world_max_tokens=192,
            varlen_tokens=True,
            bptt_steps=bptt_k,
            bptt_burn_in=bptt_bi,
            **common,
        ),
    ]
    assert_arm_config_parity(arms)
    return arms


def assert_arm_config_parity(arms: Sequence[FactorialArmSpec]) -> Dict[str, Any]:
    """Fail loudly if ANY non-factorial hyperparameter, anchor, sample budget, or seed diverges."""
    if len(arms) != 4:
        raise FactorialParityError(f"Expected exactly 4 arms (A, B, C, D), got {len(arms)}")

    by_id = {a.arm_id: a for a in arms}
    if set(by_id.keys()) != {"A", "B", "C", "D"}:
        raise FactorialParityError(f"Arms must have IDs {{A, B, C, D}}, got {sorted(by_id.keys())}")

    ref = by_id["A"]
    shared_fields = (
        "frozen_anchor_cvfc",
        "frozen_anchor_sha256",
        "anchor_mode",
        "frozen_ref_cvfc",
        "curriculum_stage",
        "min_t100_cities",
        "sample_budget_decisions",
        "sample_budget_episodes",
        "n_rl_iters",
        "train_seed_base",
        "eval_seed_base",
        "eval_seeds_per_cell",
        "difficulties",
        "maps",
        "reward_mode",
        "gamma_turn",
        "gae_lambda",
        "lr",
        "kl_beta",
        "epochs_per_iter",
        "minibatch_size",
        "cpu_vms",
        "gpu_vm",
        "shared_gpu_queue",
        "actor_mode",
        "games_per_vm",
    )
    for arm in arms:
        for fld in shared_fields:
            if getattr(arm, fld) != getattr(ref, fld):
                raise FactorialParityError(
                    f"Parity violation on field '{fld}': Arm {arm.arm_id} has "
                    f"{getattr(arm, fld)!r} != Arm A {getattr(ref, fld)!r}"
                )

    if ref.sample_budget_decisions <= 0 or ref.sample_budget_episodes <= 0:
        raise FactorialParityError("Sample budgets must be strictly positive")

    # Verify exact 2x2 factorial assignment
    if not (by_id["A"].varlen_tokens is False and by_id["A"].bptt_steps == 1 and by_id["A"].bptt_burn_in == 0):
        raise FactorialParityError("Arm A must be control (L=64, BPTT=1, burn_in=0)")
    if not (by_id["B"].varlen_tokens is True and by_id["B"].bptt_steps == 1 and by_id["B"].bptt_burn_in == 0):
        raise FactorialParityError("Arm B must isolate VarLen (VarLen 64..192, BPTT=1, burn_in=0)")
    if not (by_id["C"].varlen_tokens is False and by_id["C"].bptt_steps in VALID_BPTT_TREATMENTS):
        raise FactorialParityError("Arm C must isolate BPTT (L=64, BPTT in {8, 16, 32})")
    if not (
        by_id["D"].varlen_tokens is True
        and by_id["D"].bptt_steps == by_id["C"].bptt_steps
        and by_id["D"].bptt_burn_in == by_id["C"].bptt_burn_in
    ):
        raise FactorialParityError("Arm D must combine VarLen 64..192 with Arm C's exact BPTT steps & burn-in")

    # Verify disjointness of train seeds, eval seeds, and sealed 900001..900036
    n_eval_games = len(ref.difficulties) * len(ref.maps) * ref.eval_seeds_per_cell
    eval_lo, eval_hi = ref.eval_seed_base, ref.eval_seed_base + max(0, n_eval_games - 1)
    train_lo, train_hi = ref.train_seed_base, ref.train_seed_base + max(0, ref.sample_budget_episodes - 1)

    if not (eval_hi < SEALED_EVAL_SEED_MIN or eval_lo > SEALED_EVAL_SEED_MAX):
        raise FactorialParityError(
            f"Eval seed range [{eval_lo}, {eval_hi}] overlaps sealed panel "
            f"[{SEALED_EVAL_SEED_MIN}, {SEALED_EVAL_SEED_MAX}]!"
        )
    if not (train_hi < SEALED_EVAL_SEED_MIN or train_lo > SEALED_EVAL_SEED_MAX):
        raise FactorialParityError(
            f"Train seed range [{train_lo}, {train_hi}] overlaps sealed panel "
            f"[{SEALED_EVAL_SEED_MIN}, {SEALED_EVAL_SEED_MAX}]!"
        )
    if not (train_hi < eval_lo or train_lo > eval_hi):
        raise FactorialParityError(
            f"Train seed range [{train_lo}, {train_hi}] overlaps virgin eval range [{eval_lo}, {eval_hi}]!"
        )

    return {
        "status": "PASS",
        "frozen_anchor_cvfc": ref.frozen_anchor_cvfc,
        "frozen_anchor_sha256": ref.frozen_anchor_sha256,
        "anchor_mode": ref.anchor_mode,
        "frozen_ref_cvfc": ref.frozen_ref_cvfc,
        "curriculum_stage": ref.curriculum_stage,
        "min_t100_cities": ref.min_t100_cities,
        "lr": ref.lr,
        "shared_gpu_queue": ref.shared_gpu_queue,
        "actor_mode": ref.actor_mode,
        "sample_budget_decisions": ref.sample_budget_decisions,
        "sample_budget_episodes": ref.sample_budget_episodes,
        "bptt_treatment_steps": by_id["C"].bptt_steps,
        "train_seed_range": [train_lo, train_hi],
        "eval_seed_range": [eval_lo, eval_hi],
        "sealed_seed_overlap": False,
        "train_eval_seed_overlap": False,
    }


# ============================================================================
# 2. Live Command Builders & Deterministic Dry-Run Simulator
# ============================================================================

def build_arm_train_command(
    arm: FactorialArmSpec,
    *,
    run_dir: Path,
) -> List[str]:
    """Construct canonical `scripts/fc_online_rl.py run` training CLI command using verified s22e parity flags."""
    per_iter_decisions = max(1, int(arm.sample_budget_decisions) // max(1, int(arm.n_rl_iters)))
    frozen_ref = str(arm.frozen_ref_cvfc or arm.frozen_anchor_cvfc)
    cmd: List[str] = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "fc_online_rl.py"),
        "run",
        "--lineage-id",
        arm.arm_name,
        "--mode",
        "curriculum_ladder",
        "--engine-profile",
        arm.engine_profile,
        "--binary",
        arm.binary_path,
        "--cpu-vms",
        arm.cpu_vms,
        "--gpu-vm",
        arm.gpu_vm,
        "--init-cvfc",
        arm.frozen_anchor_cvfc,
        "--anchor-mode",
        str(arm.anchor_mode),
    ]
    if str(arm.anchor_mode) == "dual_anchor":
        cmd.extend(["--frozen-ref-cvfc", frozen_ref])
    cmd.extend(
        [
            "--curriculum-stage",
            str(arm.curriculum_stage),
            "--min-t100-cities",
            f"{float(arm.min_t100_cities):.1f}",
            "--bptt-len",
            str(arm.bptt_steps),
            "--bptt-burn-in",
            str(arm.bptt_burn_in),
            "--max-iterations",
            str(arm.n_rl_iters),
            "--min-decisions-per-update",
            str(per_iter_decisions),
            "--max-decisions-per-update",
            str(per_iter_decisions),
            "--games-per-vm",
            str(arm.games_per_vm),
            "--actor-mode",
            str(arm.actor_mode or DEFAULT_ACTOR_MODE),
            "--gamma",
            f"{arm.gamma_turn:g}",
            "--lr",
            f"{arm.lr:g}",
            "--epochs",
            str(arm.epochs_per_iter),
            "--total-budget-usd",
            f"{arm.budget_cap_usd:g}",
            "--work-dir",
            str(run_dir / arm.arm_name),
            "--seed-base",
            str(arm.train_seed_base),
            "--resume",
        ]
    )
    if bool(arm.shared_gpu_queue):
        cmd.append("--shared-gpu-queue")
    return cmd


def build_arm_eval_env(arm: FactorialArmSpec) -> Dict[str, str]:
    """Return canonical C++ engine env vars for evaluating an arm (`CIV5_FC_VARLEN_WORLD=1` for VarLen)."""
    env: Dict[str, str] = {
        "CIV5_FC_V23_INTERFACE": "1",
        "CIV5_FC_V24_PLAN_PERSIST": "1",
        "CIV5_FC_V24_PLAN_EMA": "0.15",
        "CIV5_FC_V24_RIVAL_OBS": "1",
        "CIV5_FC_V25_NAVAL_ECON": "1",
        "CIV5_FC_V25_SAFE_EMERG_SS": "0",
    }
    if arm.varlen_tokens or arm.engine_profile == "v26_varlen":
        env["CIV5_FC_VARLEN_WORLD"] = "1"
    return env


def build_arm_eval_command(
    arm: FactorialArmSpec,
    *,
    checkpoint_path: str,
    eval_out_dir: Path,
    tag: Optional[str] = None,
    out_subdir: Optional[str] = None,
) -> List[str]:
    """Construct canonical untouched-seed `scripts/fc_eval_fleet.py` T0-to-victory eval command."""
    n_seeds = max(1, len(arm.maps) * int(arm.eval_seeds_per_cell))
    eval_tag = str(tag or arm.arm_name)
    target_dir = eval_out_dir / (out_subdir or arm.arm_name)
    cmd: List[str] = []
    if arm.varlen_tokens or arm.engine_profile == "v26_varlen":
        cmd.extend(["env", "CIV5_FC_VARLEN_WORLD=1"])
    cmd.extend(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "fc_eval_fleet.py"),
            "--mode",
            "sealed",
            "--checkpoint",
            str(checkpoint_path),
            "--tag",
            eval_tag,
            "--binary",
            arm.binary_path,
            "--difficulties",
            ",".join(arm.difficulties),
            "--maps",
            ",".join(arm.maps),
            "--seed-start",
            str(arm.eval_seed_base),
            "--n-seeds",
            str(n_seeds),
            "--vms",
            str(arm.cpu_vms).strip() if str(arm.cpu_vms or "").strip() else str(max(1, int(arm.cpu_vm_count))),
            "--physical-cores",
            "--strict-zero-leak",
            "--out-dir",
            str(target_dir),
        ]
    )
    return cmd


def compute_spot_cost_usd(
    *,
    cpu_wall_s: float,
    gpu_wall_s: float,
    cpu_vm_count: int = DEFAULT_CPU_VM_COUNT,
    cpu_vm_spot_usd_per_hr: float = DEFAULT_CPU_VM_SPOT_USD_PER_HR,
    gpu_spot_usd_per_hr: float = DEFAULT_GPU_SPOT_USD_PER_HR,
) -> Tuple[float, float, float]:
    """Compute exact `(cpu_usd, gpu_usd, total_usd)` from wall times and GCP Spot rates."""
    cpu_usd = (max(0.0, float(cpu_wall_s)) / 3600.0) * max(0, int(cpu_vm_count)) * float(cpu_vm_spot_usd_per_hr)
    gpu_usd = (max(0.0, float(gpu_wall_s)) / 3600.0) * float(gpu_spot_usd_per_hr)
    return round(cpu_usd, 4), round(gpu_usd, 4), round(cpu_usd + gpu_usd, 4)


def simulate_dry_run_anchor_and_arms(
    cfg: SharedFactorialConfig,
    arms: Sequence[FactorialArmSpec],
    *,
    out_dir: Path,
) -> Tuple[FactorialArmOutcome, List[FactorialArmOutcome]]:
    """Deterministic zero-VM dry-run executor validating the full 2x2 reporting & cost pipeline."""
    # Realistic baseline anchor performance (s22_pi0001 DEV_ANCHOR profile:
    # strong Prince/Archipelago, struggling King/Emperor Pangaea, 0% Deity)
    base_win_prob: Dict[Tuple[str, str], float] = {
        ("prince", "Pangaea.lua"): 0.55,
        ("prince", "Continents.lua"): 0.60,
        ("prince", "Archipelago.lua"): 0.72,
        ("king", "Pangaea.lua"): 0.12,
        ("king", "Continents.lua"): 0.20,
        ("king", "Archipelago.lua"): 0.35,
        ("emperor", "Pangaea.lua"): 0.04,
        ("emperor", "Continents.lua"): 0.08,
        ("emperor", "Archipelago.lua"): 0.15,
        ("deity", "Pangaea.lua"): 0.00,
        ("deity", "Continents.lua"): 0.00,
        ("deity", "Archipelago.lua"): 0.02,
    }
    base_cap_prob: Dict[str, float] = {
        "prince": 0.92,
        "king": 0.62,
        "emperor": 0.45,
        "deity": 0.25,
    }

    def _make_eval_cells(
        *,
        win_boost: float,
        nt_share_boost: float,
        cap_boost: float,
        sci_boost: float,
        nc_delta: float,
        edu_delta: float,
        kd_delta: float,
        rng_seed: int,
    ) -> Tuple[EvalCellMetrics, ...]:
        rng = np.random.default_rng(rng_seed)
        cells: List[EvalCellMetrics] = []
        n_g = int(cfg.eval_seeds_per_cell)
        for diff in cfg.difficulties:
            for mp in cfg.maps:
                p_w = min(0.98, max(0.0, base_win_prob.get((diff, mp), 0.10) + win_boost))
                wins = int(round(p_w * n_g))
                wins = max(0, min(n_g, wins))
                nt_ratio = min(0.85, max(0.0, 0.25 + nt_share_boost))
                nt_wins = int(round(wins * nt_ratio))
                nt_wins = max(0, min(wins, nt_wins))
                t_wins = wins - nt_wins
                p_cap = min(0.99, max(0.0, base_cap_prob.get(diff, 0.5) + cap_boost))
                cap_s = max(wins, min(n_g, int(round(p_cap * n_g))))
                jitter = float(rng.normal(0.0, 1.5))
                cells.append(
                    EvalCellMetrics(
                        difficulty=diff,
                        map_name=mp,
                        n_games=n_g,
                        official_wins=wins,
                        non_time_wins=nt_wins,
                        time_wins=t_wins,
                        cap_survived=cap_s,
                        mean_t200_sci=max(10.0, 115.0 + sci_boost + jitter),
                        mean_bankrupt_turns=max(0.0, 30.0 - 0.3 * sci_boost),
                        mean_nc_turn=max(55.0, 108.0 + nc_delta),
                        mean_edu_turn=max(85.0, 146.0 + edu_delta),
                        mean_combat_kd_ratio=max(0.3, 1.05 + kd_delta),
                        cp_leak=0,
                    )
                )
        return tuple(cells)

    anchor_eval = FactorialArmOutcome(
        arm_id="ANCHOR",
        arm_name="frozen_dev_anchor",
        factor_obs="L64",
        factor_bptt=1,
        samples_trained=0,
        episodes_trained=0,
        wall_s=0.0,
        cpu_wall_s=0.0,
        gpu_wall_s=0.0,
        cpu_usd=0.0,
        gpu_usd=0.0,
        total_usd=0.0,
        val_explained_variance=0.476,
        val_cap_risk_auroc=0.931,
        val_win_brier=0.133,
        val_cf_pairwise_acc=0.500,
        final_checkpoint=cfg.frozen_anchor_cvfc,
        eval_cells=_make_eval_cells(
            win_boost=0.0,
            nt_share_boost=0.0,
            cap_boost=0.0,
            sci_boost=0.0,
            nc_delta=0.0,
            edu_delta=0.0,
            kd_delta=0.0,
            rng_seed=1000,
        ),
        cp_leak=0,
        dry_run=True,
    )

    # Synthetic dry-run compute/effect profiles reflecting realistic GPU cost overhead of VarLen & BPTT
    arm_profiles = {
        "A": dict(
            cpu_s=2400.0, gpu_s=600.0, win_b=0.03, nt_b=0.02, cap_b=0.02, sci_b=6.0,
            nc_d=-2.0, edu_d=-3.0, kd_d=0.04, ev=0.50, auroc=0.935, brier=0.128, cf_pw=0.54,
        ),
        "B": dict(
            cpu_s=2550.0, gpu_s=840.0, win_b=0.11, nt_b=0.08, cap_b=0.09, sci_b=18.0,
            nc_d=-6.0, edu_d=-8.0, kd_d=0.14, ev=0.56, auroc=0.944, brier=0.118, cf_pw=0.61,
        ),
        "C": dict(
            cpu_s=2450.0, gpu_s=1020.0, win_b=0.09, nt_b=0.07, cap_b=0.07, sci_b=14.0,
            nc_d=-5.0, edu_d=-7.0, kd_d=0.11, ev=0.58, auroc=0.946, brier=0.115, cf_pw=0.63,
        ),
        "D": dict(
            cpu_s=2650.0, gpu_s=1380.0, win_b=0.20, nt_b=0.16, cap_b=0.16, sci_b=31.0,
            nc_d=-10.0, edu_d=-13.0, kd_d=0.23, ev=0.65, auroc=0.955, brier=0.102, cf_pw=0.68,
        ),
    }

    outcomes: List[FactorialArmOutcome] = []
    for idx, arm in enumerate(arms):
        prof = arm_profiles[arm.arm_id]
        cpu_usd, gpu_usd, tot_usd = compute_spot_cost_usd(
            cpu_wall_s=prof["cpu_s"],
            gpu_wall_s=prof["gpu_s"],
            cpu_vm_count=cfg.cpu_vm_count,
            cpu_vm_spot_usd_per_hr=cfg.cpu_vm_spot_usd_per_hr,
            gpu_spot_usd_per_hr=cfg.gpu_spot_usd_per_hr,
        )
        outcomes.append(
            FactorialArmOutcome(
                arm_id=arm.arm_id,
                arm_name=arm.arm_name,
                factor_obs=arm.factor_obs,
                factor_bptt=arm.factor_bptt,
                samples_trained=arm.sample_budget_decisions,
                episodes_trained=arm.sample_budget_episodes,
                wall_s=round(prof["cpu_s"] + prof["gpu_s"], 2),
                cpu_wall_s=prof["cpu_s"],
                gpu_wall_s=prof["gpu_s"],
                cpu_usd=cpu_usd,
                gpu_usd=gpu_usd,
                total_usd=tot_usd,
                val_explained_variance=prof["ev"],
                val_cap_risk_auroc=prof["auroc"],
                val_win_brier=prof["brier"],
                val_cf_pairwise_acc=prof["cf_pw"],
                final_checkpoint=str(out_dir / arm.arm_name / "checkpoints" / "final.cvfc"),
                eval_cells=_make_eval_cells(
                    win_boost=prof["win_b"],
                    nt_share_boost=prof["nt_b"],
                    cap_boost=prof["cap_b"],
                    sci_boost=prof["sci_b"],
                    nc_delta=prof["nc_d"],
                    edu_delta=prof["edu_d"],
                    kd_delta=prof["kd_d"],
                    rng_seed=2000 + idx * 17,
                ),
                cp_leak=0,
                dry_run=True,
                attempted_updates=int(arm.n_rl_iters),
                accepted_updates=int(arm.n_rl_iters),
                rollbacks=0,
                decisions_per_turn=None,
            )
        )

    return anchor_eval, outcomes


# ============================================================================
# 3. 2x2 Factorial Effect Decomposition & Equal-Dollar Comparison Report
# ============================================================================

def compute_factorial_2x2_report(
    cfg: SharedFactorialConfig,
    arms: Sequence[FactorialArmSpec],
    anchor_outcome: FactorialArmOutcome,
    arm_outcomes: Sequence[FactorialArmOutcome],
    *,
    anchor_verification: Mapping[str, Any],
    parity_audit: Mapping[str, Any],
) -> Dict[str, Any]:
    """Compute equal-sample & equal-dollar efficiency report + exact 2x2 main/interaction effects."""
    anchor_agg = anchor_outcome.aggregate_eval()
    anchor_wr = float(anchor_agg["official_win_rate"])
    anchor_nt_wr = float(anchor_agg["non_time_win_rate"])
    anchor_cap = float(anchor_agg["cap_survival_rate"])

    # Enforce equal sample budget parity in dry-run; in live runs NEVER mask 0-sample or 0-accepted arms.
    trained_samples = {o.arm_id: int(o.samples_trained) for o in arm_outcomes}
    if all(o.dry_run for o in arm_outcomes):
        if len(set(trained_samples.values())) != 1:
            raise FactorialParityError(
                f"Completed arms violated equal sample budget parity: {trained_samples}"
            )

    by_arm_report: Dict[str, Dict[str, Any]] = {}
    zero_accepted_arms: List[str] = []
    zero_sample_arms: List[str] = []
    halted_arms: List[str] = []
    for o in arm_outcomes:
        agg = o.aggregate_eval()
        is_halted = bool(o.halted)
        eval_skipped = bool(is_halted and len(o.eval_cells) == 0)
        wr = float(agg["official_win_rate"])
        nt_wr = float(agg["non_time_win_rate"])
        cap = float(agg["cap_survival_rate"])
        win_delta_pp = 0.0 if eval_skipped else 100.0 * (wr - anchor_wr)
        nt_win_delta_pp = 0.0 if eval_skipped else 100.0 * (nt_wr - anchor_nt_wr)
        cap_delta_pp = 0.0 if eval_skipped else 100.0 * (cap - anchor_cap)
        actual_samples = int(o.samples_trained)
        win_lift_per_100k = (
            round(win_delta_pp / (actual_samples / 100_000.0), 3) if (actual_samples > 0 and not eval_skipped) else 0.0
        )
        tot_usd_val = float(o.total_usd)
        win_lift_per_usd = round(win_delta_pp / tot_usd_val, 3) if (tot_usd_val > 0.0 and not eval_skipped) else 0.0
        nt_win_lift_per_usd = round(nt_win_delta_pp / tot_usd_val, 3) if (tot_usd_val > 0.0 and not eval_skipped) else 0.0

        arm_warnings: List[str] = []
        if is_halted:
            halted_arms.append(o.arm_id)
            arm_warnings.append(
                f"HALTED ({o.halt_reason or 'halted'}) — eval skipped on untrained/halted checkpoint"
            )
        zero_accepted = int(o.accepted_updates) == 0
        if zero_accepted:
            zero_accepted_arms.append(o.arm_id)
            arm_warnings.append("WARN: 0 accepted updates — identical to anchor!")
        if actual_samples <= 0:
            zero_sample_arms.append(o.arm_id)
            arm_warnings.append("WARN: actual_samples_trained=0 (no planned-budget fallback applied)")

        by_arm_report[o.arm_id] = {
            "arm_id": o.arm_id,
            "arm_name": o.arm_name,
            "status": "halted" if is_halted else "completed",
            "halted": is_halted,
            "halt_reason": str(o.halt_reason or ""),
            "eval_skipped": eval_skipped,
            "factor_obs": o.factor_obs,
            "factor_bptt": int(o.factor_bptt),
            "samples_trained": actual_samples,
            "actual_samples_trained": actual_samples,
            "episodes_trained": int(o.episodes_trained),
            "attempted_updates": int(o.attempted_updates),
            "accepted_updates": int(o.accepted_updates),
            "rollbacks": int(o.rollbacks),
            "decisions_per_turn": (
                round(float(o.decisions_per_turn), 3) if o.decisions_per_turn is not None else None
            ),
            "zero_accepted_updates": zero_accepted,
            "warnings": arm_warnings,
            "wall_s": round(float(o.wall_s), 2),
            "cpu_wall_s": round(float(o.cpu_wall_s), 2),
            "gpu_wall_s": round(float(o.gpu_wall_s), 2),
            "cpu_usd": round(float(o.cpu_usd), 4),
            "gpu_usd": round(float(o.gpu_usd), 4),
            "total_usd": round(tot_usd_val, 4),
            "final_checkpoint": o.final_checkpoint,
            "val_explained_variance": round(float(o.val_explained_variance), 4),
            "val_cap_risk_auroc": round(float(o.val_cap_risk_auroc), 4),
            "val_win_brier": round(float(o.val_win_brier), 4),
            "val_cf_pairwise_acc": (
                round(float(o.val_cf_pairwise_acc), 4) if o.val_cf_pairwise_acc is not None else None
            ),
            "eval": agg,
            "efficiency": {
                "win_delta_vs_anchor_pp": round(win_delta_pp, 2),
                "non_time_win_delta_vs_anchor_pp": round(nt_win_delta_pp, 2),
                "cap_survival_delta_vs_anchor_pp": round(cap_delta_pp, 2),
                "win_lift_pp_per_100k_samples": win_lift_per_100k,
                "win_lift_pp_per_usd": win_lift_per_usd,
                "non_time_win_lift_pp_per_usd": nt_win_lift_per_usd,
            },
            "cp_leak": int(agg["cp_leak"]),
            "dry_run": bool(o.dry_run),
        }

    # Exact 2x2 factorial contrasts:
    #   Obs main effect  = 0.5 * ((B - A) + (D - C))
    #   BPTT main effect = 0.5 * ((C - A) + (D - B))
    #   Interaction      = (D - C) - (B - A)
    def _contrasts(getter: Callable[[Dict[str, Any]], float]) -> Dict[str, float]:
        va = getter(by_arm_report["A"])
        vb = getter(by_arm_report["B"])
        vc = getter(by_arm_report["C"])
        vd = getter(by_arm_report["D"])
        obs_main = 0.5 * ((vb - va) + (vd - vc))
        bptt_main = 0.5 * ((vc - va) + (vd - vb))
        inter = (vd - vc) - (vb - va)
        return {
            "A": round(va, 4),
            "B": round(vb, 4),
            "C": round(vc, 4),
            "D": round(vd, 4),
            "obs_main_effect": round(obs_main, 4),
            "bptt_main_effect": round(bptt_main, 4),
            "interaction_effect": round(inter, 4),
        }

    factorial_effects = {
        "official_win_rate_pp": _contrasts(lambda r: 100.0 * r["eval"]["official_win_rate"]),
        "non_time_win_rate_pp": _contrasts(lambda r: 100.0 * r["eval"]["non_time_win_rate"]),
        "cap_survival_rate_pp": _contrasts(lambda r: 100.0 * r["eval"]["cap_survival_rate"]),
        "val_explained_variance": _contrasts(lambda r: float(r["val_explained_variance"])),
        "win_lift_pp_per_usd": _contrasts(lambda r: float(r["efficiency"]["win_lift_pp_per_usd"])),
    }

    total_experiment_usd = round(sum(r["total_usd"] for r in by_arm_report.values()), 4)
    eligible = [
        r
        for r in by_arm_report.values()
        if int(r["cp_leak"]) == 0 and not bool(r.get("halted", False))
    ]
    winner_by_dollar = (
        max(
            eligible,
            key=lambda r: (
                r["efficiency"]["win_lift_pp_per_usd"],
                r["efficiency"]["non_time_win_lift_pp_per_usd"],
                r["eval"]["official_win_rate"],
            ),
        )
        if eligible
        else None
    )
    winner_by_sample = (
        max(
            eligible,
            key=lambda r: (
                r["efficiency"]["win_lift_pp_per_100k_samples"],
                r["eval"]["non_time_win_rate"],
            ),
        )
        if eligible
        else None
    )

    return {
        "experiment_id": cfg.experiment_id,
        "dry_run": all(o.dry_run for o in arm_outcomes),
        "anchor_verification": dict(anchor_verification),
        "parity_audit": dict(parity_audit),
        "budget": {
            "total_usd": total_experiment_usd,
            "budget_cap_usd": float(cfg.budget_cap_usd),
            "under_budget": total_experiment_usd <= float(cfg.budget_cap_usd),
        },
        "anchor_baseline": {
            "checkpoint": cfg.frozen_anchor_cvfc,
            "val_explained_variance": anchor_outcome.val_explained_variance,
            "val_cap_risk_auroc": anchor_outcome.val_cap_risk_auroc,
            "eval": anchor_agg,
        },
        "arm_specs": [a.to_dict() for a in arms],
        "arms": by_arm_report,
        "factorial_effects": factorial_effects,
        "selection": {
            "winner_by_dollar_efficiency": winner_by_dollar["arm_id"] if winner_by_dollar else None,
            "winner_by_sample_efficiency": winner_by_sample["arm_id"] if winner_by_sample else None,
            "winner_by_dollar_win_lift_pp_per_usd": (
                winner_by_dollar["efficiency"]["win_lift_pp_per_usd"] if winner_by_dollar else None
            ),
            "all_arms_zero_cp_leak": all(int(r["cp_leak"]) == 0 for r in by_arm_report.values()),
            "zero_accepted_update_arms": zero_accepted_arms,
            "zero_sample_arms": zero_sample_arms,
            "halted_arms": halted_arms,
        },
    }


def render_factorial_markdown(report: Mapping[str, Any]) -> str:
    """Render concise Markdown summary of the 2x2 factorial results."""
    lines = [
        f"# 2×2 Architecture Factorial Report (`{report['experiment_id']}`)",
        "",
        f"- **Mode:** `{'DRY-RUN (zero VM)' if report['dry_run'] else 'LIVE'}`",
        f"- **Frozen Anchor:** `{report['anchor_verification']['path']}` (`sha256={report['anchor_verification']['sha256'][:16]}...`)",
        f"- **Equal Sample Budget:** `{report['parity_audit']['sample_budget_decisions']:,}` decisions / `{report['parity_audit']['sample_budget_episodes']}` episodes per arm",
        f"- **Total Spend:** `${report['budget']['total_usd']:.2f}` / `${report['budget']['budget_cap_usd']:.2f}` cap (`under_budget={report['budget']['under_budget']}`)",
        f"- **Winner (Equal-Dollar Efficiency):** Arm **`{report['selection']['winner_by_dollar_efficiency']}`** "
        f"(`{report['selection']['winner_by_dollar_win_lift_pp_per_usd']}` pp/$) | "
        f"**Winner (Equal-Sample):** Arm **`{report['selection']['winner_by_sample_efficiency']}`**",
    ]

    # Surface zero-accepted-update (100% rollback) and zero-sample arms prominently so they never masquerade as trained
    warn_lines: List[str] = []
    for arm_id in ("A", "B", "C", "D"):
        r = report["arms"][arm_id]
        acc = int(r.get("accepted_updates", 0) or 0)
        att = int(r.get("attempted_updates", 0) or 0)
        rb = int(r.get("rollbacks", 0) or 0)
        samp = int(r.get("actual_samples_trained", r.get("samples_trained", 0)) or 0)
        if r.get("halted"):
            warn_lines.append(
                f"> **HALTED ({r.get('halt_reason') or 'halted'}):** "
                f"Arm **{arm_id}** (`{r['arm_name']}`): accepted `{acc}/{att}` updates "
                f"(rollbacks=`{rb}`, actual_samples_trained=`{samp:,}`); eval skipped."
            )
        if acc == 0:
            warn_lines.append(
                f"> **WARN: 0 accepted updates — identical to anchor!** "
                f"Arm **{arm_id}** (`{r['arm_name']}`): accepted `{acc}/{att}` updates "
                f"(rollbacks=`{rb}`, actual_samples_trained=`{samp:,}`)."
            )
        elif samp <= 0:
            warn_lines.append(
                f"> **WARN: actual_samples_trained=0** on Arm **{arm_id}** (`{r['arm_name']}`): "
                "zero decisions recorded (planned sample budget was NOT substituted)."
            )
    if warn_lines:
        lines.append("")
        lines.extend(warn_lines)

    lines.extend(
        [
            "",
            "## Per-Arm Performance, X-Ray Milestones & Equal-Dollar Efficiency",
            "",
            "| Arm | Obs | BPTT | Updates (Acc/Att, RB) | Samples | Total $ (CPU/GPU) | OffWin% | NonTime% | CapSurv% | ΔWin (pp) | pp/100k | **pp/$** | NC T | Edu T | K/D | val_EV | CF PW% | cp_leak |",
            "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    dpt_values: List[float] = []
    for arm_id in ("A", "B", "C", "D"):
        r = report["arms"][arm_id]
        ev = r["eval"]
        ef = r["efficiency"]
        acc = int(r.get("accepted_updates", 0) or 0)
        att = int(r.get("attempted_updates", 0) or 0)
        rb = int(r.get("rollbacks", 0) or 0)
        upd_str = f"{acc}/{att} ({rb})" + (
            " HALTED" if r.get("halted") else (" WARN" if acc == 0 else "")
        )
        if r.get("decisions_per_turn") is not None:
            try:
                dpt_val = float(r["decisions_per_turn"])
                if math.isfinite(dpt_val) and dpt_val > 0.0:
                    dpt_values.append(dpt_val)
            except (TypeError, ValueError):
                pass
        lines.append(
            f"| **{arm_id}** | {r['factor_obs']} | {r['factor_bptt']} | {upd_str} | {r['samples_trained']:,} | "
            f"${r['total_usd']:.2f} (${r['cpu_usd']:.2f}/${r['gpu_usd']:.2f}) | "
            f"{100*ev['official_win_rate']:.1f}% | {100*ev['non_time_win_rate']:.1f}% | "
            f"{100*ev['cap_survival_rate']:.1f}% | {ef['win_delta_vs_anchor_pp']:+.1f} | "
            f"{ef['win_lift_pp_per_100k_samples']:+.2f} | **{ef['win_lift_pp_per_usd']:+.2f}** | "
            f"{ev['xray_mean_nc_turn']} | {ev['xray_mean_edu_turn']} | {ev['xray_mean_combat_kd_ratio']} | "
            f"{r['val_explained_variance']:.3f} | {r['val_cf_pairwise_acc']} | {r['cp_leak']} |"
        )

    lines.extend(["", "## 2×2 Main Effects & Interaction Decomposition", ""])
    lines.append("| Metric | Arm A | Arm B | Arm C | Arm D | Obs Main (VarLen) | BPTT Main | Interaction |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for metric_name, vals in report["factorial_effects"].items():
        lines.append(
            f"| `{metric_name}` | {vals['A']:.3f} | {vals['B']:.3f} | {vals['C']:.3f} | {vals['D']:.3f} | "
            f"{vals['obs_main_effect']:+.3f} | {vals['bptt_main_effect']:+.3f} | {vals['interaction_effect']:+.3f} |"
        )

    bptt_k = int(report.get("parity_audit", {}).get("bptt_treatment_steps", 8) or 8)
    if dpt_values:
        mean_dpt = sum(dpt_values) / len(dpt_values)
        est_turns = bptt_k / mean_dpt
        bptt_turn_note = (
            f"`BPTT={bptt_k} decisions` spans approximately **`{est_turns:.2f}` Civ V turns** "
            f"at empirical `{mean_dpt:.2f}` decisions/turn (measured in policy decisions, not whole turns)."
        )
    else:
        bptt_turn_note = (
            f"`BPTT={bptt_k} decisions` is measured in policy decisions rather than whole Civ V turns "
            f"(empirical `decisions/turn` not present in telemetry; at typical ~10–25 decisions/turn in BNW, "
            f"`BPTT={bptt_k} decisions` spans ~`{bptt_k / 25.0:.2f}–{bptt_k / 10.0:.2f}` game turns)."
        )
    lines.extend(
        [
            "",
            "## Methodology Notes (BPTT Turn Span & 2nd-Panel Confirmation)",
            "",
            f"- **BPTT Horizon in Civ V Turns:** {bptt_turn_note}",
            "- **Shortlist & 2nd-Panel Confirmation Gate:** This 2×2 factorial shortlists a winning candidate only. "
            "Before promotion, confirm the shortlisted candidate on an independent **2nd-panel matched evaluation** "
            "against **both** the frozen parent anchor and the current champion (`Arm D`).",
            "",
        ]
    )
    return "\n".join(lines)


# ============================================================================
# 4. Live Artifact Parsers (`fc_online_rl.py` manifest + `fc_eval_fleet.py` / `fc_eval.py`)
# ============================================================================

def resolve_live_final_checkpoint(train_arm_dir: Path, fallback_cvfc: str) -> str:
    """Locate the final produced `.cvfc` from a live `fc_online_rl.py` work directory."""
    manifest_p = train_arm_dir / "manifest.json"
    if manifest_p.is_file():
        try:
            mf = json.loads(manifest_p.read_text(encoding="utf-8"))
            cur = str(mf.get("current_cvfc", "") or "").strip()
            if cur:
                return cur
        except Exception:
            pass
    ckpt_dir = train_arm_dir / "checkpoints"
    final_p = ckpt_dir / "final.cvfc"
    if final_p.is_file():
        return str(final_p)
    if ckpt_dir.is_dir():
        cands = sorted(ckpt_dir.glob("pi_*.cvfc"))
        if cands:
            return str(cands[-1])
    return str(fallback_cvfc)


def _mean_opt_float(vals: Sequence[Any]) -> Optional[float]:
    nums: List[float] = []
    for v in vals:
        if v is None or v == "":
            continue
        try:
            f = float(v)
            if math.isfinite(f):
                nums.append(f)
        except (TypeError, ValueError):
            continue
    return (sum(nums) / len(nums)) if nums else None


def parse_eval_dir_to_cells(
    eval_dir: Path,
    *,
    difficulties: Sequence[str],
    maps: Sequence[str],
) -> Tuple[Tuple[EvalCellMetrics, ...], float]:
    """Parse `fc_eval_fleet.py` / `fc_eval.py` output (`eval_games.jsonl`, `eval_summary.json`, or CSV)."""
    summary_p = eval_dir / "eval_summary.json"
    summary_data: Dict[str, Any] = {}
    eval_wall_s = 0.0
    if summary_p.is_file():
        summary_data = json.loads(summary_p.read_text(encoding="utf-8"))
        eval_wall_s = float(summary_data.get("wall_s", 0.0) or 0.0)

    # 1. Highest-fidelity source: per-game eval_games.jsonl (exact difficulty x map cells + X-ray metrics)
    jsonl_candidates: List[Path] = [eval_dir / "eval_games.jsonl"]
    if summary_data.get("games_jsonl"):
        jsonl_candidates.append(Path(str(summary_data["games_jsonl"])))
    rows: List[Dict[str, Any]] = []
    for jp in jsonl_candidates:
        if jp.is_file():
            for line in jp.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                arm_lbl = str(rec.get("arm", "challenger") or "challenger").lower()
                if arm_lbl not in ("challenger", ""):
                    continue
                if int(rec.get("rc", 0) or 0) == 0:
                    rows.append(rec)
            if rows:
                break

    # Optional CSV fallback if a custom evaluator wrote eval_games.csv
    if not rows:
        csv_p = eval_dir / "eval_games.csv"
        if csv_p.is_file():
            with csv_p.open("r", encoding="utf-8", errors="replace") as fp:
                for rec in csv.DictReader(fp):
                    if int(float(rec.get("rc", 0) or 0)) == 0:
                        rows.append(rec)

    if rows:
        def _as_bool(val: Any) -> bool:
            if isinstance(val, bool):
                return val
            if isinstance(val, (int, float)):
                return val != 0
            return str(val or "").strip().lower() in ("1", "true", "yes")

        grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for r in rows:
            diff_k = str(r.get("difficulty", "unknown") or "unknown").strip().lower()
            map_k = str(r.get("map", r.get("map_name", "ALL")) or "ALL").strip()
            grouped.setdefault((diff_k, map_k), []).append(r)

        cells: List[EvalCellMetrics] = []
        ordered_keys: List[Tuple[str, str]] = []
        for d in difficulties:
            for m in maps:
                if (d.lower(), m) in grouped:
                    ordered_keys.append((d.lower(), m))
        for k in sorted(grouped.keys()):
            if k not in ordered_keys:
                ordered_keys.append(k)

        for diff_k, map_k in ordered_keys:
            grp = grouped[(diff_k, map_k)]
            n_g = len(grp)
            off_w = sum(1 for r in grp if _as_bool(r.get("official_win", False)))
            nt_w = sum(1 for r in grp if _as_bool(r.get("non_time_win", False)))
            t_w = sum(
                1
                for r in grp
                if _as_bool(r.get("time_win", False))
                or (_as_bool(r.get("official_win", False)) and not _as_bool(r.get("non_time_win", False)))
            )
            cap_s = sum(1 for r in grp if not _as_bool(r.get("cap_lost", False)))
            mean_sci = _mean_opt_float([r.get("t200_sci", 0.0) for r in grp]) or 0.0
            mean_bkr = _mean_opt_float([r.get("bankrupt_turns", 0.0) for r in grp]) or 0.0
            mean_nc = _mean_opt_float([r.get("nc_turn") for r in grp])
            mean_edu = _mean_opt_float([r.get("edu_turn") for r in grp])
            mean_kd = _mean_opt_float([r.get("combat_kd_ratio") for r in grp])
            cp_l = sum(max(0, int(float(r.get("cp_leak", 0) or 0))) for r in grp)
            cells.append(
                EvalCellMetrics(
                    difficulty=diff_k,
                    map_name=map_k,
                    n_games=n_g,
                    official_wins=off_w,
                    non_time_wins=nt_w,
                    time_wins=t_w,
                    cap_survived=cap_s,
                    mean_t200_sci=mean_sci,
                    mean_bankrupt_turns=mean_bkr,
                    mean_nc_turn=mean_nc,
                    mean_edu_turn=mean_edu,
                    mean_combat_kd_ratio=mean_kd,
                    cp_leak=cp_l,
                )
            )
        return tuple(cells), eval_wall_s

    # 2. Fallback: aggregate challenger_summary inside eval_summary.json
    cand_summ = summary_data.get("challenger_summary") or summary_data.get("summary") or {}
    if isinstance(cand_summ, Mapping) and cand_summ:
        cells = []
        for diff_k, d in cand_summ.items():
            if not isinstance(d, Mapping):
                continue
            n_g = int(d.get("n", 0) or 0)
            if n_g <= 0:
                continue
            off_w = int(d.get("official_wins", round(n_g * float(d.get("official_win_pct", 0.0) or 0.0) / 100.0)))
            nt_w = int(d.get("non_time_wins", round(n_g * float(d.get("non_time_win_pct", 0.0) or 0.0) / 100.0)))
            t_w = int(d.get("time_wins", max(0, off_w - nt_w)))
            cap_pct = float(d.get("cap_survival_pct", 0.0) or 0.0)
            cap_s = int(round(n_g * cap_pct / 100.0))
            cells.append(
                EvalCellMetrics(
                    difficulty=str(diff_k).lower(),
                    map_name="ALL",
                    n_games=n_g,
                    official_wins=off_w,
                    non_time_wins=nt_w,
                    time_wins=t_w,
                    cap_survived=cap_s,
                    mean_t200_sci=float(d.get("mean_t200_sci", 0.0) or 0.0),
                    mean_bankrupt_turns=float(d.get("mean_bankrupt_turns", 0.0) or 0.0),
                    mean_nc_turn=(float(d["mean_nc_turn"]) if d.get("mean_nc_turn") is not None else None),
                    mean_edu_turn=(float(d["mean_edu_turn"]) if d.get("mean_edu_turn") is not None else None),
                    mean_combat_kd_ratio=(
                        float(d["mean_combat_kd_ratio"]) if d.get("mean_combat_kd_ratio") is not None else None
                    ),
                    cp_leak=int(d.get("total_cp_leak", 0) or 0),
                )
            )
        if cells:
            return tuple(cells), eval_wall_s

    raise FileNotFoundError(
        f"No parseable eval_games.jsonl, eval_games.csv, or eval_summary.json found in {eval_dir}"
    )


def parse_live_arm_outcome(
    cfg: SharedFactorialConfig,
    arm: FactorialArmSpec,
    *,
    train_arm_dir: Path,
    eval_arm_dir: Path,
    final_checkpoint: str,
    measured_train_wall_s: float = 0.0,
    measured_eval_wall_s: float = 0.0,
    skip_eval: bool = False,
    halted: bool = False,
    halt_reason: str = "",
) -> FactorialArmOutcome:
    """Parse live `fc_online_rl.py` manifest/metrics + `fc_eval_fleet.py` eval summaries into a FactorialArmOutcome."""
    manifest: Dict[str, Any] = {}
    manifest_p = train_arm_dir / "manifest.json"
    if manifest_p.is_file():
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

    history: List[Dict[str, Any]] = []
    iter_jsonl = train_arm_dir / "iterations.jsonl"
    if iter_jsonl.is_file():
        for line in iter_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    history.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    if not history and isinstance(manifest.get("history"), list):
        history = [h for h in manifest["history"] if isinstance(h, dict)]

    samples_trained = 0
    episodes_trained = 0
    cpu_wall_s = 0.0
    gpu_wall_s = 0.0
    train_cp_leak = 0
    val_ev: Optional[float] = None
    val_auroc: Optional[float] = None
    val_brier: Optional[float] = None
    val_cf_pw: Optional[float] = None
    dpt_samples: List[float] = []
    hist_rollbacks = 0

    for rec in history:
        if bool(rec.get("rolled_back", False)) or str(rec.get("decision", "")).lower() == "rollback":
            hist_rollbacks += 1
        tel = rec.get("telemetry") if isinstance(rec.get("telemetry"), Mapping) else rec
        if not isinstance(tel, Mapping):
            continue
        rec_dec = int(tel.get("decisions", tel.get("samples", 0)) or 0)
        samples_trained += rec_dec
        episodes_trained += int(tel.get("games_completed", tel.get("episodes", 0)) or 0)
        cpu_wall_s += float(tel.get("actor_wall_s", tel.get("collect_wall_s", 0.0)) or 0.0)
        gpu_wall_s += float(tel.get("train_wall_s", tel.get("gpu_wall_s", 0.0)) or 0.0)
        train_cp_leak += max(0, int(tel.get("cp_leak", 0) or 0))
        dpt_raw = tel.get("decisions_per_turn", rec.get("decisions_per_turn"))
        if dpt_raw is not None:
            try:
                dpt_f = float(dpt_raw)
                if math.isfinite(dpt_f) and dpt_f > 0.0:
                    dpt_samples.append(dpt_f)
            except (TypeError, ValueError):
                pass
        else:
            turns_raw = tel.get("total_turns", tel.get("turns"))
            if turns_raw is not None and rec_dec > 0:
                try:
                    turns_f = float(turns_raw)
                    if math.isfinite(turns_f) and turns_f > 0.0:
                        dpt_samples.append(float(rec_dec) / turns_f)
                except (TypeError, ValueError):
                    pass
        if tel.get("val_explained_variance") is not None:
            val_ev = float(tel["val_explained_variance"])
        if tel.get("val_cap_risk_auroc") is not None:
            val_auroc = float(tel["val_cap_risk_auroc"])
        if tel.get("val_win_brier") is not None:
            val_brier = float(tel["val_win_brier"])
        if tel.get("val_cf_pairwise_acc") is not None:
            val_cf_pw = float(tel["val_cf_pairwise_acc"])

    if not dpt_samples and manifest.get("decisions_per_turn") is not None:
        try:
            mf_dpt = float(manifest["decisions_per_turn"])
            if math.isfinite(mf_dpt) and mf_dpt > 0.0:
                dpt_samples.append(mf_dpt)
        except (TypeError, ValueError):
            pass

    hist_attempted = len(history)
    hist_accepted = max(0, hist_attempted - hist_rollbacks)
    if "accepted_updates" in manifest or "accepted_steps" in manifest:
        accepted_updates = int(
            manifest.get("accepted_updates", manifest.get("accepted_steps", 0)) or 0
        )
    else:
        accepted_updates = hist_accepted
    if "rollbacks" in manifest:
        rollbacks = int(manifest.get("rollbacks", 0) or 0)
    else:
        rollbacks = hist_rollbacks
    attempted_updates = max(
        int(manifest.get("iteration", 0) or 0),
        accepted_updates + rollbacks,
        hist_attempted,
    )
    decisions_per_turn = (sum(dpt_samples) / len(dpt_samples)) if dpt_samples else None

    # Also inspect latest iter_*/metrics.json (written by fc_real_bnw_rl.py) for offline_val metrics & train elapsed_s
    metrics_files = sorted(train_arm_dir.glob("iter_*/metrics.json"))
    if (train_arm_dir / "metrics.json").is_file():
        metrics_files.append(train_arm_dir / "metrics.json")
    for mp in metrics_files:
        try:
            mdata = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if gpu_wall_s <= 0.0 and mdata.get("elapsed_s") is not None:
            gpu_wall_s += float(mdata["elapsed_s"] or 0.0)
        ov = mdata.get("offline_val") if isinstance(mdata.get("offline_val"), Mapping) else mdata
        if isinstance(ov, Mapping):
            if ov.get("val_explained_variance") is not None:
                val_ev = float(ov["val_explained_variance"])
            if ov.get("val_cap_risk_auroc") is not None:
                val_auroc = float(ov["val_cap_risk_auroc"])
            if ov.get("val_win_brier") is not None:
                val_brier = float(ov["val_win_brier"])
            for cfk in ("val_cf_pairwise_acc", "val_cf_rank_acc"):
                if ov.get(cfk) is not None:
                    val_cf_pw = float(ov[cfk])
                    break

    # NEVER silently substitute planned sample/episode budgets when actual recorded counts are 0!
    samples_trained = max(0, int(samples_trained))
    episodes_trained = max(0, int(episodes_trained))

    if skip_eval:
        eval_cells: Tuple[EvalCellMetrics, ...] = ()
        parsed_eval_wall_s = 0.0
    else:
        eval_cells, parsed_eval_wall_s = parse_eval_dir_to_cells(
            eval_arm_dir,
            difficulties=arm.difficulties,
            maps=arm.maps,
        )
    eff_eval_wall_s = parsed_eval_wall_s if parsed_eval_wall_s > 0.0 else max(0.0, float(measured_eval_wall_s))
    if cpu_wall_s <= 0.0 and gpu_wall_s <= 0.0 and measured_train_wall_s > 0.0:
        cpu_wall_s = 0.70 * float(measured_train_wall_s)
        gpu_wall_s = 0.30 * float(measured_train_wall_s)
    total_cpu_wall_s = cpu_wall_s + eff_eval_wall_s
    total_wall_s = max(float(measured_train_wall_s) + eff_eval_wall_s, total_cpu_wall_s + gpu_wall_s)

    est_cpu_usd, est_gpu_usd, _ = compute_spot_cost_usd(
        cpu_wall_s=total_cpu_wall_s,
        gpu_wall_s=gpu_wall_s,
        cpu_vm_count=arm.cpu_vm_count,
        cpu_vm_spot_usd_per_hr=cfg.cpu_vm_spot_usd_per_hr,
        gpu_spot_usd_per_hr=cfg.gpu_spot_usd_per_hr,
    )
    eval_cpu_usd, _, _ = compute_spot_cost_usd(
        cpu_wall_s=eff_eval_wall_s,
        gpu_wall_s=0.0,
        cpu_vm_count=arm.cpu_vm_count,
        cpu_vm_spot_usd_per_hr=cfg.cpu_vm_spot_usd_per_hr,
        gpu_spot_usd_per_hr=0.0,
    )
    manifest_spend = float(manifest.get("session_spend_usd", 0.0) or 0.0)
    if manifest_spend > 0.0:
        tot_usd = round(manifest_spend + eval_cpu_usd, 4)
        denom = max(1e-9, est_cpu_usd + est_gpu_usd)
        cpu_usd = round(tot_usd * (est_cpu_usd / denom), 4) if denom > 1e-9 else tot_usd
        gpu_usd = round(max(0.0, tot_usd - cpu_usd), 4)
    else:
        cpu_usd = est_cpu_usd
        gpu_usd = est_gpu_usd
        tot_usd = round(cpu_usd + gpu_usd, 4)

    return FactorialArmOutcome(
        arm_id=arm.arm_id,
        arm_name=arm.arm_name,
        factor_obs=arm.factor_obs,
        factor_bptt=arm.factor_bptt,
        samples_trained=samples_trained,
        episodes_trained=episodes_trained,
        wall_s=round(total_wall_s, 2),
        cpu_wall_s=round(total_cpu_wall_s, 2),
        gpu_wall_s=round(gpu_wall_s, 2),
        cpu_usd=cpu_usd,
        gpu_usd=gpu_usd,
        total_usd=tot_usd,
        val_explained_variance=val_ev if val_ev is not None else 0.0,
        val_cap_risk_auroc=val_auroc if val_auroc is not None else 0.0,
        val_win_brier=val_brier if val_brier is not None else 0.0,
        val_cf_pairwise_acc=val_cf_pw,
        final_checkpoint=final_checkpoint,
        eval_cells=eval_cells,
        cp_leak=train_cp_leak,
        dry_run=False,
        attempted_updates=attempted_updates,
        accepted_updates=accepted_updates,
        rollbacks=rollbacks,
        decisions_per_turn=decisions_per_turn,
        halted=bool(halted),
        halt_reason=str(halt_reason or ""),
    )


def inspect_arm_training_halt(
    train_arm_dir: Path,
    *,
    expected_iters: int,
) -> Optional[str]:
    """Return a halt reason string if the arm's manifest shows a halted or incomplete zero-update run, else None."""
    manifest_p = Path(train_arm_dir) / "manifest.json"
    if not manifest_p.is_file():
        return None
    try:
        m_obj = json.loads(manifest_p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(m_obj, Mapping):
        return None

    status_raw = str(m_obj.get("status", "") or "").strip()
    status_low = status_raw.lower()
    if (
        status_low in ("budget_halted", "halted_rollback_circuit_breaker")
        or status_low.startswith("halted")
        or bool(m_obj.get("halted"))
        or bool(m_obj.get("budget_halted"))
        or bool(m_obj.get("circuit_breaker_tripped"))
    ):
        return f"status={status_raw or 'halted'}"

    history = m_obj.get("history") if isinstance(m_obj.get("history"), list) else []
    hist_items = [h for h in history if isinstance(h, Mapping)]
    hist_rollbacks = sum(
        1
        for h in hist_items
        if bool(h.get("rolled_back", False)) or str(h.get("decision", "")).lower() == "rollback"
    )
    hist_accepted = max(0, len(hist_items) - hist_rollbacks)
    if "accepted_updates" in m_obj or "accepted_steps" in m_obj:
        accepted_updates = int(m_obj.get("accepted_updates", m_obj.get("accepted_steps", 0)) or 0)
    else:
        accepted_updates = hist_accepted

    hist_max_iter = max((int(h.get("iteration", 0) or 0) for h in hist_items), default=0)
    eff_iteration = max(int(m_obj.get("iteration", 0) or 0), hist_max_iter, len(hist_items))
    if eff_iteration < int(expected_iters) and accepted_updates == 0:
        return (
            f"incomplete_zero_updates(iteration={eff_iteration}/{int(expected_iters)}, "
            f"accepted_updates=0, status={status_raw or 'unknown'})"
        )
    return None


# ============================================================================
# 5. Locking, Strict Resume, Balanced Sharding & Orchestrator Entrypoint
# ============================================================================

@contextlib.contextmanager
def arm_file_lock(out_dir: Union[str, Path], arm_id: str) -> Iterator[Path]:
    """Acquire an exclusive non-blocking POSIX flock on `out_dir/.arm_<arm_id>.lock`."""
    lock_path = Path(out_dir) / f".arm_{arm_id}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fp = open(lock_path, "a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(
                f"Arm {arm_id} is already locked by another running process ({lock_path})"
            ) from exc
        try:
            fp.seek(0)
            fp.truncate(0)
            fp.write(f"pid={os.getpid()} arm={arm_id} ts={time.time():.3f}\n")
            fp.flush()
        except OSError:
            pass
        yield lock_path
    finally:
        try:
            fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        fp.close()


def is_eval_complete(
    eval_dir: Union[str, Path],
    expected_eval_games: int,
    *,
    expected_checkpoint_sha256: str = "",
    require_receipt: bool = False,
) -> bool:
    """Strictly verify eval completion via `eval_receipt.json` (preferred) or legacy `eval_summary.json`.

    - When `eval_receipt.json` exists, requires `ok is True`, `cp_leak == 0`,
      matching `checkpoint_sha256` (if provided), and `total_games >= expected_eval_games`.
    - Otherwise (when `require_receipt=False`), accepts legacy `eval_summary.json` with
      `n_games/total_games >= expected_eval_games` and `cp_leak == 0`.
    - Never accepts bare or partial `eval_games.jsonl` without a complete summary/receipt.
    """
    ev_dir = Path(eval_dir)
    min_games = max(1, int(expected_eval_games))
    exp_sha = str(expected_checkpoint_sha256 or "").strip().lower()

    receipt_p = ev_dir / "eval_receipt.json"
    if receipt_p.is_file():
        try:
            receipt = json.loads(receipt_p.read_text(encoding="utf-8"))
        except Exception:
            return False
        if not isinstance(receipt, Mapping):
            return False
        if receipt.get("ok") is not True:
            return False
        try:
            if int(receipt.get("cp_leak", 0) or 0) != 0:
                return False
        except (TypeError, ValueError):
            return False
        if exp_sha:
            rec_sha = str(receipt.get("checkpoint_sha256", "") or "").strip().lower()
            if rec_sha != exp_sha:
                return False
        raw_n = receipt.get("total_games")
        if raw_n is None:
            raw_n = receipt.get("n_games", 0)
        try:
            n_games = int(raw_n or 0)
        except (TypeError, ValueError):
            return False
        return n_games >= min_games

    if require_receipt:
        return False

    summary_p = ev_dir / "eval_summary.json"
    if not summary_p.is_file():
        return False
    try:
        summary = json.loads(summary_p.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(summary, Mapping):
        return False
    try:
        if summary.get("cp_leak") is not None and int(summary.get("cp_leak") or 0) != 0:
            return False
    except (TypeError, ValueError):
        return False
    pg = summary.get("promotion_gate")
    if isinstance(pg, Mapping):
        checks = pg.get("checks")
        if isinstance(checks, Mapping) and checks.get("cp_leak_zero") is False:
            return False
    cs = summary.get("challenger_summary")
    if isinstance(cs, Mapping):
        for cell in cs.values():
            if isinstance(cell, Mapping):
                try:
                    if int(cell.get("total_cp_leak", 0) or 0) > 0:
                        return False
                except (TypeError, ValueError):
                    return False
    raw_n = summary.get("n_games")
    if raw_n is None:
        raw_n = summary.get("total_games", 0)
    try:
        n_games = int(raw_n or 0)
    except (TypeError, ValueError):
        return False
    return n_games >= min_games


_eval_dir_is_complete = is_eval_complete


def shard_cpu_vms_balanced(
    all_vms: Sequence[str],
    arms: Sequence[FactorialArmSpec],
) -> Tuple[Dict[str, str], List[str]]:
    """Assign exact equal-size interleaved CPU VM shards to every arm so mixed machine types (128/96/60 vCPU) balance evenly."""
    clean_vms = [v.strip() for v in all_vms if str(v).strip() and not str(v).strip().isdigit()]
    n_arms = len(arms)
    if n_arms <= 0 or not clean_vms:
        return {}, []
    if len(clean_vms) < n_arms:
        raise FactorialParityError(
            f"Cannot shard {len(clean_vms)} named CPU VMs across {n_arms} parallel arms without collision"
        )
    per_arm = len(clean_vms) // n_arms
    used_vms = clean_vms[: n_arms * per_arm]
    arm_vm_shards: Dict[str, str] = {}
    for idx, a in enumerate(arms):
        shard = used_vms[idx::n_arms]
        arm_vm_shards[a.arm_id] = ",".join(shard)
    spare_vms = list(clean_vms[n_arms * per_arm :])
    shard_counts = {
        aid: len([v for v in vms_csv.split(",") if v]) for aid, vms_csv in arm_vm_shards.items()
    }
    if len(set(shard_counts.values())) != 1 or next(iter(shard_counts.values())) != per_arm:
        raise FactorialParityError(f"Unbalanced parallel CPU VM sharding across arms: {shard_counts}")
    return arm_vm_shards, spare_vms

def run_factorial_2x2(
    cfg: SharedFactorialConfig,
    *,
    out_dir: Union[str, Path],
    dry_run: bool = True,
    confirm_live_spend: bool = False,
    expected_anchor_sha256: str = "",
    command_runner: Optional[Callable[[Sequence[str]], int]] = None,
    parallel_arms: bool = DEFAULT_PARALLEL_ARMS,
    arm_gpu_overrides: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Execute the full 2x2 architecture factorial (dry-run or explicitly authorized live run)."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    anchor_info = verify_frozen_anchor(
        cfg.frozen_anchor_cvfc,
        expected_sha256=expected_anchor_sha256 or cfg.frozen_anchor_sha256,
        allow_synthetic_in_dry_run=dry_run,
    )
    resolved_cfg = dataclasses.replace(cfg, frozen_anchor_sha256=str(anchor_info["sha256"]))
    arms = build_factorial_2x2_arms(resolved_cfg)
    parity_audit = assert_arm_config_parity(arms)

    # Pre-compute balanced parallel CPU VM sharding & matched GPU assignments when parallel_arms=True
    arm_vm_shards: Dict[str, str] = {}
    spare_cpu_vms: List[str] = []
    eff_arms_by_id: Dict[str, FactorialArmSpec] = {a.arm_id: a for a in arms}
    if parallel_arms and len(arms) > 1:
        raw_cpu_vms = str(resolved_cfg.cpu_vms or "").strip()
        if not raw_cpu_vms:
            all_vms = list(DEFAULT_ALL_CPU_VMS[: max(len(arms), int(resolved_cfg.cpu_vm_count))])
        elif raw_cpu_vms.isdigit():
            req_n = max(len(arms), min(len(DEFAULT_ALL_CPU_VMS), int(raw_cpu_vms)))
            all_vms = list(DEFAULT_ALL_CPU_VMS[:req_n])
        else:
            all_vms = [v.strip() for v in raw_cpu_vms.split(",") if v.strip()]
        arm_vm_shards, spare_cpu_vms = shard_cpu_vms_balanced(all_vms, arms)
        gpu_map = dict(arm_gpu_overrides or {})
        resolved_arm_gpus: Dict[str, str] = {}
        for idx, a in enumerate(arms):
            if gpu_map:
                resolved_arm_gpus[a.arm_id] = gpu_map.get(a.arm_id, resolved_cfg.gpu_vm)
            elif resolved_cfg.shared_gpu_queue:
                resolved_arm_gpus[a.arm_id] = resolved_cfg.gpu_vm
            else:
                resolved_arm_gpus[a.arm_id] = "burst_l4" if idx > 0 else resolved_cfg.gpu_vm
        gpu_multiplicity: Dict[str, int] = {}
        for g_name in resolved_arm_gpus.values():
            gpu_multiplicity[g_name] = gpu_multiplicity.get(g_name, 0) + 1
        for a in arms:
            eff_vms_str = arm_vm_shards.get(a.arm_id, "") or a.cpu_vms
            _, eff_cnt = resolve_cpu_vms_spec(eff_vms_str, a.cpu_vm_count)
            eff_gpu = resolved_arm_gpus[a.arm_id]
            # Only enable shared GPU queue when >=2 arms actually share the same GPU;
            # a unique/dedicated per-arm GPU MUST run with shared_gpu_queue=False so the arm shuts it down in finally:.
            eff_shared_q = bool(resolved_cfg.shared_gpu_queue) and (gpu_multiplicity.get(eff_gpu, 0) >= 2)
            eff_arms_by_id[a.arm_id] = dataclasses.replace(
                a,
                cpu_vms=eff_vms_str,
                cpu_vm_count=max(1, eff_cnt),
                gpu_vm=eff_gpu,
                shared_gpu_queue=eff_shared_q,
            )

    if dry_run:
        anchor_outcome, arm_outcomes = simulate_dry_run_anchor_and_arms(
            resolved_cfg, arms, out_dir=out_p
        )
    else:
        if not confirm_live_spend:
            raise PermissionError(
                "Live 2x2 factorial execution spins up Spot CPU + GPU VMs and incurs cloud spend. "
                "Pass --execute --confirm-live-spend explicitly after inspecting --dry-run."
            )
        # Live execution invokes fc_online_rl.py run + fc_eval_fleet.py sequentially per arm
        # (and evaluates the frozen anchor on the exact same virgin seeds), then parses all live artifacts.
        runner = command_runner
        if runner is None:
            def _default_runner(
                cmd: Sequence[str],
                extra_env: Optional[Mapping[str, str]] = None,
                log_path: Optional[Path] = None,
            ) -> int:
                env = dict(os.environ)
                if extra_env:
                    env.update(extra_env)
                if log_path is None:
                    proc = subprocess.run(list(cmd), env=env, check=False)
                    return int(proc.returncode)
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("a", encoding="utf-8") as log_fp:
                    log_fp.write(
                        f"\n=== [{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] "
                        f"CMD: {' '.join(str(c) for c in cmd)} ===\n"
                    )
                    log_fp.flush()
                    proc = subprocess.Popen(
                        list(cmd),
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                    )
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        sys.stdout.write(line)
                        sys.stdout.flush()
                        log_fp.write(line)
                        log_fp.flush()
                    rc = int(proc.wait())
                    log_fp.write(f"=== EXIT rc={rc} ===\n")
                    log_fp.flush()
                    return rc
            run_with_env: Callable[[Sequence[str], Optional[Mapping[str, str]], Optional[Path]], int] = _default_runner
        else:
            def _injected_runner(
                cmd: Sequence[str],
                extra_env: Optional[Mapping[str, str]] = None,
                log_path: Optional[Path] = None,
            ) -> int:
                del extra_env, log_path
                return int(runner(cmd))
            run_with_env = _injected_runner

        train_root = out_p / "train"
        eval_root = out_p / "eval"
        anchor_eval_dir = eval_root / "frozen_dev_anchor"
        expected_eval_games = (
            len(resolved_cfg.difficulties)
            * len(resolved_cfg.maps)
            * int(resolved_cfg.eval_seeds_per_cell)
        )
        anchor_eval_cmd = build_arm_eval_command(
            arms[0],
            checkpoint_path=resolved_cfg.frozen_anchor_cvfc,
            eval_out_dir=eval_root,
            tag="frozen_dev_anchor",
            out_subdir="frozen_dev_anchor",
        )

        train_cmds = {
            a.arm_id: build_arm_train_command(eff_arms_by_id[a.arm_id], run_dir=train_root)
            for a in arms
        }
        planned_eval_cmds = {
            a.arm_id: build_arm_eval_command(
                eff_arms_by_id[a.arm_id],
                checkpoint_path=str(train_root / a.arm_name / "checkpoints" / f"pi_{a.n_rl_iters:04d}.cvfc"),
                eval_out_dir=eval_root,
            )
            for a in arms
        }
        (out_p / "planned_commands.json").write_text(
            json.dumps(
                {
                    "anchor_eval": anchor_eval_cmd,
                    "train": train_cmds,
                    "eval": planned_eval_cmds,
                    "eval_env": {a.arm_id: build_arm_eval_env(eff_arms_by_id[a.arm_id]) for a in arms},
                    "parallel_arms": bool(parallel_arms),
                    "arm_vm_shards": arm_vm_shards,
                    "spare_cpu_vms": spare_cpu_vms,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # 1. Evaluate frozen anchor baseline unless eval_receipt.json / eval_summary.json verifies >= expected_eval_games
        if not is_eval_complete(
            anchor_eval_dir,
            expected_eval_games,
            expected_checkpoint_sha256=str(anchor_info["sha256"]),
        ):
            rc_a = run_with_env(anchor_eval_cmd, build_arm_eval_env(arms[0]), anchor_eval_dir / "runner.log")
            if rc_a != 0:
                raise RuntimeError(f"Frozen anchor evaluation failed with rc={rc_a}")
        anchor_cells, anchor_eval_wall_s = parse_eval_dir_to_cells(
            anchor_eval_dir,
            difficulties=resolved_cfg.difficulties,
            maps=resolved_cfg.maps,
        )
        anchor_outcome = FactorialArmOutcome(
            arm_id="ANCHOR",
            arm_name="frozen_dev_anchor",
            factor_obs="L64",
            factor_bptt=1,
            samples_trained=0,
            episodes_trained=0,
            wall_s=round(anchor_eval_wall_s, 2),
            cpu_wall_s=round(anchor_eval_wall_s, 2),
            gpu_wall_s=0.0,
            cpu_usd=0.0,
            gpu_usd=0.0,
            total_usd=0.0,
            val_explained_variance=0.0,
            val_cap_risk_auroc=0.0,
            val_win_brier=0.0,
            val_cf_pairwise_acc=None,
            final_checkpoint=resolved_cfg.frozen_anchor_cvfc,
            eval_cells=anchor_cells,
            cp_leak=0,
            dry_run=False,
        )

        # 2. Train & evaluate each arm (with atomic per-arm flock and post-training eval_receipt/summary verification)
        def _run_single_arm(eff_arm: FactorialArmSpec) -> FactorialArmOutcome:
            with arm_file_lock(out_p, eff_arm.arm_id):
                train_arm_dir = train_root / eff_arm.arm_name
                eval_arm_dir = eval_root / eff_arm.arm_name
                arm_expected_games = (
                    len(eff_arm.difficulties)
                    * len(eff_arm.maps)
                    * int(eff_arm.eval_seeds_per_cell)
                )
                manifest_p = train_arm_dir / "manifest.json"
                train_done = False
                if manifest_p.is_file():
                    try:
                        m_obj = json.loads(manifest_p.read_text(encoding="utf-8"))
                        train_done = (
                            str(m_obj.get("status", "")).lower() in ("completed", "done")
                            and int(m_obj.get("iteration", 0)) >= int(eff_arm.n_rl_iters)
                        )
                    except Exception:
                        train_done = False

                train_wall_s = 0.0
                if not train_done:
                    arm_train_cmd = build_arm_train_command(eff_arm, run_dir=train_root)
                    t_tr0 = time.monotonic()
                    rc_t = run_with_env(arm_train_cmd, None, train_arm_dir / "runner.log")
                    train_wall_s = time.monotonic() - t_tr0
                    if rc_t != 0:
                        raise RuntimeError(
                            f"Training failed for arm {eff_arm.arm_id} ({eff_arm.arm_name}) with rc={rc_t}"
                        )

                final_ckpt = resolve_live_final_checkpoint(
                    train_arm_dir,
                    fallback_cvfc=str(
                        train_arm_dir / "checkpoints" / f"pi_{eff_arm.n_rl_iters:04d}.cvfc"
                    ),
                )
                halt_reason = inspect_arm_training_halt(
                    train_arm_dir,
                    expected_iters=eff_arm.n_rl_iters,
                )
                if halt_reason is not None:
                    print(
                        f"[factorial] Arm {eff_arm.arm_id} ({eff_arm.arm_name}) HALTED ({halt_reason}); "
                        "skipping eval to avoid wasting Spot CPUs on untrained checkpoint.",
                        flush=True,
                    )
                    return parse_live_arm_outcome(
                        resolved_cfg,
                        eff_arm,
                        train_arm_dir=train_arm_dir,
                        eval_arm_dir=eval_arm_dir,
                        final_checkpoint=final_ckpt,
                        measured_train_wall_s=train_wall_s,
                        measured_eval_wall_s=0.0,
                        skip_eval=True,
                        halted=True,
                        halt_reason=halt_reason,
                    )

                final_ckpt_sha = compute_file_sha256(final_ckpt) if Path(final_ckpt).is_file() else ""
                eval_done = is_eval_complete(
                    eval_arm_dir,
                    arm_expected_games,
                    expected_checkpoint_sha256=final_ckpt_sha,
                    require_receipt=(not train_done),
                )
                eval_wall_s = 0.0
                if not eval_done:
                    eval_cmd = build_arm_eval_command(
                        eff_arm,
                        checkpoint_path=final_ckpt,
                        eval_out_dir=eval_root,
                    )
                    t_ev0 = time.monotonic()
                    rc_e = run_with_env(eval_cmd, build_arm_eval_env(eff_arm), eval_arm_dir / "runner.log")
                    eval_wall_s = time.monotonic() - t_ev0
                    if rc_e != 0:
                        raise RuntimeError(
                            f"Evaluation failed for arm {eff_arm.arm_id} ({eff_arm.arm_name}) with rc={rc_e}"
                        )

                return parse_live_arm_outcome(
                    resolved_cfg,
                    eff_arm,
                    train_arm_dir=train_arm_dir,
                    eval_arm_dir=eval_arm_dir,
                    final_checkpoint=final_ckpt,
                    measured_train_wall_s=train_wall_s,
                    measured_eval_wall_s=eval_wall_s,
                )

        arm_outcomes = []
        if parallel_arms and len(arms) > 1:
            from concurrent.futures import ThreadPoolExecutor, as_completed

            with ThreadPoolExecutor(max_workers=len(arms)) as pool:
                fut_to_arm = {
                    pool.submit(_run_single_arm, eff_arms_by_id[a.arm_id]): a
                    for a in arms
                }
                outcomes_by_id: Dict[str, FactorialArmOutcome] = {}
                for fut in as_completed(fut_to_arm):
                    a_spec = fut_to_arm[fut]
                    try:
                        outcomes_by_id[a_spec.arm_id] = fut.result()
                    except Exception as exc:
                        print(
                            f"[factorial] ERROR: Arm {a_spec.arm_id} ({a_spec.arm_name}) failed immediately: {exc}",
                            flush=True,
                        )
                        raise
                arm_outcomes = [outcomes_by_id[a.arm_id] for a in arms]
        else:
            for arm in arms:
                arm_outcomes.append(_run_single_arm(eff_arms_by_id[arm.arm_id]))

    report = compute_factorial_2x2_report(
        resolved_cfg,
        arms,
        anchor_outcome,
        arm_outcomes,
        anchor_verification=anchor_info,
        parity_audit=parity_audit,
    )
    report["planned_commands"] = {
        a.arm_id: {
            "train": build_arm_train_command(eff_arms_by_id[a.arm_id], run_dir=out_p / "train"),
            "eval": build_arm_eval_command(
                eff_arms_by_id[a.arm_id],
                checkpoint_path=str(out_p / "train" / a.arm_name / "checkpoints" / f"pi_{a.n_rl_iters:04d}.cvfc"),
                eval_out_dir=out_p / "eval",
            ),
            "eval_env": build_arm_eval_env(eff_arms_by_id[a.arm_id]),
        }
        for a in arms
    }
    if parallel_arms:
        report["parallel_sharding"] = {
            "arm_vm_shards": arm_vm_shards,
            "spare_cpu_vms": spare_cpu_vms,
            "arm_gpus": {a.arm_id: eff_arms_by_id[a.arm_id].gpu_vm for a in arms},
            "shared_gpu_queue": {a.arm_id: eff_arms_by_id[a.arm_id].shared_gpu_queue for a in arms},
        }

    report_json = json.dumps(report, indent=2)
    report_md = render_factorial_markdown(report)
    (out_p / "factorial_2x2_report.json").write_text(report_json, encoding="utf-8")
    (out_p / "factorial_2x2_report.md").write_text(report_md, encoding="utf-8")
    (out_p / "factorial_summary.json").write_text(report_json, encoding="utf-8")
    (out_p / "FACTORIAL_REPORT.md").write_text(report_md, encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Budget-Matched 2x2 Architecture Factorial Runner (L=64 vs VarLen 64..192 x BPTT=1 vs BPTT=k)"
    )
    ap.add_argument("--experiment-id", default="arch_factorial_2x2_v1")
    ap.add_argument("--anchor-cvfc", default=DEFAULT_DEV_ANCHOR_CVFC)
    ap.add_argument("--anchor-sha256", default="", help="Optional expected SHA-256 digest of frozen anchor")
    ap.add_argument(
        "--bptt-steps",
        "--bptt-k",
        dest="bptt_steps",
        type=int,
        choices=VALID_BPTT_TREATMENTS,
        default=8,
        help="BPTT treatment horizon for Arms C & D (8, 16, or 32; default 8)",
    )
    ap.add_argument(
        "--bptt-burn-in",
        type=int,
        default=DEFAULT_BPTT_BURN_IN,
        help="R2D2 no-grad burn-in turns for BPTT treatment Arms C & D (default 4; Arms A & B use 0)",
    )
    ap.add_argument("--sample-budget-decisions", type=int, default=DEFAULT_SAMPLE_BUDGET_DECISIONS)
    ap.add_argument("--sample-budget-episodes", type=int, default=DEFAULT_SAMPLE_BUDGET_EPISODES)
    ap.add_argument(
        "--n-rl-iters",
        "--n-iters",
        dest="n_rl_iters",
        type=int,
        default=DEFAULT_N_RL_ITERS,
        help=f"Online RL iterations per arm (default {DEFAULT_N_RL_ITERS})",
    )
    ap.add_argument("--games-per-vm", type=int, default=DEFAULT_GAMES_PER_VM)
    ap.add_argument(
        "--actor-mode",
        choices=VALID_ACTOR_MODES,
        default=DEFAULT_ACTOR_MODE,
        help=f"CPU actor mode forwarded to fc_online_rl.py run: stream (barrier-free async, default) or batch",
    )
    ap.add_argument("--lr", type=float, default=DEFAULT_LR, help=f"Learner learning rate (default {DEFAULT_LR:g})")
    ap.add_argument(
        "--anchor-mode",
        choices=("moving_prev", "dual_anchor"),
        default=DEFAULT_ANCHOR_MODE,
        help=f"Online RL KL anchor mode (default {DEFAULT_ANCHOR_MODE})",
    )
    ap.add_argument(
        "--frozen-ref-cvfc",
        default="",
        help="Optional frozen ref .cvfc for dual_anchor (defaults to --anchor-cvfc)",
    )
    ap.add_argument(
        "--curriculum-stage",
        default=DEFAULT_CURRICULUM_STAGE,
        help=f"Initial curriculum stage forwarded to fc_online_rl.py (default {DEFAULT_CURRICULUM_STAGE})",
    )
    ap.add_argument(
        "--min-t100-cities",
        type=float,
        default=DEFAULT_MIN_T100_CITIES,
        help=f"Inner kill-switch floor on T100 cities (default {DEFAULT_MIN_T100_CITIES})",
    )
    ap.add_argument("--train-seed-base", type=int, default=1_850_001)
    ap.add_argument("--eval-seed-base", type=int, default=940_001)
    ap.add_argument("--eval-seeds-per-cell", type=int, default=3)
    ap.add_argument("--budget-cap-usd", type=float, default=180.0)
    ap.add_argument(
        "--cpu-vms",
        default=DEFAULT_CPU_VMS_CSV,
        help=f"Comma-separated Spot CPU VM names or count forwarded to fc_online_rl.py run (default: all {DEFAULT_CPU_VM_COUNT} Spot VMs)",
    )
    ap.add_argument("--cpu-vm-count", type=int, default=DEFAULT_CPU_VM_COUNT)
    ap.add_argument(
        "--gpu-vm",
        default=DEFAULT_GPU_VM,
        help="GPU learner VM name forwarded to fc_online_rl.py run (e.g. civ5-rl-gpu-v2 or civ5-rl-learner)",
    )
    gpu_q = ap.add_mutually_exclusive_group()
    gpu_q.add_argument(
        "--shared-gpu-queue",
        dest="shared_gpu_queue",
        action="store_true",
        help="Serialize parallel arm GPU steps on the single matched --gpu-vm (default: enabled)",
    )
    gpu_q.add_argument(
        "--no-shared-gpu-queue",
        dest="shared_gpu_queue",
        action="store_false",
        help="Disable shared GPU queue and use per-arm GPU lanes when --parallel-arms is set",
    )
    ap.set_defaults(shared_gpu_queue=DEFAULT_SHARED_GPU_QUEUE)
    ap.add_argument("--v25-bin", default=DEFAULT_BINARY_V25_3, help="Binary path for L=64 (v25_3) Arms A & C")
    ap.add_argument(
        "--v26-bin",
        default=DEFAULT_BINARY_V26_VARLEN,
        help="Binary path for VarLen 64..192 (v26_varlen) Arms B & D",
    )
    ap.add_argument("--cpu-spot-usd-hr", type=float, default=DEFAULT_CPU_VM_SPOT_USD_PER_HR)
    ap.add_argument("--gpu-spot-usd-hr", type=float, default=DEFAULT_GPU_SPOT_USD_PER_HR)
    ap.add_argument("--out-dir", default="runs/arch_factorial_2x2_dryrun")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Run zero-VM deterministic validation (default)")
    mode.add_argument("--execute", action="store_true", help="Execute live Spot CPU+GPU 2x2 experiment")
    par_grp = ap.add_mutually_exclusive_group()
    par_grp.add_argument(
        "--parallel-arms",
        dest="parallel_arms",
        action="store_true",
        help="Run all 4 factorial arms concurrently across disjoint CPU VM shards (default: enabled)",
    )
    par_grp.add_argument(
        "--sequential-arms",
        dest="parallel_arms",
        action="store_false",
        help="Debug-only opt-out: run factorial arms sequentially",
    )
    ap.set_defaults(parallel_arms=DEFAULT_PARALLEL_ARMS)
    ap.add_argument(
        "--arm-gpus",
        default="",
        help="Optional per-arm GPU map when --parallel-arms is set, e.g. A=burst_l4,B=burst_l4,C=burst_l4,D=civ5-rl-learner",
    )
    ap.add_argument(
        "--confirm-live-spend",
        action="store_true",
        help="Required safety flag alongside --execute to authorize live cloud spend",
    )

    args = ap.parse_args(argv)
    is_dry = not bool(args.execute)
    cpu_vms_arg, eff_cpu_cnt = resolve_cpu_vms_spec(str(args.cpu_vms), int(args.cpu_vm_count))

    cfg = SharedFactorialConfig(
        experiment_id=str(args.experiment_id),
        frozen_anchor_cvfc=str(args.anchor_cvfc),
        frozen_anchor_sha256=str(args.anchor_sha256),
        anchor_mode=str(args.anchor_mode),
        frozen_ref_cvfc=str(args.frozen_ref_cvfc),
        curriculum_stage=str(args.curriculum_stage),
        min_t100_cities=float(args.min_t100_cities),
        bptt_treatment_steps=int(args.bptt_steps),
        bptt_burn_in=int(args.bptt_burn_in),
        sample_budget_decisions=int(args.sample_budget_decisions),
        sample_budget_episodes=int(args.sample_budget_episodes),
        n_rl_iters=int(args.n_rl_iters),
        games_per_vm=int(args.games_per_vm),
        lr=float(args.lr),
        train_seed_base=int(args.train_seed_base),
        eval_seed_base=int(args.eval_seed_base),
        eval_seeds_per_cell=int(args.eval_seeds_per_cell),
        budget_cap_usd=float(args.budget_cap_usd),
        cpu_vm_count=eff_cpu_cnt,
        cpu_vms=cpu_vms_arg,
        gpu_vm=str(args.gpu_vm),
        shared_gpu_queue=bool(args.shared_gpu_queue),
        actor_mode=str(args.actor_mode),
        binary_v25_3=str(args.v25_bin),
        binary_v26_varlen=str(args.v26_bin),
        cpu_vm_spot_usd_per_hr=float(args.cpu_spot_usd_hr),
        gpu_spot_usd_per_hr=float(args.gpu_spot_usd_hr),
    )

    arm_gpu_map: Dict[str, str] = {}
    for entry in str(args.arm_gpus or "").split(","):
        if "=" in entry:
            k_arm, v_gpu = entry.split("=", 1)
            if k_arm.strip() and v_gpu.strip():
                arm_gpu_map[k_arm.strip().upper()] = v_gpu.strip()

    rep = run_factorial_2x2(
        cfg,
        out_dir=Path(args.out_dir),
        dry_run=is_dry,
        confirm_live_spend=bool(args.confirm_live_spend),
        expected_anchor_sha256=str(args.anchor_sha256),
        parallel_arms=bool(args.parallel_arms),
        arm_gpu_overrides=arm_gpu_map or None,
    )
    print(render_factorial_markdown(rep), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
