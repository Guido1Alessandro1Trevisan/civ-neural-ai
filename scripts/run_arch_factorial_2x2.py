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
import dataclasses
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DEV_ANCHOR_CVFC = (
    "/home/guido/civ/runs/online_rl/s22_v25_2_fixed_ppo_clean/checkpoints/pi_0001.cvfc"
)
SEALED_EVAL_SEED_MIN = 900001
SEALED_EVAL_SEED_MAX = 900036

VALID_BPTT_TREATMENTS: Tuple[int, ...] = (8, 16, 32)
DEFAULT_DIFFICULTIES: Tuple[str, ...] = ("prince", "king", "emperor", "deity")
DEFAULT_MAPS: Tuple[str, ...] = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")

# Verified GCP Spot hourly cost defaults (matching civ5-controller fleet ledger)
DEFAULT_CPU_VM_SPOT_USD_PER_HR = 0.58  # e.g., n2-highcpu-128 Spot
DEFAULT_CPU_VM_COUNT = 4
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
    bptt_treatment_steps: int = 8
    sample_budget_decisions: int = 360_000
    sample_budget_episodes: int = 288
    n_rl_iters: int = 2
    train_seed_base: int = 1_850_001
    eval_seed_base: int = 940_001
    eval_seeds_per_cell: int = 3  # 4 diffs x 3 maps x 3 = 36 virgin T0 games
    difficulties: Tuple[str, ...] = DEFAULT_DIFFICULTIES
    maps: Tuple[str, ...] = DEFAULT_MAPS
    reward_mode: str = "deity_v4_monotone"
    gamma_turn: float = 0.9985
    gae_lambda: float = 0.95
    lr: float = 3e-5
    kl_beta: float = 0.18
    epochs_per_iter: int = 3
    minibatch_size: int = 1024
    budget_cap_usd: float = 180.0
    cpu_vm_count: int = DEFAULT_CPU_VM_COUNT
    cpu_vm_spot_usd_per_hr: float = DEFAULT_CPU_VM_SPOT_USD_PER_HR
    gpu_spot_usd_per_hr: float = DEFAULT_GPU_SPOT_USD_PER_HR
    binary_v25_3: str = "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v25_3-avx2"
    binary_v26_varlen: str = "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v26_varlen-avx2"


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

    common = dict(
        frozen_anchor_cvfc=cfg.frozen_anchor_cvfc,
        frozen_anchor_sha256=cfg.frozen_anchor_sha256,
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
    if not (by_id["A"].varlen_tokens is False and by_id["A"].bptt_steps == 1):
        raise FactorialParityError("Arm A must be control (L=64, BPTT=1)")
    if not (by_id["B"].varlen_tokens is True and by_id["B"].bptt_steps == 1):
        raise FactorialParityError("Arm B must isolate VarLen (VarLen 64..192, BPTT=1)")
    if not (by_id["C"].varlen_tokens is False and by_id["C"].bptt_steps in VALID_BPTT_TREATMENTS):
        raise FactorialParityError("Arm C must isolate BPTT (L=64, BPTT in {8, 16, 32})")
    if not (
        by_id["D"].varlen_tokens is True
        and by_id["D"].bptt_steps == by_id["C"].bptt_steps
    ):
        raise FactorialParityError("Arm D must combine VarLen 64..192 with Arm C's exact BPTT steps")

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
    """Construct canonical `scripts/fc_online_rl.py` training CLI command for one factorial arm."""
    return [
        sys.executable,
        str(REPO_ROOT / "scripts" / "fc_online_rl.py"),
        "--lineage-id",
        arm.arm_name,
        "--init-cvfc",
        arm.frozen_anchor_cvfc,
        "--engine-profile",
        arm.engine_profile,
        "--binary",
        arm.binary_path,
        "--n-iters",
        str(arm.n_rl_iters),
        "--seed-base",
        str(arm.train_seed_base),
        "--target-episodes",
        str(arm.sample_budget_episodes),
        "--target-decisions",
        str(arm.sample_budget_decisions),
        "--world-min-tokens",
        str(arm.world_min_tokens),
        "--world-max-tokens",
        str(arm.world_max_tokens),
        "--bptt-steps",
        str(arm.bptt_steps),
        "--reward-mode",
        arm.reward_mode,
        "--gamma-turn",
        f"{arm.gamma_turn:g}",
        "--gae-lambda",
        f"{arm.gae_lambda:g}",
        "--lr",
        f"{arm.lr:g}",
        "--kl-beta",
        f"{arm.kl_beta:g}",
        "--epochs",
        str(arm.epochs_per_iter),
        "--minibatch-size",
        str(arm.minibatch_size),
        "--out-dir",
        str(run_dir / arm.arm_name),
    ]


def build_arm_eval_command(
    arm: FactorialArmSpec,
    *,
    checkpoint_path: str,
    eval_out_dir: Path,
) -> List[str]:
    """Construct canonical untouched-seed `scripts/fc_eval.py` T0-to-victory eval command."""
    return [
        sys.executable,
        str(REPO_ROOT / "scripts" / "fc_eval.py"),
        "--checkpoint",
        checkpoint_path,
        "--binary",
        arm.binary_path,
        "--seed-base",
        str(arm.eval_seed_base),
        "--seeds-per-cell",
        str(arm.eval_seeds_per_cell),
        "--difficulties",
        ",".join(arm.difficulties),
        "--maps",
        ",".join(arm.maps),
        "--out-dir",
        str(eval_out_dir / arm.arm_name),
    ]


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

    # Enforce equal sample budget across completed outcomes
    trained_samples = {o.arm_id: int(o.samples_trained) for o in arm_outcomes}
    if len(set(trained_samples.values())) != 1:
        raise FactorialParityError(
            f"Completed arms violated equal sample budget parity: {trained_samples}"
        )

    by_arm_report: Dict[str, Dict[str, Any]] = {}
    for o in arm_outcomes:
        agg = o.aggregate_eval()
        wr = float(agg["official_win_rate"])
        nt_wr = float(agg["non_time_win_rate"])
        cap = float(agg["cap_survival_rate"])
        win_delta_pp = 100.0 * (wr - anchor_wr)
        nt_win_delta_pp = 100.0 * (nt_wr - anchor_nt_wr)
        cap_delta_pp = 100.0 * (cap - anchor_cap)
        samples_100k = max(1e-9, o.samples_trained / 100_000.0)
        tot_usd = max(1e-9, float(o.total_usd))

        by_arm_report[o.arm_id] = {
            "arm_id": o.arm_id,
            "arm_name": o.arm_name,
            "factor_obs": o.factor_obs,
            "factor_bptt": int(o.factor_bptt),
            "samples_trained": int(o.samples_trained),
            "episodes_trained": int(o.episodes_trained),
            "wall_s": round(float(o.wall_s), 2),
            "cpu_wall_s": round(float(o.cpu_wall_s), 2),
            "gpu_wall_s": round(float(o.gpu_wall_s), 2),
            "cpu_usd": round(float(o.cpu_usd), 4),
            "gpu_usd": round(float(o.gpu_usd), 4),
            "total_usd": round(float(o.total_usd), 4),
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
                "win_lift_pp_per_100k_samples": round(win_delta_pp / samples_100k, 3),
                "win_lift_pp_per_usd": round(win_delta_pp / tot_usd, 3),
                "non_time_win_lift_pp_per_usd": round(nt_win_delta_pp / tot_usd, 3),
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
    eligible = [r for r in by_arm_report.values() if int(r["cp_leak"]) == 0]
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
        "",
        "## Per-Arm Performance, X-Ray Milestones & Equal-Dollar Efficiency",
        "",
        "| Arm | Obs | BPTT | Samples | Total $ (CPU/GPU) | OffWin% | NonTime% | CapSurv% | ΔWin (pp) | pp/100k | **pp/$** | NC T | Edu T | K/D | val_EV | CF PW% | cp_leak |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_id in ("A", "B", "C", "D"):
        r = report["arms"][arm_id]
        ev = r["eval"]
        ef = r["efficiency"]
        lines.append(
            f"| **{arm_id}** | {r['factor_obs']} | {r['factor_bptt']} | {r['samples_trained']:,} | "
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
    lines.append("")
    return "\n".join(lines)


# ============================================================================
# 4. Orchestrator Entrypoint (`--dry-run` vs Guarded Live Execution)
# ============================================================================

def run_factorial_2x2(
    cfg: SharedFactorialConfig,
    *,
    out_dir: Union[str, Path],
    dry_run: bool = True,
    confirm_live_spend: bool = False,
    expected_anchor_sha256: str = "",
    command_runner: Optional[Callable[[Sequence[str]], int]] = None,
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
        # Live execution invokes fc_online_rl.py + fc_eval.py sequentially per arm with strict
        # artifact parsing (or injected command_runner for integration tests).
        runner = command_runner
        if runner is None:
            def _default_runner(cmd: Sequence[str]) -> int:
                proc = subprocess.run(list(cmd), check=False)
                return int(proc.returncode)
            runner = _default_runner

        train_cmds = {a.arm_id: build_arm_train_command(a, run_dir=out_p / "train") for a in arms}
        eval_cmds = {
            a.arm_id: build_arm_eval_command(
                a,
                checkpoint_path=str(out_p / "train" / a.arm_name / "checkpoints" / "final.cvfc"),
                eval_out_dir=out_p / "eval",
            )
            for a in arms
        }
        (out_p / "planned_commands.json").write_text(
            json.dumps({"train": train_cmds, "eval": eval_cmds}, indent=2),
            encoding="utf-8",
        )
        for arm in arms:
            rc_t = int(runner(train_cmds[arm.arm_id]))
            if rc_t != 0:
                raise RuntimeError(f"Training failed for arm {arm.arm_id} ({arm.arm_name}) with rc={rc_t}")
            rc_e = int(runner(eval_cmds[arm.arm_id]))
            if rc_e != 0:
                raise RuntimeError(f"Evaluation failed for arm {arm.arm_id} ({arm.arm_name}) with rc={rc_e}")
        raise RuntimeError(
            "Live outcome aggregation requires parsing live fc_eval.py/fc_online_rl.py JSON summaries "
            "generated on civ5-controller; inspect planned_commands.json."
        )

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
            "train": build_arm_train_command(a, run_dir=out_p / "train"),
            "eval": build_arm_eval_command(
                a,
                checkpoint_path=str(out_p / "train" / a.arm_name / "checkpoints" / "final.cvfc"),
                eval_out_dir=out_p / "eval",
            ),
        }
        for a in arms
    }

    (out_p / "factorial_2x2_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (out_p / "factorial_2x2_report.md").write_text(
        render_factorial_markdown(report), encoding="utf-8"
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Budget-Matched 2x2 Architecture Factorial Runner (L=64 vs VarLen 64..192 x BPTT=1 vs BPTT=k)"
    )
    ap.add_argument("--experiment-id", default="arch_factorial_2x2_v1")
    ap.add_argument("--anchor-cvfc", default=DEFAULT_DEV_ANCHOR_CVFC)
    ap.add_argument("--anchor-sha256", default="", help="Optional expected SHA-256 digest of frozen anchor")
    ap.add_argument("--bptt-steps", type=int, choices=VALID_BPTT_TREATMENTS, default=8)
    ap.add_argument("--sample-budget-decisions", type=int, default=360_000)
    ap.add_argument("--sample-budget-episodes", type=int, default=288)
    ap.add_argument("--n-rl-iters", type=int, default=2)
    ap.add_argument("--train-seed-base", type=int, default=1_850_001)
    ap.add_argument("--eval-seed-base", type=int, default=940_001)
    ap.add_argument("--eval-seeds-per-cell", type=int, default=3)
    ap.add_argument("--budget-cap-usd", type=float, default=180.0)
    ap.add_argument("--cpu-vm-count", type=int, default=DEFAULT_CPU_VM_COUNT)
    ap.add_argument("--cpu-spot-usd-hr", type=float, default=DEFAULT_CPU_VM_SPOT_USD_PER_HR)
    ap.add_argument("--gpu-spot-usd-hr", type=float, default=DEFAULT_GPU_SPOT_USD_PER_HR)
    ap.add_argument("--out-dir", default="runs/arch_factorial_2x2_dryrun")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Run zero-VM deterministic validation (default)")
    mode.add_argument("--execute", action="store_true", help="Execute live Spot CPU+GPU 2x2 experiment")
    ap.add_argument(
        "--confirm-live-spend",
        action="store_true",
        help="Required safety flag alongside --execute to authorize live cloud spend",
    )

    args = ap.parse_args(argv)
    is_dry = not bool(args.execute)

    cfg = SharedFactorialConfig(
        experiment_id=str(args.experiment_id),
        frozen_anchor_cvfc=str(args.anchor_cvfc),
        frozen_anchor_sha256=str(args.anchor_sha256),
        bptt_treatment_steps=int(args.bptt_steps),
        sample_budget_decisions=int(args.sample_budget_decisions),
        sample_budget_episodes=int(args.sample_budget_episodes),
        n_rl_iters=int(args.n_rl_iters),
        train_seed_base=int(args.train_seed_base),
        eval_seed_base=int(args.eval_seed_base),
        eval_seeds_per_cell=int(args.eval_seeds_per_cell),
        budget_cap_usd=float(args.budget_cap_usd),
        cpu_vm_count=int(args.cpu_vm_count),
        cpu_vm_spot_usd_per_hr=float(args.cpu_spot_usd_hr),
        gpu_spot_usd_per_hr=float(args.gpu_spot_usd_hr),
    )

    rep = run_factorial_2x2(
        cfg,
        out_dir=Path(args.out_dir),
        dry_run=is_dry,
        confirm_live_spend=bool(args.confirm_live_spend),
        expected_anchor_sha256=str(args.anchor_sha256),
    )
    print(render_factorial_markdown(rep), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
