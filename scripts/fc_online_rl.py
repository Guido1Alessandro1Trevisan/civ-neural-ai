#!/usr/bin/env python3
"""Continuous Async Online RL Engine (`scripts/fc_online_rl.py`).

Production-ready Continuous Async Online RL controller designed for `civ5-controller`,
our 14 Spot CPU VMs (`n2d-highcpu-128` / `n2d-highcpu-96`), and warm GPU learners
(`civ5-rl-learner` A100 / `civ5-rl-gpu-v2` L4):

  - **Strictly Zero-PyTorch at module import time:** `import fc_online_rl` works with
    `sys.modules['torch'] = None` (pure stdlib + `fc_lab_coord`). `torch` is imported
    lazily ONLY inside `run_local_gpu_learner_step` when invoked locally on a GPU host.
  - **Multi-lineage support:** `--lineage-id`, `--mode {curriculum_ladder,selfplay_league,bold_escape}`,
    disjoint VM/GPU leases via `fc_lab_coord.py`, atomic checkpoint manifest & hot-reload.
  - **Persistent actor-worker fleet:** Claims/renews Spot CPU VM leases via `fc_lab_coord.py`,
    skips & backfills stocked-out VMs from the 14-VM pool, caps workers to physical cores
    (zero-SMT speed), and hot-reloads the latest `.cvfc` atomically on every new game start
    (zero cold-boot per iteration).
  - **Bi-Directional Curriculum Auto-Ramp (`CurriculumScheduler`):** Starts on `prince/king`
    (60/40), promotes to `king/emperor` (Prince WR >= 65%, King WR >= 15%) and `emperor/deity`
    (King WR >= 45%, Emperor WR >= 25%), and demotes on forgetting (`emperor_deity -> king_emperor`
    if King WR < 10% or Prince WR < 50%; `king_emperor -> prince_king` if Prince WR < 50%),
    while ALWAYS preserving >= 20% peaceful Prince/Archipelago mix (`prior_004`) via full
    `to_mix_spec_json()`.
  - **Rolling Frontier VGS Hook (`should_trigger_frontier_vgs`):** Periodically triggers
    `scripts/fc_value_guided_search.py` on the CURRENT frontier checkpoint `pi_k`
    (never frozen `Arm D`) every `--vgs-every` (default 10) iterations.
  - **Moving-Anchor Inner Advancement + 9 Hard Kill-Switches + Rollback Circuit Breaker:**
    Advances `anchor = pi_{k-1}` automatically every 5-8 min update (`target_kl=0.025`,
    `--sub12-kl-mult 4.0`, `gamma=0.9985`) UNLESS rolling online telemetry trips a hard
    kill-switch (`cp_leak > 0`, `dow_rate > 0.10`, `bankrupt_turns_delta > +15.0`,
    `t100_cities < 3.5`, `val_max_sub_kl > 0.15`, `cum_kl_from_pi0 > 0.35`,
    `policy_entropy < 0.25`, `prince_wr_drop_pp > 8.0`, or `archipelago_wr_ratio < 0.70`),
    in which case it auto-rolls back to `pi_{k-1}` in 1 step; `>= 3` consecutive rollbacks
    trip `HALTED_ROLLBACK_CIRCUIT_BREAKER` and log an escalation alert.
  - **Decoupled Outer Certification + Plateau Escalation (`evaluate_outer_plateau`):**
    Enqueues `pi_k` into `runs/candidates.jsonl` for an async `N=36` Virgin Gate every
    `--outer-gate-every` (default 15) iterations or on `>= +35` `T200_Sci` / `>= +10pp` WR jump;
    detects proxy reward hacking (`FREEZE_SHAPING_AND_COUNCIL`) and capacity saturation
    (auto-enqueues a `d=256` Gate-0 probe).
  - **Hard Safety:** `SIGTERM`/`SIGHUP` handler + unconditional `finally:` stopping all
    started VMs + releasing `fc_lab_coord` leases + `$250` budget cap / `$20` reserve floor +
    shared `runs/budget_state.json` + `runs/BUDGET_HALT.lock` enforced before every cycle.
"""
from __future__ import annotations

import argparse
import atexit
from collections import deque
import concurrent.futures
import contextlib
import dataclasses
import datetime
import fcntl
import gc
import hashlib
import io
import json
import math
import os
import random
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import zipfile
import zlib
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fc_lab_coord  # noqa: E402


# ============================================================================
# Canonical Constants & Fleet Inventory
# ============================================================================

PERSISTENT_BIN_DIR = "/home/guido/civ5-work/bin"
VALID_ENGINE_PROFILES: Tuple[str, ...] = (
    "v24",
    "v25",
    "v25_2",
    "v25_3",
    "v26_varlen",
    "v26_space_conv",
    "v26_space_conv_r5",
    "v26_space_conv_r6",
    "v26_space_conv_r6_v18",
    "v26_plan_macro_r6",
)
SUBSYSTEM_NAMES: Dict[int, str] = {
    0: "SUB_RESEARCH",
    1: "SUB_CITY_PRODUCTION",
    2: "SUB_CITY_CITIZENS",
    3: "SUB_CITY_PURCHASE",
    4: "SUB_CITY_COMBAT",
    5: "SUB_CITY_CONQUEST",
    6: "SUB_POLICY_CIVICS",
    7: "SUB_RELIGION",
    8: "SUB_TRADE_ROUTE",
    9: "SUB_SETTLER_WORKER",
    10: "SUB_MILITARY_OP",
    11: "SUB_UNIT_ORDER",
    12: "SUB_DIPLOMACY_PROACTIVE",
    13: "SUB_ESPIONAGE_CONGRESS",
    14: "SUB_GREAT_PEOPLE",
}
R6_DEFAULT_UNIT_KEEP_PROB: float = 1.00
R6_DEFAULT_MICRO_KEEP_PROB: float = 0.25
DEFAULT_LEGACY_UNIT_KEEP_PROB: float = 0.12
DEFAULT_LEGACY_MICRO_KEEP_PROB: float = 0.10
DEFAULT_ENGINE_PROFILE = "v25"
MIMALLOC_SO_PATH = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
DEFAULT_ONLINE_SEED_BASE = 1_600_001

ENGINE_PROFILES: Dict[str, Dict[str, Any]] = {
    "v24": {
        "binary_name": "civ5-headless-fc-pure-v24-avx2",
        "remote_binary": f"{PERSISTENT_BIN_DIR}/civ5-headless-fc-pure-v24-avx2",
        "local_binary": str(REPO_ROOT / "runs" / "bin" / "civ5-headless-fc-pure-v24-avx2"),
        "env": {
            "CIV5_FC_V23_INTERFACE": "1",
            "CIV5_FC_V24_PLAN_PERSIST": "1",
            "CIV5_FC_V24_PLAN_EMA": "0.15",
            "CIV5_FC_V24_RIVAL_OBS": "1",
        },
    },
    "v25": {
        "binary_name": "civ5-headless-fc-pure-v25-avx2",
        "remote_binary": f"{PERSISTENT_BIN_DIR}/civ5-headless-fc-pure-v25-avx2",
        "local_binary": str(REPO_ROOT / "runs" / "bin" / "civ5-headless-fc-pure-v25-avx2"),
        "env": {
            "CIV5_FC_V23_INTERFACE": "1",
            "CIV5_FC_V24_PLAN_PERSIST": "1",
            "CIV5_FC_V24_PLAN_EMA": "0.15",
            "CIV5_FC_V24_RIVAL_OBS": "1",
            "CIV5_FC_V25_NAVAL_ECON": "1",
        },
    },
    "v25_2": {
        "binary_name": "civ5-headless-fc-pure-v25_2-avx2",
        "remote_binary": f"{PERSISTENT_BIN_DIR}/civ5-headless-fc-pure-v25_2-avx2",
        "local_binary": str(REPO_ROOT / "runs" / "bin" / "civ5-headless-fc-pure-v25_2-avx2"),
        "env": {
            "CIV5_FC_V23_INTERFACE": "1",
            "CIV5_FC_V24_PLAN_PERSIST": "1",
            "CIV5_FC_V24_PLAN_EMA": "0.15",
            "CIV5_FC_V24_RIVAL_OBS": "1",
            "CIV5_FC_V25_NAVAL_ECON": "1",
            "CIV5_FC_V25_SAFE_EMERG_SS": "0",
        },
    },
    "v25_3": {
        "binary_name": "civ5-headless-fc-pure-v25_3-avx2",
        "remote_binary": f"{PERSISTENT_BIN_DIR}/civ5-headless-fc-pure-v25_3-avx2",
        "local_binary": str(REPO_ROOT / "runs" / "bin" / "civ5-headless-fc-pure-v25_3-avx2"),
        "env": {
            "CIV5_FC_V23_INTERFACE": "1",
            "CIV5_FC_V24_PLAN_PERSIST": "1",
            "CIV5_FC_V24_PLAN_EMA": "0.15",
            "CIV5_FC_V24_RIVAL_OBS": "1",
            "CIV5_FC_V25_NAVAL_ECON": "1",
            "CIV5_FC_V25_SAFE_EMERG_SS": "0",
        },
    },
    "v26_varlen": {
        "binary_name": "civ5-headless-fc-pure-v26_varlen-avx2",
        "remote_binary": f"{PERSISTENT_BIN_DIR}/civ5-headless-fc-pure-v26_varlen-avx2",
        "local_binary": str(REPO_ROOT / "runs" / "bin" / "civ5-headless-fc-pure-v26_varlen-avx2"),
        "env": {
            "CIV5_FC_V23_INTERFACE": "1",
            "CIV5_FC_V24_PLAN_PERSIST": "1",
            "CIV5_FC_V24_PLAN_EMA": "0.15",
            "CIV5_FC_V24_RIVAL_OBS": "1",
            "CIV5_FC_V25_NAVAL_ECON": "1",
            "CIV5_FC_V25_SAFE_EMERG_SS": "0",
            "CIV5_FC_VARLEN_WORLD": "1",
        },
    },
    "v26_space_conv": {
        "binary_name": "civ5-headless-fc-pure-v26_varlen-avx2",
        "remote_binary": f"{PERSISTENT_BIN_DIR}/civ5-headless-fc-pure-v26_varlen-avx2",
        "local_binary": str(REPO_ROOT / "runs" / "bin" / "civ5-headless-fc-pure-v26_varlen-avx2"),
        "env": {
            "CIV5_FC_V23_INTERFACE": "1",
            "CIV5_FC_V24_PLAN_PERSIST": "1",
            "CIV5_FC_V24_PLAN_EMA": "0.15",
            "CIV5_FC_V24_RIVAL_OBS": "1",
            "CIV5_FC_V25_NAVAL_ECON": "1",
            "CIV5_FC_V25_SAFE_EMERG_SS": "0",
            "CIV5_FC_VARLEN_WORLD": "1",
            "CIV5_FC_V26_SPACE_CONV": "1",
        },
    },
    "v26_space_conv_r5": {
        "binary_name": "civ5-headless-fc-pure-v26_varlen-avx2",
        "remote_binary": f"{PERSISTENT_BIN_DIR}/civ5-headless-fc-pure-v26_varlen-avx2",
        "local_binary": str(REPO_ROOT / "runs" / "bin" / "civ5-headless-fc-pure-v26_varlen-avx2"),
        "env": {
            "CIV5_FC_V23_INTERFACE": "1",
            "CIV5_FC_V24_PLAN_PERSIST": "1",
            "CIV5_FC_V24_PLAN_EMA": "0.15",
            "CIV5_FC_V24_RIVAL_OBS": "1",
            "CIV5_FC_V25_NAVAL_ECON": "1",
            "CIV5_FC_V25_SAFE_EMERG_SS": "0",
            "CIV5_FC_VARLEN_WORLD": "1",
            "CIV5_FC_V26_SPACE_CONV": "1",
            "CIV5_FC_REWARD_V5_SURV": "1",
        },
    },
    "v26_space_conv_r6": {
        "binary_name": "civ5-headless-fc-pure-v26_varlen-avx2",
        "remote_binary": f"{PERSISTENT_BIN_DIR}/civ5-headless-fc-pure-v26_varlen-avx2",
        "local_binary": str(REPO_ROOT / "runs" / "bin" / "civ5-headless-fc-pure-v26_varlen-avx2"),
        "env": {
            "CIV5_FC_V23_INTERFACE": "1",
            "CIV5_FC_V24_PLAN_PERSIST": "1",
            "CIV5_FC_V24_PLAN_EMA": "0.15",
            "CIV5_FC_V24_RIVAL_OBS": "1",
            "CIV5_FC_V25_NAVAL_ECON": "1",
            "CIV5_FC_V25_SAFE_EMERG_SS": "0",
            "CIV5_FC_VARLEN_WORLD": "1",
            "CIV5_FC_V26_SPACE_CONV": "1",
            "CIV5_FC_REWARD_V5_SURV": "1",
            "CIV5_FC_REWARD_V6_EVENT": "1",
            "CIV5_FC_SIEGE_KEEP_ALL": "1",
        },
    },
    "v26_space_conv_r6_v18": {
        "binary_name": "v18b-fowfix-avx2",
        "remote_binary": f"{PERSISTENT_BIN_DIR}/v18b-fowfix-avx2",
        "local_binary": str(REPO_ROOT / "runs" / "bin" / "v18b-fowfix-avx2"),
        "env": {
            "CIV5_FC_V23_INTERFACE": "1",
            "CIV5_FC_V24_PLAN_PERSIST": "1",
            "CIV5_FC_V24_PLAN_EMA": "0.15",
            "CIV5_FC_V24_RIVAL_OBS": "1",
            "CIV5_FC_V25_NAVAL_ECON": "1",
            "CIV5_FC_V25_SAFE_EMERG_SS": "0",
            "CIV5_FC_VARLEN_WORLD": "1",
            "CIV5_FC_V26_SPACE_CONV": "1",
            "CIV5_FC_V18_CULTURE_OBS": "1",
            "CIV5_FC_V18_CS_GIFT_UNCAP": "1",
            "CIV5_FC_REWARD_V5_SURV": "1",
            "CIV5_FC_REWARD_V6_EVENT": "1",
            "CIV5_FC_SIEGE_KEEP_ALL": "1",
        },
    },
    "v26_plan_macro_r6": {
        "binary_name": "civ5-headless-fc-pure-v26_varlen-avx2",
        "remote_binary": f"{PERSISTENT_BIN_DIR}/civ5-headless-fc-pure-v26_varlen-avx2",
        "local_binary": str(REPO_ROOT / "runs" / "bin" / "civ5-headless-fc-pure-v26_varlen-avx2"),
        "env": {
            "CIV5_FC_V23_INTERFACE": "1",
            "CIV5_FC_V24_PLAN_PERSIST": "1",
            "CIV5_FC_V24_PLAN_EMA": "0",
            "CIV5_FC_V24_PLAN_INTERVAL": "15",
            "CIV5_FC_V24_RIVAL_OBS": "1",
            "CIV5_FC_V25_NAVAL_ECON": "1",
            "CIV5_FC_V25_SAFE_EMERG_SS": "0",
            "CIV5_FC_VARLEN_WORLD": "1",
            "CIV5_FC_V26_SPACE_CONV": "1",
            "CIV5_FC_REWARD_V5_SURV": "1",
            "CIV5_FC_REWARD_V6_EVENT": "1",
            "CIV5_FC_SIEGE_KEEP_ALL": "1",
        },
    },
}

WORKER_BUNDLE_FILES: Tuple[Tuple[str, str], ...] = (
    ("scripts/fc_online_actor_worker.py", "scripts/fc_online_actor_worker.py"),
    ("scripts/fc_eval.py", "scripts/fc_eval.py"),
    ("scripts/fc_eval_fleet.py", "scripts/fc_eval_fleet.py"),
    ("scripts/fc_build_preserve_bank.py", "scripts/fc_build_preserve_bank.py"),
    ("scripts/fc_real_bnw_rl.py", "scripts/fc_real_bnw_rl.py"),
    ("scripts/fc_lab_coord.py", "scripts/fc_lab_coord.py"),
    ("src/civ_ai/civ5/eval/stats_ci.py", "src/civ_ai/civ5/eval/stats_ci.py"),
    ("src/civ_ai/civ5/training/rl_methodology_fixes.py", "src/civ_ai/civ5/training/rl_methodology_fixes.py"),
)

GPU_CODE_SYNC_FILES: Tuple[str, ...] = (
    "scripts/fc_real_bnw_rl.py",
    "scripts/fc_referee_audit.py",
    "scripts/fc_gpu_batch_triage.py",
    "scripts/fc_build_preserve_bank.py",
    "scripts/fc_eval.py",
    "scripts/fc_eval_fleet.py",
    "scripts/fc_lab_coord.py",
    "scripts/fc_space_imitation_train.py",
    "src/civ_ai/civ5/eval/stats_ci.py",
    "src/civ_ai/civ5/training/rl_methodology_fixes.py",
    "src/civ_ai/civ5/training/fc_gpu_rl_trainer.py",
    "src/civ_ai/civ5/training/fast_gpu_trainer.py",
    "src/civ_ai/civ5/training/fc_rl_ops.py",
    "src/civ_ai/civ5/models/recurrent_plan.py",
    "src/civ_ai/civ5/models/pure_civformer.py",
)

DEFAULT_BINARY = ENGINE_PROFILES[DEFAULT_ENGINE_PROFILE]["remote_binary"]
DEFAULT_DB = "/home/guido/civ5-work/data/equal.db"
DEFAULT_LUA = "/home/guido/civ5-work/data/lua"
DEFAULT_CLAIMS_DIR = REPO_ROOT / "runs" / "claims"
DEFAULT_QUEUE_PATH = REPO_ROOT / "runs" / "candidates.jsonl"
DEFAULT_LEDGER_PATH = REPO_ROOT / "runs" / "lab_velocity_ledger.jsonl"
DEFAULT_BUDGET_STATE_PATH = REPO_ROOT / "runs" / "budget_state.json"
DEFAULT_BUDGET_HALT_LOCK_PATH = REPO_ROOT / "runs" / "BUDGET_HALT.lock"
DEFAULT_WORK_ROOT = REPO_ROOT / "runs" / "online_rl"
DEFAULT_BASELINE_ID = "cf_trade_plus_sci_safe_c6"

VALID_MODES: Tuple[str, ...] = ("curriculum_ladder", "selfplay_league", "bold_escape")
VALID_ACTOR_MODES: Tuple[str, ...] = ("stream", "batch")
DEFAULT_ACTOR_MODE_CLI: str = "stream"
DEFAULT_MAX_POLICY_LAG: int = 2
DEFAULT_STREAM_FLUSH_GAMES: int = 16
DEFAULT_STREAM_FLUSH_DECISIONS: int = 24_000
DEFAULT_STREAM_FLUSH_SEC: float = 45.0
DEFAULT_STREAM_POLL_SEC: float = 8.0
DEFAULT_STREAM_COLLECT_TIMEOUT_SEC: float = 1800.0
DEFAULT_STREAM_VM_STALL_TIMEOUT_SEC: float = 900.0
DEFAULT_STREAM_FLEET_STALL_TIMEOUT_SEC: float = 1200.0
DEFAULT_MAX_STAGING_GB: float = 24.0
DEFAULT_MIN_FREE_DISK_GB: float = 40.0
DEFAULT_MAX_STAGING_BYTES: int = 24 * 1024**3
DEFAULT_MIN_CONTROLLER_FREE_BYTES: int = 40 * 1024**3
VALID_TRAINER_BACKENDS: Tuple[str, ...] = ("fast_single_process", "real_bnw_rl")
VALID_ONLINE_ANCHOR_MODES: Tuple[str, ...] = ("moving_prev", "dual_anchor")
DEFAULT_ONLINE_ANCHOR_MODE: str = "moving_prev"
DEFAULT_DUAL_ANCHOR_SUB12_COEF: float = 0.40
DEFAULT_DUAL_ANCHOR_SUB1_PEACE_COEF: float = 0.20
DEFAULT_CAP_RISK_AUX_COEF: float = 0.40
DEFAULT_RL_V_WIN_MIN: float = -1.5
DEFAULT_RL_V_WIN_MAX: float = 3.8
DEFAULT_ARM_D_CVFC_REL: str = "runs/cf_discovery_prep/cf_trade_plus_sci_safe_c6.cvfc"

GCP_ACCOUNT = os.environ.get("CIV5_GCP_ACCOUNT", "")
GCP_PROJECT = os.environ.get("CIV5_GCP_PROJECT", "reinforcenow")
SSH_KEY = str(Path.home() / ".ssh" / "civ5_gcp_ed25519")
SSH_PUB_KEY = str(Path.home() / ".ssh" / "civ5_gcp_ed25519.pub")

# Multi-zone L4 burst fallback candidates when civ5-rl-gpu-v2 (us-central1-b) hits Spot stockout.
# Always try US Spot zones FIRST (lowest latency & ~$0.35/hr) before non-US Spot or on-demand / asia-east1-a.
# Tuple: (zone, machine_type, hourly_usd, is_spot)
L4_BURST_CANDIDATES: Tuple[Tuple[str, str, float, bool], ...] = (
    # 1. US Spot zones FIRST
    ("us-central1-a", "g2-standard-12", 0.35, True),
    ("us-central1-c", "g2-standard-12", 0.35, True),
    ("us-east1-b", "g2-standard-12", 0.35, True),
    ("us-east1-c", "g2-standard-12", 0.35, True),
    ("us-east4-a", "g2-standard-12", 0.37, True),
    ("us-west1-a", "g2-standard-12", 0.35, True),
    ("us-west4-a", "g2-standard-12", 0.37, True),
    # 2. Non-US Spot zones next
    ("europe-west1-c", "g2-standard-12", 0.38, True),
    ("europe-west6-b", "g2-standard-12", 0.38, True),
    ("asia-east1-a", "g2-standard-12", 0.38, True),
    ("asia-east1-b", "g2-standard-12", 0.38, True),
    # 3. US on-demand fallback
    ("us-central1-a", "g2-standard-8", 0.85, False),
    ("us-central1-c", "g2-standard-8", 0.85, False),
    ("us-east1-b", "g2-standard-8", 0.85, False),
    ("us-east1-c", "g2-standard-8", 0.85, False),
    ("us-east4-a", "g2-standard-8", 0.90, False),
    ("us-west1-a", "g2-standard-8", 0.85, False),
    ("us-west4-a", "g2-standard-8", 0.90, False),
    # 4. Non-US on-demand fallback last
    ("europe-west1-c", "g2-standard-8", 0.90, False),
    ("europe-west4-a", "g2-standard-8", 0.90, False),
    ("europe-west6-b", "g2-standard-8", 0.95, False),
    ("asia-east1-a", "g2-standard-8", 0.90, False),
)

GCLOUD_START_TIMEOUT_SEC = 180.0
GCLOUD_DESCRIBE_TIMEOUT_SEC = 60.0
GCLOUD_STOP_TIMEOUT_SEC = 180.0
GPU_NOT_READY_MAX_RETRIES = 2
GPU_NOT_READY_BACKOFF_SEC = 15.0
GCLOUD_TEARDOWN_MAX_WORKERS = 6
GCLOUD_STOP_MAX_WORKERS = GCLOUD_TEARDOWN_MAX_WORKERS
SSH_READY_TIMEOUT_SEC = 90.0
GPU_SSH_READY_TIMEOUT_SEC = 240.0
SSH_TIMEOUT_SEC = 120.0
SSH_CLEANUP_TIMEOUT_SEC = 15.0
SCP_TIMEOUT_SEC = 300.0
SSH_COLLECT_TIMEOUT_SEC = 900.0
SSH_TRAIN_TIMEOUT_SEC = 1200.0
VGS_TIMEOUT_SEC = 600.0


def resolve_gpu_train_timeout_sec(
    gpu_name: str,
    bptt_len: int = 1,
    machine_type: str = "",
) -> float:
    """Return dynamic SSH training timeout (Bug #35 + Bug #229) so BPTT=8 on 2.4M-row chunks is never killed prematurely."""
    nm = str(gpu_name or "").strip().lower()
    mt = str(machine_type or "").strip().lower()
    is_l4 = ("l4" in nm) or ("gpu-v2" in nm) or mt.startswith("g2-")
    if int(bptt_len or 1) > 1:
        return 3600.0
    if is_l4:
        return 1800.0
    return float(SSH_TRAIN_TIMEOUT_SEC)


def compute_stream_grace_deadlines(
    now_poll_init: float,
    deadline: float,
    *,
    max_scenario_row_share: Optional[float] = None,
    hold_complete_crn_groups: bool = False,
) -> Tuple[float, float]:
    """Return `(non_prince_grace_deadline, scenario_full_game_grace_deadline)` (Bugs #36/#324).

    Turn-0 full games require ~150-240s on cold start whereas 40T siege scenarios finish in ~23s.
    Reusing the 90s `non_prince_grace_deadline` for `max_scenario_row_share` caused Iter 1 to merge
    100% scenarios / 0 full games before the first Turn-0 game could finish.
    Similarly, under Bug #322 atomic K-replica CRN-group buffering (`hold_complete_crn_groups=True`),
    Emperor/Immortal/Deity K=4 groups wait for their slowest replica (~150-300s on cold start), so a
    90s `non_prince_grace` expired and merged 100% Prince rows on Iter 1 (`arb1195` Bug #324).
    """
    span = max(1.0, float(deadline) - float(now_poll_init))
    if hold_complete_crn_groups:
        non_prince_grace = min(float(deadline), float(now_poll_init) + min(360.0, 0.70 * span))
    else:
        non_prince_grace = min(float(deadline), float(now_poll_init) + min(90.0, 0.5 * span))
    if max_scenario_row_share is not None:
        scen_full_grace = min(float(deadline), float(now_poll_init) + min(420.0, 0.70 * span))
    else:
        scen_full_grace = non_prince_grace
    return non_prince_grace, scen_full_grace


def is_staged_stream_ready_for_merge(
    *,
    now_ts: float,
    accumulated_decisions: int,
    poll_target_decisions: int,
    staged_entries: Sequence[Mapping[str, Any]],
    max_scenario_row_share: Optional[float],
    max_prince_row_share: Optional[float],
    non_prince_grace_deadline: float,
    scenario_full_game_grace_deadline: float,
    entry_diff_fn: Callable[[Mapping[str, Any]], Tuple[int, int]],
    entry_scen_fn: Callable[[Mapping[str, Any]], Tuple[int, int]],
) -> bool:
    """Return True iff staged streaming chunks are ready to merge without 100%-scenario or Prince-flood bypass."""
    if int(accumulated_decisions) < int(poll_target_decisions):
        return False
    # Bug #33/#36/#40: Check BOTH Turn-0 full-game readiness AND minimum scenario-bank readiness
    # under the dedicated 420s cold-start grace deadline so neither fast 40T scenarios (100% scen /
    # 0 full) NOR lag-1 full-game backlogs (0% scen / 100% full limit cycle) bypass the target mix!
    if max_scenario_row_share is not None:
        tot_sc_dec = 0
        tot_full_dec = 0
        for _se in staged_entries:
            _sd, _fd = entry_scen_fn(_se)
            tot_sc_dec += int(_sd)
            tot_full_dec += int(_fd)
        max_scen_usable = int(poll_target_decisions * float(max_scenario_row_share))
        min_scen_ready = max(1, int(math.floor(float(poll_target_decisions) * float(max_scenario_row_share) * 0.50)))
        eff_usable_scen = tot_full_dec + min(tot_sc_dec, max_scen_usable)
        if (
            tot_full_dec <= 0
            or tot_sc_dec < min_scen_ready
            or eff_usable_scen < int(poll_target_decisions)
        ) and float(now_ts) < float(scenario_full_game_grace_deadline):
            return False
    if max_prince_row_share is None or float(now_ts) >= float(non_prince_grace_deadline):
        return True
    tot_p_dec = 0
    tot_np_dec = 0
    for _se in staged_entries:
        _pd, _npd = entry_diff_fn(_se)
        tot_p_dec += int(_pd)
        tot_np_dec += int(_npd)
    eff_usable_dec = tot_np_dec + min(tot_p_dec, int(poll_target_decisions * float(max_prince_row_share)))
    return eff_usable_dec >= int(poll_target_decisions)


def verify_stream_engine_hashes(chunk_shas: Mapping[str, str], expected: str) -> None:
    """Check the generating binary recorded for each selected shard, including carryover."""
    for chunk, digest in chunk_shas.items():
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise RuntimeError(f"Missing verified engine_sha256 for streaming chunk {chunk}")
        if digest != expected:
            raise RuntimeError(
                f"Streaming chunk {chunk} reported engine_sha256={digest[:16]} != expected {expected[:16]}"
            )


def select_streaming_chunks_for_merge(
    staged_entries: Sequence[Dict[str, Any]],
    *,
    select_target_decisions: int,
    max_prince_row_share: Optional[float],
    max_scenario_row_share: Optional[float],
    entry_diff_fn: Callable[[Mapping[str, Any]], Tuple[int, int]],
    entry_scen_fn: Callable[[Mapping[str, Any]], Tuple[int, int]],
    min_prince_row_share: Optional[float] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Select newest-policy chunks honoring Prince floor/cap and causal scenario quotas (Bugs #31/#33/#36/#72).

    When `min_prince_row_share` is active alongside `max_prince_row_share`, reserves newest-policy
    Prince-bearing chunks up to `target_prince_floor` first so pure King/Emperor chunks cannot
    starve Prince down to 0% before `merge_and_validate_npz_shards`'s floor runs (Bug #72).
    When `max_scenario_row_share` is active, selects from full-game-bearing chunks up to `target_full_sel`
    and scenario-bearing chunks up to `target_scen_sel` (both strictly newest `policy_iter` first) before
    any fallback top-up — preventing both 100%-scenario floods AND 0%-scenario starvation!
    """
    def _chunk_sort_key(e: Mapping[str, Any]) -> Tuple[int, float, str]:
        p_it = int(e["meta"].get("policy_iter", 0) or 0)
        cid = str(e["chunk_id"])
        if max_prince_row_share is None:
            return (-p_it, 0.0, cid)
        _pd, _npd = entry_diff_fn(e)
        _tot = max(1, int(_pd) + int(_npd))
        return (-p_it, -float(_npd) / float(_tot), cid)

    def _prince_floor_sort_key(item: Tuple[int, Dict[str, Any]]) -> Tuple[int, int, str]:
        _idx, e = item
        p_it = int(e["meta"].get("policy_iter", 0) or 0)
        _pd, _npd = entry_diff_fn(e)
        return (-p_it, -int(_pd), str(e["chunk_id"]))

    eff_min_prince = 0.0
    if (
        min_prince_row_share is not None
        and max_prince_row_share is not None
        and float(min_prince_row_share) > 0.0
    ):
        eff_min_prince = min(float(min_prince_row_share), float(max_prince_row_share))
    target_prince_floor = (
        int(math.floor(float(select_target_decisions) * eff_min_prince))
        if eff_min_prince > 0.0
        else 0
    )

    ordered_entries = sorted(staged_entries, key=_chunk_sort_key)
    if max_scenario_row_share is None:
        selected_ids_no_scen: set[int] = set()
        selected_entries: List[Dict[str, Any]] = []
        selected_decisions = 0
        selected_prince_dec = 0
        selected_non_prince_dec = 0

        # Bug #72 Pass 0: reserve newest-policy Prince-bearing chunks up to target_prince_floor
        # so pure King/Emperor chunks never starve Prince down to 0% before shard merge.
        if target_prince_floor > 0:
            prince_candidates = [
                (idx_e, entry)
                for idx_e, entry in enumerate(ordered_entries)
                if int(entry_diff_fn(entry)[0]) > 0
            ]
            prince_candidates.sort(key=_prince_floor_sort_key)
            for idx_e, entry in prince_candidates:
                if selected_prince_dec >= target_prince_floor:
                    break
                selected_ids_no_scen.add(idx_e)
                selected_entries.append(entry)
                selected_decisions += int(entry["decisions"])
                _pd, _npd = entry_diff_fn(entry)
                selected_prince_dec += int(_pd)
                selected_non_prince_dec += int(_npd)

        for idx_e, entry in enumerate(ordered_entries):
            if idx_e in selected_ids_no_scen:
                continue
            if max_prince_row_share is not None:
                eff_sel = selected_non_prince_dec + min(
                    selected_prince_dec, int(select_target_decisions * float(max_prince_row_share))
                )
                done_selecting = (eff_sel >= select_target_decisions) and bool(selected_entries)
            else:
                done_selecting = (selected_decisions >= select_target_decisions) and bool(selected_entries)
            if done_selecting:
                continue
            selected_ids_no_scen.add(idx_e)
            selected_entries.append(entry)
            selected_decisions += int(entry["decisions"])
            _pd, _npd = entry_diff_fn(entry)
            selected_prince_dec += int(_pd)
            selected_non_prince_dec += int(_npd)
        excess_entries = [
            entry for idx_e, entry in enumerate(ordered_entries) if idx_e not in selected_ids_no_scen
        ]
        return selected_entries, excess_entries

    target_scen_sel = max(1, int(math.floor(float(select_target_decisions) * float(max_scenario_row_share))))
    target_full_sel = max(1, int(select_target_decisions) - target_scen_sel)
    selected_ids: set[int] = set()
    selected_entries = []
    sel_full_dec = 0
    sel_scen_dec = 0
    sel_prince_dec = 0
    sel_non_prince_dec = 0

    def _take(idx_e: int, entry: Dict[str, Any]) -> None:
        nonlocal sel_full_dec, sel_scen_dec, sel_prince_dec, sel_non_prince_dec
        selected_ids.add(idx_e)
        selected_entries.append(entry)
        _sd, _fd = entry_scen_fn(entry)
        sel_scen_dec += int(_sd)
        sel_full_dec += int(_fd)
        _pd, _npd = entry_diff_fn(entry)
        sel_prince_dec += int(_pd)
        sel_non_prince_dec += int(_npd)

    # Bug #72 Pass 0: reserve newest-policy full-game Prince-bearing chunks up to target_prince_floor
    if target_prince_floor > 0:
        prince_full_candidates = [
            (idx_e, entry)
            for idx_e, entry in enumerate(ordered_entries)
            if int(entry_scen_fn(entry)[1]) > 0 and int(entry_diff_fn(entry)[0]) > 0
        ]
        prince_full_candidates.sort(key=_prince_floor_sort_key)
        for idx_e, entry in prince_full_candidates:
            if sel_prince_dec >= target_prince_floor or (sel_full_dec >= target_full_sel and sel_prince_dec > 0):
                break
            _take(idx_e, entry)

    # Pass A: full-game-bearing chunks (newest policy_iter first, King/Emperor-rich first)
    for idx_e, entry in enumerate(ordered_entries):
        if idx_e in selected_ids:
            continue
        _sd, _fd = entry_scen_fn(entry)
        if int(_fd) <= 0:
            continue
        need_full = sel_full_dec < target_full_sel
        need_np = (
            max_prince_row_share is not None
            and (sel_non_prince_dec + min(sel_prince_dec, int(select_target_decisions * float(max_prince_row_share))))
            < target_full_sel
        )
        if not (need_full or need_np):
            break
        _take(idx_e, entry)

    # Pass B: scenario-bearing chunks (newest policy_iter first) up to target_scen_sel
    for idx_e, entry in enumerate(ordered_entries):
        if idx_e in selected_ids:
            continue
        _sd, _fd = entry_scen_fn(entry)
        if int(_sd) <= 0:
            continue
        if sel_scen_dec >= target_scen_sel:
            break
        _take(idx_e, entry)

    # Pass C: fallback top-up if combined effective decisions are still short of select_target_decisions
    for idx_e, entry in enumerate(ordered_entries):
        if idx_e in selected_ids:
            continue
        eff_sc = sel_full_dec + min(sel_scen_dec, target_scen_sel)
        if eff_sc >= select_target_decisions and bool(selected_entries):
            break
        _take(idx_e, entry)

    excess_entries = [entry for idx_e, entry in enumerate(ordered_entries) if idx_e not in selected_ids]
    return selected_entries, excess_entries


def compute_stream_pull_budget_caps(
    poll_target_decisions: int,
    *,
    max_prince_row_share: Optional[float] = None,
    max_scenario_row_share: Optional[float] = None,
) -> Tuple[int, int, int]:
    """Return `(poll_dec_budget_cap, poll_full_dec_budget_cap, poll_scen_dec_budget_cap)` (Bug #37).

    When `max_scenario_row_share` is active, full-game and pure-scenario chunks use separate pull
    budgets so fast 40T scenario chunks can NEVER fill a single pooled decision budget and starve
    Turn-0 full-game chunks until the 420s cold-start grace deadline expires.
    """
    t = max(1, int(poll_target_decisions))
    if max_prince_row_share is not None or max_scenario_row_share is not None:
        poll_dec_cap = max(int(t * 2.5), t + 250000)
    else:
        poll_dec_cap = max(int(t * 1.5), t + 100000)
    if max_scenario_row_share is None:
        return poll_dec_cap, poll_dec_cap, 0
    full_cap = (
        max(int(t * 2.0), t + 200000)
        if max_prince_row_share is not None
        else max(int(t * 1.5), t + 100000)
    )
    scen_share = max(0.05, min(0.95, float(max_scenario_row_share)))
    scen_cap = max(int(t * scen_share * 1.5), int(t * scen_share) + 40000)
    return poll_dec_cap, full_cap, scen_cap


def compute_stream_prince_pull_budget_caps(
    poll_target_decisions: int,
    *,
    max_prince_row_share: Optional[float] = None,
) -> Tuple[int, int]:
    """Return `(poll_prince_dec_budget_cap, poll_non_prince_dec_budget_cap)` (Bug #350).

    When `max_prince_row_share` is active (e.g. `emperor_immortal` with `prince=0.20` and
    `hold_complete_crn_groups=True`), fast Prince Archipelago K=4 chunks finish first and used to
    fill the pooled `poll_dec_budget_cap` (450k-550k), returning `stop_vm/decision_budget_cap` for
    all Emperor/Immortal/Deity chunks and deadlocking `_short_stream_merge` into `HALTED_STREAM_STALL`.
    Separate Prince vs non-Prince pull budgets cap pure-Prince staging tightly while ALWAYS letting
    Emperor/Immortal/Deity chunks pull.
    """
    if max_prince_row_share is None:
        return 0, 0
    t = max(1, int(poll_target_decisions))
    p_share = max(0.05, min(0.95, float(max_prince_row_share)))
    prince_cap = max(int(t * p_share * 1.5), int(t * p_share) + 40000)
    non_prince_cap = max(int(t * (1.0 - p_share) * 2.0), int(t * (1.0 - p_share)) + 150000)
    return prince_cap, non_prince_cap


def decide_stream_chunk_pull_action(
    *,
    c_scen_dec: int,
    c_full_dec: int,
    c_policy_iter: int,
    ref_policy_iter: int,
    max_scenario_row_share: Optional[float],
    poll_dec_claimed: int,
    poll_dec_budget_cap: int,
    poll_full_dec_claimed: int,
    poll_full_dec_budget_cap: int,
    poll_scen_dec_claimed: int,
    poll_scen_dec_claimed_fresh: int,
    poll_scen_dec_budget_cap: int,
    c_prince_dec: int = 0,
    c_non_prince_dec: int = 0,
    max_prince_row_share: Optional[float] = None,
    poll_prince_dec_claimed: int = 0,
    poll_prince_dec_claimed_fresh: int = 0,
    poll_prince_dec_budget_cap: int = 0,
    poll_non_prince_dec_claimed: int = 0,
    poll_non_prince_dec_budget_cap: int = 0,
) -> Tuple[str, str]:
    """Decide whether to `'pull'`, `'skip'`, `'purge_remote'`, or `'stop_vm'` for a remote chunk (Bugs #37, #350)."""
    use_prince_split = (
        max_prince_row_share is not None
        and int(poll_prince_dec_budget_cap) > 0
        and int(poll_non_prince_dec_budget_cap) > 0
    )

    if max_scenario_row_share is not None and int(c_full_dec) <= 0:
        # Pure-scenario chunk (`c_full_dec == 0` and `c_scen_dec > 0`):
        scen_full = int(poll_scen_dec_claimed) >= int(poll_scen_dec_budget_cap)
        scen_fresh_full = int(poll_scen_dec_claimed_fresh) >= int(poll_scen_dec_budget_cap)
        if not scen_full:
            return "pull", ""
        if int(c_policy_iter) >= int(ref_policy_iter) and not scen_fresh_full:
            return "pull", ""
        if scen_fresh_full or int(c_policy_iter) < int(ref_policy_iter):
            return "purge_remote", "excess_scenario_cap"
        return "skip", "scenario_decision_budget_cap"

    if use_prince_split:
        prince_full = int(poll_prince_dec_claimed) >= int(poll_prince_dec_budget_cap)
        prince_fresh_full = int(poll_prince_dec_claimed_fresh) >= int(poll_prince_dec_budget_cap)
        non_prince_full = int(poll_non_prince_dec_claimed) >= int(poll_non_prince_dec_budget_cap)
        scen_done = (max_scenario_row_share is None) or (
            int(poll_scen_dec_claimed) >= int(poll_scen_dec_budget_cap)
            and int(poll_scen_dec_claimed_fresh) >= int(poll_scen_dec_budget_cap)
        )
        # Non-Prince-bearing chunk (or unknown legacy diff breakdown): NEVER blocked by Prince saturation!
        if int(c_non_prince_dec) > 0 or int(c_prince_dec) <= 0:
            if not non_prince_full:
                return "pull", ""
            if prince_full and prince_fresh_full and scen_done:
                return "stop_vm", "decision_budget_cap"
            return "skip", "non_prince_decision_budget_cap"
        # Pure-Prince chunk (`c_non_prince_dec == 0` and `c_prince_dec > 0`):
        if not prince_full:
            return "pull", ""
        if int(c_policy_iter) >= int(ref_policy_iter) and not prince_fresh_full:
            return "pull", ""
        if prince_fresh_full or int(c_policy_iter) < int(ref_policy_iter):
            return "purge_remote", "excess_prince_cap"
        return "skip", "prince_decision_budget_cap"

    if max_scenario_row_share is None:
        if int(poll_dec_claimed) >= int(poll_dec_budget_cap):
            return "stop_vm", "decision_budget_cap"
        return "pull", ""

    full_full = int(poll_full_dec_claimed) >= int(poll_full_dec_budget_cap)
    scen_full = int(poll_scen_dec_claimed) >= int(poll_scen_dec_budget_cap)
    scen_fresh_full = int(poll_scen_dec_claimed_fresh) >= int(poll_scen_dec_budget_cap)

    if not full_full:
        return "pull", ""
    if scen_full and scen_fresh_full:
        return "stop_vm", "decision_budget_cap"
    return "skip", "full_decision_budget_cap"

DEFAULT_OOM_SCORE_ADJ_PATH = Path("/proc/self/oom_score_adj")
DEFAULT_WORKER_OOM_SCORE_ADJ = 1000
PROTECTED_ARTIFACT_NAMES: Tuple[str, ...] = (
    "manifest.json",
    "telemetry.json",
    "metrics.json",
)

DEFAULT_TOTAL_BUDGET_USD = 1550.0
DEFAULT_BUDGET_RESERVE_USD = 20.0
DEFAULT_CPU_VM_HOURLY_USD = 0.58
DEFAULT_GPU_VM_HOURLY_USD = 1.10
DEFAULT_MAX_CONSECUTIVE_ROLLBACKS = 3

# Frozen Arm D patterns that frontier VGS must NEVER silently target once pi_k advances.
FROZEN_ARM_D_MARKERS: Tuple[str, ...] = (
    "cf_trade_plus_sci_safe_c6",
    "arm_d",
    "armd_frozen",
)


@dataclasses.dataclass(frozen=True)
class VMNode:
    """Provisioned GCP VM specification with physical-core zero-SMT cap."""

    name: str
    zone: str
    vcpus: int = 128
    threads_per_core: int = 2
    hourly_usd: float = DEFAULT_CPU_VM_HOURLY_USD
    kind: str = "cpu"  # "cpu" | "gpu"
    machine_type: str = ""
    is_burst: bool = False

    @property
    def physical_cores(self) -> int:
        return compute_physical_worker_cap(self.vcpus, threads_per_core=self.threads_per_core)


# All 44 provisioned Spot CPU VMs (4,224 vCPUs / 2,142 physical cores across 11 US+Canada regions).
# Quota-compatible non-colliding regional VMs come FIRST; the 5 overbooked regional duplicate slots
# (civ5-rl-big-c3, civ5-rl-exp2, civ5-rl-exp4, civ5-rl-big-w4, civ5-rl-n2-c1a) sit at the tail so
# `--cpu-vms 24` never wastes slots on guaranteed QUOTA_EXCEEDED failures until 512-vCPU quotas clear.
DEFAULT_CPU_FLEET: Tuple[VMNode, ...] = (
    VMNode("civ5-rl-train-1", "us-central1-a", vcpus=128, threads_per_core=2, hourly_usd=0.58, machine_type="n2d-highcpu-128"),
    VMNode("civ5-rl-big-w2", "us-west2-a", vcpus=128, threads_per_core=2, hourly_usd=0.58, machine_type="n2d-highcpu-128"),
    VMNode("civ5-rl-big-e5", "us-east5-a", vcpus=128, threads_per_core=2, hourly_usd=0.58, machine_type="n2d-highcpu-128"),
    VMNode("civ5-rl-big-s1", "us-south1-a", vcpus=128, threads_per_core=2, hourly_usd=0.58, machine_type="n2d-highcpu-128"),
    VMNode("civ5-rl-big-e2", "us-east1-d", vcpus=128, threads_per_core=2, hourly_usd=0.58, machine_type="n2d-highcpu-128"),
    VMNode("civ5-rl-big-e4c", "us-east4-c", vcpus=128, threads_per_core=2, hourly_usd=0.58, machine_type="n2d-highcpu-128"),
    VMNode("civ5-rl-big-w4c", "us-west4-c", vcpus=128, threads_per_core=2, hourly_usd=0.58, machine_type="n2d-highcpu-128"),
    VMNode("civ5-rl-na1-n2d", "northamerica-northeast1-b", vcpus=128, threads_per_core=2, hourly_usd=0.58, machine_type="n2d-highcpu-128"),
    VMNode("civ5-rl-exp3", "us-central1-b", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2-highcpu-96"),
    VMNode("civ5-rl-big-c1", "us-central1-c", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2-highcpu-96"),
    VMNode("civ5-rl-big-e1", "us-east1-c", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2-highcpu-96"),
    VMNode("civ5-rl-big-e4", "us-east4-b", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2-highcpu-96"),
    VMNode("civ5-rl-big-w4n", "us-west4-b", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2-highcpu-96"),
    VMNode("civ5-rl-big-e5n", "us-east5-b", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2-highcpu-96"),
    VMNode("civ5-rl-big-s1n", "us-south1-b", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2-highcpu-96"),
    VMNode("civ5-rl-n2-e1d", "us-east1-d", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2-highcpu-96"),
    VMNode("civ5-rl-n2-e4a", "us-east4-a", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2-highcpu-96"),
    VMNode("civ5-rl-n2-w1b", "us-west1-b", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2-highcpu-96"),
    VMNode("civ5-rl-n2-w2b", "us-west2-b", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2-highcpu-96"),
    VMNode("civ5-rl-n2-w3a", "us-west3-a", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2-highcpu-96"),
    VMNode("civ5-rl-na1-n2a", "northamerica-northeast1-a", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2-highcpu-96"),
    VMNode("civ5-rl-na1-n2b", "northamerica-northeast1-b", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2-highcpu-96"),
    VMNode("civ5-rl-na2-n2", "northamerica-northeast2-c", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2-highcpu-96"),
    VMNode("civ5-rl-n2-e5c", "us-east5-c", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2-highcpu-96"),
    VMNode("civ5-rl-n2-s1c", "us-south1-a", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2-highcpu-96"),
    VMNode("civ5-rl-n2-w4c", "us-west4-c", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2-highcpu-96"),
    VMNode("civ5-rl-n2d-w1b", "us-west1-b", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2d-highcpu-96"),
    VMNode("civ5-rl-n2d-w3a", "us-west3-a", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2d-highcpu-96"),
    VMNode("civ5-rl-t2d-w1b", "us-west1-b", vcpus=60, threads_per_core=1, hourly_usd=0.36, machine_type="t2d-standard-60"),
    VMNode("civ5-rl-n2d-e5a", "us-east5-a", vcpus=64, threads_per_core=2, hourly_usd=0.29, machine_type="n2d-highcpu-64"),
    VMNode("civ5-rl-n2d-s1a", "us-south1-a", vcpus=64, threads_per_core=2, hourly_usd=0.29, machine_type="n2d-highcpu-64"),
    VMNode("civ5-rl-c2-c1a", "us-central1-a", vcpus=60, threads_per_core=2, hourly_usd=0.36, machine_type="c2-standard-60"),
    VMNode("civ5-rl-c2-e1b", "us-east1-b", vcpus=60, threads_per_core=2, hourly_usd=0.36, machine_type="c2-standard-60"),
    VMNode("civ5-rl-c2-e4a", "us-east4-a", vcpus=60, threads_per_core=2, hourly_usd=0.36, machine_type="c2-standard-60"),
    VMNode("civ5-rl-c2-e5a", "us-east5-b", vcpus=60, threads_per_core=2, hourly_usd=0.36, machine_type="c2-standard-60"),
    VMNode("civ5-rl-c2-w2a", "us-west2-a", vcpus=60, threads_per_core=2, hourly_usd=0.36, machine_type="c2-standard-60"),
    VMNode("civ5-rl-na1-c2", "northamerica-northeast1-a", vcpus=60, threads_per_core=2, hourly_usd=0.36, machine_type="c2-standard-60"),
    VMNode("civ5-rl-c2d-c1a", "us-central1-a", vcpus=56, threads_per_core=2, hourly_usd=0.34, machine_type="c2d-highcpu-56"),
    VMNode("civ5-rl-c2d-e4a", "us-east4-a", vcpus=56, threads_per_core=2, hourly_usd=0.34, machine_type="c2d-highcpu-56"),
    # Tail overflow duplicates (overbooked under 256-vCPU per-region N2D/N2 quotas; available once 512 quotas clear)
    VMNode("civ5-rl-big-c3", "us-central1-f", vcpus=128, threads_per_core=2, hourly_usd=0.58, machine_type="n2d-highcpu-128"),
    VMNode("civ5-rl-exp2", "us-east1-b", vcpus=128, threads_per_core=2, hourly_usd=0.58, machine_type="n2d-highcpu-128"),
    VMNode("civ5-rl-exp4", "us-east4-a", vcpus=128, threads_per_core=2, hourly_usd=0.58, machine_type="n2d-highcpu-128"),
    VMNode("civ5-rl-big-w4", "us-west4-a", vcpus=128, threads_per_core=2, hourly_usd=0.58, machine_type="n2d-highcpu-128"),
    VMNode("civ5-rl-n2-c1a", "us-central1-a", vcpus=96, threads_per_core=2, hourly_usd=0.44, machine_type="n2-highcpu-96"),
)

DEFAULT_GPU_VMS: Dict[str, VMNode] = {
    "civ5-rl-learner": VMNode(
        "civ5-rl-learner",
        "us-central1-a",
        vcpus=12,
        threads_per_core=2,
        hourly_usd=1.10,
        kind="gpu",
        machine_type="a2-highgpu-1g",
    ),
    "civ5-rl-learner-e1": VMNode(
        "civ5-rl-learner-e1",
        "us-central1-b",
        vcpus=12,
        threads_per_core=2,
        hourly_usd=1.10,
        kind="gpu",
        machine_type="a2-highgpu-1g",
    ),
    "civ5-rl-learner-2": VMNode(
        "civ5-rl-learner-2",
        "us-central1-b",
        vcpus=12,
        threads_per_core=2,
        hourly_usd=1.10,
        kind="gpu",
        machine_type="a2-highgpu-1g",
    ),
    "civ5-rl-learner-3": VMNode(
        "civ5-rl-learner-3",
        "us-central1-c",
        vcpus=12,
        threads_per_core=2,
        hourly_usd=1.10,
        kind="gpu",
        machine_type="a2-highgpu-1g",
    ),
    "civ5-rl-learner-4": VMNode(
        "civ5-rl-learner-4",
        "us-central1-b",
        vcpus=12,
        threads_per_core=2,
        hourly_usd=1.10,
        kind="gpu",
        machine_type="a2-highgpu-1g",
    ),
    "civ5-rl-gpu-v2": VMNode(
        "civ5-rl-gpu-v2",
        "us-central1-b",
        vcpus=16,
        threads_per_core=2,
        hourly_usd=0.35,
        kind="gpu",
        machine_type="g2-standard-16",
    ),
}

CPU_FLEET_BY_NAME: Dict[str, VMNode] = {vm.name: vm for vm in DEFAULT_CPU_FLEET}
DEFAULT_FULL_CPU_VMS: str = str(len(DEFAULT_CPU_FLEET))
DEFAULT_GAMES_PER_VM: int = 48


# ============================================================================
# Atomic File Utilities & Signal Teardown Guard
# ============================================================================

def utc_now_iso() -> str:
    return (
        datetime.datetime.now(datetime.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def sha256_file_full(path: Path) -> str:
    if not path or not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_file_short(path: Path) -> str:
    full = sha256_file_full(path)
    return full[:16] if full else ""


def resolve_engine_profile(engine_profile: Optional[str] = None, binary: str = "") -> str:
    """Resolve `v24` vs `v25` engine profile explicitly or auto-detect from `--binary` path."""
    raw = str(engine_profile or "").strip().lower()
    if raw in VALID_ENGINE_PROFILES:
        return raw
    if raw and raw != "auto":
        raise ValueError(
            f"Invalid engine_profile {engine_profile!r}; expected one of {VALID_ENGINE_PROFILES}"
        )
    bname = Path(str(binary or "")).name.lower()
    if "v26_varlen" in bname or "v26" in bname or "varlen" in bname:
        return "v26_varlen"
    if "v25_3" in bname or "v25.3" in bname:
        return "v25_3"
    if "v25_2" in bname or "v25.2" in bname:
        return "v25_2"
    if "v24" in bname:
        return "v24"
    return DEFAULT_ENGINE_PROFILE


def validate_remote_binary_path(binary: str) -> str:
    """Reject volatile `/dev/shm` binary paths and normalize remote target paths into persistent `PERSISTENT_BIN_DIR`.

    Prevents `Permission denied` on Spot VMs where `/home/guido/civ` is owned by `root:root 755`,
    while keeping `resolve_local_binary_path()` reading the controller's local binary from `REPO_ROOT/runs/bin/<name>`.
    """
    raw = str(binary or DEFAULT_BINARY).strip()
    if not raw:
        return DEFAULT_BINARY
    norm = os.path.normpath(raw)
    if raw == "/dev/shm" or raw.startswith("/dev/shm/") or norm == "/dev/shm" or norm.startswith("/dev/shm/"):
        raise ValueError(
            f"Refusing volatile /dev/shm binary path {raw!r}; stage binaries under persistent {PERSISTENT_BIN_DIR}/"
        )
    persistent_prefix = PERSISTENT_BIN_DIR.rstrip("/") + "/"
    if norm.startswith(persistent_prefix):
        return norm
    # Preserve existing local temp-dir binaries used by local test harnesses
    tmp_roots = (
        "/tmp/",
        "/private/tmp/",
        "/var/folders/",
        "/private/var/folders/",
        os.path.normpath(tempfile.gettempdir()).rstrip("/") + "/",
    )
    repo_runs_bin = os.path.normpath(str(REPO_ROOT / "runs" / "bin")).rstrip("/") + "/"
    is_repo_or_home_civ = (
        norm.startswith("/home/guido/civ/")
        or norm.startswith("runs/bin/")
        or raw.startswith("runs/bin/")
        or norm.startswith(repo_runs_bin)
    )
    if not is_repo_or_home_civ and any(norm.startswith(tr) for tr in tmp_roots) and Path(norm).is_file():
        return raw
    bname = Path(norm).name
    if not bname:
        return DEFAULT_BINARY
    return f"{PERSISTENT_BIN_DIR.rstrip('/')}/{bname}"


def _detect_binary_profile_tag(binary: str) -> Optional[str]:
    """Return the engine profile explicitly encoded in `binary`'s filename, or None if generic."""
    bname = Path(str(binary or "")).name.lower()
    if not bname:
        return None
    if "v26_varlen" in bname or "v26" in bname or "varlen" in bname:
        return "v26_varlen"
    if "v25_3" in bname or "v25.3" in bname:
        return "v25_3"
    if "v25_2" in bname or "v25.2" in bname:
        return "v25_2"
    if "v25" in bname:
        return "v25"
    if "v24" in bname:
        return "v24"
    return None


def resolve_keep_probs(
    engine_profile: str,
    unit_keep_prob: Optional[float] = None,
    micro_keep_prob: Optional[float] = None,
) -> Tuple[float, float]:
    """Resolve effective `(unit_keep_prob, micro_keep_prob)` for `engine_profile`."""
    prof = str(engine_profile or "").strip().lower()
    is_r6 = prof in ("v26_space_conv_r6", "v26_space_conv_r6_v18", "v26_plan_macro_r6")
    default_u = R6_DEFAULT_UNIT_KEEP_PROB if is_r6 else DEFAULT_LEGACY_UNIT_KEEP_PROB
    default_m = R6_DEFAULT_MICRO_KEEP_PROB if is_r6 else DEFAULT_LEGACY_MICRO_KEEP_PROB
    eff_u = default_u if unit_keep_prob is None else float(unit_keep_prob)
    eff_m = default_m if micro_keep_prob is None else float(micro_keep_prob)
    return max(0.0, min(1.0, eff_u)), max(0.0, min(1.0, eff_m))


def resolve_pooled_archipelago_wr(
    *,
    prince_arch_n: Optional[int],
    prince_arch_wr: Optional[float],
    all_arch_n: Optional[int],
    all_arch_wr: Optional[float],
    require_prince_only: bool,
) -> Tuple[Optional[float], Optional[int]]:
    """Resolve pooled Archipelago WR without Simpson's paradox across difficulty mixes (Bug #39).

    When the lineage tracks Prince-only Archipelago baselines (`require_prince_only=True`) and a
    batch happens to contain 0 Prince Archipelago games (`prince_arch_n == 0`), return `(None, 0)`
    instead of falling back to King/Emperor Archipelago (which has ~2% WR vs ~37% Prince WR and
    falsely tripped `archipelago_wr_ratio` rollbacks on Wave 13b_v5 Iter 3!).
    """
    if prince_arch_n is not None and int(prince_arch_n) > 0:
        return prince_arch_wr, int(prince_arch_n)
    if require_prince_only:
        return None, 0
    return all_arch_wr, all_arch_n


def _accumulate_stale_by_turn(
    bucket: Dict[str, int],
    cmeta: Mapping[str, Any],
    *,
    full_only: bool = False,
) -> None:
    """Attribute stale-dropped chunk games into `t_lt_150`, `t_150_249`, `t_ge_250` turn buckets."""
    if full_only:
        fgbt = cmeta.get("full_games_by_turn")
        if isinstance(fgbt, Mapping) and any(k in fgbt for k in ("t_lt_150", "t_150_249", "t_ge_250")):
            for bk in ("t_lt_150", "t_150_249", "t_ge_250"):
                bucket[bk] = int(bucket.get(bk, 0)) + max(0, int(fgbt.get(bk, 0) or 0))
            return
        # Legacy chunk without `full_games_by_turn`: only attribute to full-game bucket if 0 scenario games.
        if int(cmeta.get("scenario_games", 0) or 0) > 0 or int(cmeta.get("scenario_decisions", 0) or 0) > 0:
            return
    gbt = cmeta.get("games_by_turn")
    if isinstance(gbt, Mapping) and any(k in gbt for k in ("t_lt_150", "t_150_249", "t_ge_250")):
        for bk in ("t_lt_150", "t_150_249", "t_ge_250"):
            bucket[bk] = int(bucket.get(bk, 0)) + max(0, int(gbt.get(bk, 0) or 0))
        return
    mt = cmeta.get("mean_end_turn", cmeta.get("end_turn"))
    n_g = max(1, int(cmeta.get("games_completed", cmeta.get("games", 1)) or 1))
    if mt is None:
        return
    try:
        t_val = float(mt)
    except (TypeError, ValueError):
        return
    if not math.isfinite(t_val):
        return
    if t_val < 150.0:
        bucket["t_lt_150"] = int(bucket.get("t_lt_150", 0)) + n_g
    elif t_val < 250.0:
        bucket["t_150_249"] = int(bucket.get("t_150_249", 0)) + n_g
    else:
        bucket["t_ge_250"] = int(bucket.get("t_ge_250", 0)) + n_g


def _pool_signal_health_telemetry(
    records: Sequence[Mapping[str, Any]],
    *,
    merge_meta: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Pool exact `subsystem_row_share`, `reward_component_means`, and `cap_loss_on_capture_turn_frac`."""
    sub_share: Dict[str, float] = {}
    if isinstance(merge_meta, Mapping) and isinstance(merge_meta.get("subsystem_row_share"), Mapping) and merge_meta["subsystem_row_share"]:
        sub_share = {str(k): float(v) for k, v in merge_meta["subsystem_row_share"].items()}
    else:
        sub_counts: Dict[str, int] = {}
        for rec in records:
            sc = rec.get("subsystem_counts")
            if isinstance(sc, Mapping):
                for sk, sv in sc.items():
                    iv = int(sv or 0)
                    if iv > 0:
                        sub_counts[str(sk)] = sub_counts.get(str(sk), 0) + iv
        tot_s = sum(sub_counts.values())
        if tot_s > 0:
            sub_share = {k: round(float(v) / float(tot_s), 6) for k, v in sorted(sub_counts.items())}

    rc_keys = ("win_bonus", "shaping_total", "cap_loss_event", "space_shaping")
    rc_sums: Dict[str, float] = {k: 0.0 for k in rc_keys}
    rc_n = 0
    for rec in records:
        r_n = int(rec.get("reward_component_n", 0) or 0)
        r_s = rec.get("reward_component_sums")
        if r_n > 0 and isinstance(r_s, Mapping):
            rc_n += r_n
            for k in rc_keys:
                rc_sums[k] += float(r_s.get(k, 0.0) or 0.0)
        elif isinstance(rec.get("reward_component_means"), Mapping) and rec["reward_component_means"]:
            w_n = max(1, int(rec.get("games_completed", rec.get("games", 1)) or 1))
            rc_n += w_n
            for k in rc_keys:
                rc_sums[k] += float(rec["reward_component_means"].get(k, 0.0) or 0.0) * float(w_n)
    rc_means: Dict[str, float] = (
        {k: round(rc_sums[k] / float(rc_n), 6) for k in rc_keys}
        if rc_n > 0
        else {}
    )

    cap_hits = 0
    cap_n = 0
    for rec in records:
        if rec.get("cap_loss_games") is not None and rec.get("cap_loss_on_capture_turn_hits") is not None:
            cap_n += max(0, int(rec.get("cap_loss_games", 0) or 0))
            cap_hits += max(0, int(rec.get("cap_loss_on_capture_turn_hits", 0) or 0))
    cap_frac: Optional[float] = round(float(cap_hits) / float(cap_n), 6) if cap_n > 0 else None
    if cap_frac is None:
        # Fallback if chunks only carried per-chunk fraction
        fracs = [
            float(rec["cap_loss_on_capture_turn_frac"])
            for rec in records
            if rec.get("cap_loss_on_capture_turn_frac") is not None
        ]
        if fracs:
            cap_frac = round(sum(fracs) / float(len(fracs)), 6)

    games_by_turn: Dict[str, int] = {"t_lt_150": 0, "t_150_249": 0, "t_ge_250": 0}
    has_gbt = False
    full_games_by_turn: Dict[str, int] = {"t_lt_150": 0, "t_150_249": 0, "t_ge_250": 0}
    has_fgbt = False
    for rec in records:
        gbt = rec.get("games_by_turn")
        if isinstance(gbt, Mapping) and any(k in gbt for k in ("t_lt_150", "t_150_249", "t_ge_250")):
            has_gbt = True
            for bk in ("t_lt_150", "t_150_249", "t_ge_250"):
                games_by_turn[bk] += max(0, int(gbt.get(bk, 0) or 0))
        fgbt = rec.get("full_games_by_turn")
        if isinstance(fgbt, Mapping) and any(k in fgbt for k in ("t_lt_150", "t_150_249", "t_ge_250")):
            has_fgbt = True
            for bk in ("t_lt_150", "t_150_249", "t_ge_250"):
                full_games_by_turn[bk] += max(0, int(fgbt.get(bk, 0) or 0))
        elif (
            isinstance(gbt, Mapping)
            and any(k in gbt for k in ("t_lt_150", "t_150_249", "t_ge_250"))
            and int(rec.get("scenario_games", 0) or 0) == 0
            and int(rec.get("scenario_decisions", 0) or 0) == 0
        ):
            has_fgbt = True
            for bk in ("t_lt_150", "t_150_249", "t_ge_250"):
                full_games_by_turn[bk] += max(0, int(gbt.get(bk, 0) or 0))

    has_uo_tot = False
    has_uo_war = False
    has_uo_peace = False
    uo_elig_tot = 0
    uo_ret_tot = 0
    uo_war_elig = 0
    uo_war_ret = 0
    uo_peace_elig = 0
    uo_peace_ret = 0
    for rec in records:
        if rec.get("unit_orders_eligible_total") is not None and rec.get("unit_orders_retained_total") is not None:
            has_uo_tot = True
            uo_elig_tot += max(0, int(rec.get("unit_orders_eligible_total", 0) or 0))
            uo_ret_tot += max(0, int(rec.get("unit_orders_retained_total", 0) or 0))
        if rec.get("unit_orders_war_eligible") is not None and rec.get("unit_orders_war_retained") is not None:
            has_uo_war = True
            uo_war_elig += max(0, int(rec.get("unit_orders_war_eligible", 0) or 0))
            uo_war_ret += max(0, int(rec.get("unit_orders_war_retained", 0) or 0))
        if rec.get("unit_orders_peace_eligible") is not None and rec.get("unit_orders_peace_retained") is not None:
            has_uo_peace = True
            uo_peace_elig += max(0, int(rec.get("unit_orders_peace_eligible", 0) or 0))
            uo_peace_ret += max(0, int(rec.get("unit_orders_peace_retained", 0) or 0))

    uo_ret_rate: Optional[float] = (
        round(float(uo_ret_tot) / float(uo_elig_tot), 6) if uo_elig_tot > 0 else None
    )
    uo_war_ret_rate: Optional[float] = (
        round(float(uo_war_ret) / float(uo_war_elig), 6) if uo_war_elig > 0 else None
    )
    uo_peace_ret_rate: Optional[float] = (
        round(float(uo_peace_ret) / float(uo_peace_elig), 6) if uo_peace_elig > 0 else None
    )

    return {
        "subsystem_row_share": sub_share,
        "reward_component_means": rc_means,
        "cap_loss_on_capture_turn_frac": cap_frac,
        "cap_loss_games": cap_n if cap_n > 0 else None,
        "cap_loss_on_capture_turn_hits": cap_hits if cap_n > 0 else None,
        "games_by_turn": games_by_turn if has_gbt else None,
        "full_games_by_turn": full_games_by_turn if has_fgbt else None,
        "unit_orders_eligible_total": uo_elig_tot if has_uo_tot else None,
        "unit_orders_retained_total": uo_ret_tot if has_uo_tot else None,
        "unit_orders_war_eligible": uo_war_elig if has_uo_war else None,
        "unit_orders_war_retained": uo_war_ret if has_uo_war else None,
        "unit_orders_peace_eligible": uo_peace_elig if has_uo_peace else None,
        "unit_orders_peace_retained": uo_peace_ret if has_uo_peace else None,
        "unit_order_retention_rate": uo_ret_rate,
        "unit_order_war_retention_rate": uo_war_ret_rate,
        "unit_order_peace_retention_rate": uo_peace_ret_rate,
    }


def resolve_local_binary_path(
    binary: str,
    engine_profile: str = DEFAULT_ENGINE_PROFILE,
    *,
    required: bool = True,
) -> Optional[Path]:
    """Locate the verified local C++ binary corresponding to `binary` / `engine_profile`.

    Fail-closed: NEVER falls back to another profile's binary (e.g. NEVER returns `v25` bytes
    when `v25_2` is requested) and raises `FileNotFoundError` when `required=True` and the
    requested profile's local binary is missing.
    """
    prof = resolve_engine_profile(engine_profile, binary=binary)
    bin_tag = _detect_binary_profile_tag(binary)
    if (
        bin_tag is not None
        and bin_tag != prof
        and not (bin_tag == "v26_varlen" and prof in ("v26_space_conv", "v26_space_conv_r5", "v26_space_conv_r6", "v26_space_conv_r6_v18", "v26_plan_macro_r6"))
    ):
        raise ValueError(
            f"Refusing mismatched binary {binary!r} (detected profile={bin_tag!r}) "
            f"for requested engine_profile={prof!r}"
        )

    candidates: List[Path] = []
    if binary:
        p = Path(binary)
        candidates.append(p)
        candidates.append(REPO_ROOT / "runs" / "bin" / p.name)
    prof_local = Path(ENGINE_PROFILES[prof]["local_binary"])
    candidates.append(prof_local)
    for cand in candidates:
        if cand.is_file():
            return cand
    if required:
        raise FileNotFoundError(
            f"Requested local C++ engine binary for profile={prof!r} not found "
            f"(expected {prof_local}; binary={binary!r}); refusing to fall back to another engine profile."
        )
    return None


def build_engine_actor_env(
    engine_profile: str = DEFAULT_ENGINE_PROFILE,
    *,
    db_path: str = DEFAULT_DB,
    lua_path: str = DEFAULT_LUA,
) -> Dict[str, str]:
    """Build exact required v24/v25 runtime env vars for all remote CPU actor invocations."""
    prof = resolve_engine_profile(engine_profile)
    env: Dict[str, str] = dict(ENGINE_PROFILES[prof]["env"])
    env.update(
        {
            "CIV5_FC_DB": str(db_path),
            "CIV5_FC_LUA": str(lua_path),
            "CIV5_FC_FEAT_SCHEMA": "2",
            "CIV5_FC_RECORD_SEAT0_ONLY": "1",
            "CIV5_FC_STRICT_AUDIT": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
    )
    return env


def mimalloc_shell_prefix() -> str:
    """Conditional remote shell snippet enabling `LD_PRELOAD` for `libmimalloc` when installed."""
    so = shlex.quote(MIMALLOC_SO_PATH)
    return (
        f"if [ -f {so} ]; then "
        f"export LD_PRELOAD={so} MIMALLOC_ALLOW_LARGE_OS_PAGES=1 MIMALLOC_PURGE_DELAY=-1; "
        f"fi"
    )


def _pad_rel_packed_2bit_batch(rel_packed: Any, l_src: int, l_dst: int) -> Any:
    """Vectorized repack of `(N, ceil(l_src^2/4))` 2-bit relation matrix to `(N, ceil(l_dst^2/4))` (pad code=3)."""
    import numpy as np

    p = np.asarray(rel_packed, dtype=np.uint8)
    if l_src == l_dst or p.shape[0] == 0:
        return p
    n = int(p.shape[0])
    n_src_flat = l_src * l_src
    unpacked = np.empty((n, int(p.shape[1]) * 4), dtype=np.uint8)
    unpacked[:, 0::4] = p & 0x03
    unpacked[:, 1::4] = (p >> 2) & 0x03
    unpacked[:, 2::4] = (p >> 4) & 0x03
    unpacked[:, 3::4] = (p >> 6) & 0x03
    mat_src = unpacked[:, :n_src_flat].reshape(n, l_src, l_src)
    mat_dst = np.full((n, l_dst, l_dst), 3, dtype=np.uint8)
    mat_dst[:, :l_src, :l_src] = mat_src
    flat_dst = mat_dst.reshape(n, -1)
    n_dst_bytes = (int(flat_dst.shape[1]) + 3) // 4
    pad_rem = n_dst_bytes * 4 - int(flat_dst.shape[1])
    if pad_rem > 0:
        flat_dst = np.concatenate(
            [flat_dst, np.full((n, pad_rem), 3, dtype=np.uint8)],
            axis=1,
        )
    flat_dst = flat_dst.reshape(n, n_dst_bytes, 4)
    return (
        (flat_dst[:, :, 0] & 0x03)
        | ((flat_dst[:, :, 1] & 0x03) << 2)
        | ((flat_dst[:, :, 2] & 0x03) << 4)
        | ((flat_dst[:, :, 3] & 0x03) << 6)
    ).astype(np.uint8)


@contextlib.contextmanager
def _npz_merge_file_lock(lock_path: Optional[Union[str, Path]]) -> Iterator[None]:
    """Serialize heavy in-RAM `batch.npz` merges across parallel arms via `fcntl.flock`."""
    if not lock_path:
        yield
        return
    lp = Path(lock_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    with lp.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass


def _inspect_npz_headers(path: Path) -> Dict[str, Tuple[Tuple[int, ...], Any]]:
    """Read `(shape, dtype)` for every `.npy` entry in an `.npz` archive with ~0 array RAM."""
    from numpy.lib import format as npfmt

    out: Dict[str, Tuple[Tuple[int, ...], Any]] = {}
    with zipfile.ZipFile(path, "r") as zf:
        for name in zf.namelist():
            if not name.endswith(".npy"):
                continue
            key = name[:-4]
            with zf.open(name, "r") as fh:
                ver = npfmt.read_magic(fh)
                if ver == (1, 0):
                    shape, _fortran, dtype = npfmt.read_array_header_1_0(fh)
                elif ver == (2, 0):
                    shape, _fortran, dtype = npfmt.read_array_header_2_0(fh)
                else:
                    shape, _fortran, dtype = npfmt._read_array_header(fh, ver)
                out[key] = (tuple(int(d) for d in shape), dtype)
    return out


def merge_and_validate_npz_shards(
    shard_paths: Sequence[Path],
    out_path: Path,
    *,
    observed_cp_leak: int = 0,
    target_k: int = 64,
    max_decisions: int = 0,
    max_diff_row_shares: Optional[Mapping[int, float]] = None,
    min_diff_row_shares: Optional[Mapping[int, float]] = None,
    max_scenario_row_share: Optional[float] = None,
    merge_lock_path: Optional[Union[str, Path]] = None,
    override_arrays: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Bounded-RAM streaming merge of per-VM `.npz` shards validating zero NaN/Inf, disjoint IDs, and `cp_leak == 0`.

    Pass 1 scans `.npy` headers (0 array RAM) to determine exact retained row slices per shard up to
    `max_decisions` and computes `target_l` ONLY across the retained shards.
    Pass 2 streams key-by-key into the output `.npz` archive, preallocating only ONE bounded key
    array (`<= max_decisions`) at a time and closing each shard immediately (`with np.load(...) as z:` + `del`)
    so peak controller RAM stays well under 4 GiB even for `L=192`.
    """
    import numpy as np  # lazy import preserves pure-stdlib top-level module
    from numpy.lib import format as npfmt

    if int(observed_cp_leak) != 0:
        raise ValueError(f"Refusing to merge RL batch with non-zero cp_leak={observed_cp_leak}")

    cand_pad_keys = {"cand_feat", "cand_verb", "cand_ptr", "cand_rel_qr", "cand_mask"}
    world_pad_keys = {"world_feat", "world_type", "world_mask", "world_hex_qr"}

    with _npz_merge_file_lock(merge_lock_path):
        # Pass 1: Lightweight header scan (zero large array allocations)
        scanned: List[Tuple[Path, int, int, Dict[str, Tuple[Tuple[int, ...], Any]]]] = []
        keys: Optional[List[str]] = None
        for sp in shard_paths:
            p = Path(sp)
            if not p.is_file():
                continue
            hdrs = _inspect_npz_headers(p)
            if not hdrs:
                continue
            first_shape = next(iter(hdrs.values()))[0]
            n_rows = int(first_shape[0]) if first_shape else 0
            if n_rows <= 0:
                continue
            cur_keys = sorted(hdrs.keys())
            if keys is None:
                keys = cur_keys
            elif cur_keys != keys:
                raise ValueError(
                    f"Shard {len(scanned)} key mismatch: missing={sorted(set(keys) - set(cur_keys))} "
                    f"extra={sorted(set(cur_keys) - set(keys))}"
                )
            l_s = 0
            for wk in ("world_feat", "world_mask", "world_type", "world_hex_qr"):
                if wk in hdrs and len(hdrs[wk][0]) >= 2:
                    l_s = int(hdrs[wk][0][1])
                    break
            if l_s == 0 and "world_rel_packed" in hdrs and len(hdrs["world_rel_packed"][0]) == 2:
                l_s = int(round(math.sqrt(int(hdrs["world_rel_packed"][0][1]) * 4)))
            scanned.append((p, n_rows, l_s, hdrs))

        if not scanned or not keys:
            raise ValueError("No non-empty shard .npz files available to merge")

        total_input_rows = sum(item[1] for item in scanned)
        cap = max(0, int(max_decisions or 0))
        decisions_capped_from: Optional[int] = total_input_rows if (cap > 0 and total_input_rows > cap) else None

        # Plan exact retained row slice(s) per shard up to `cap`, cutting strictly on COMPLETE EPISODE
        # BOUNDARIES (never splitting an episode mid-trajectory or forging `done[-1] = True` on an alive turn!).
        # When `max_diff_row_shares` is given (e.g. `{0: 0.33}` under `king_push`), filter ONLY by static
        # Turn-0 `diff_id` across complete episodes (100% strictly causal; zero outcome/length conditioning)
        # so fast/long Prince Archipelago episodes never crowd out King/Emperor PPO rows (Bug #18).
        norm_diff_caps: Dict[int, float] = {}
        if max_diff_row_shares:
            for dk, dv in max_diff_row_shares.items():
                try:
                    fv = float(dv)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fv) and 0.0 <= fv < 1.0:
                    norm_diff_caps[int(dk)] = fv
        norm_diff_floors: Dict[int, float] = {}
        if min_diff_row_shares:
            for dk, dv in min_diff_row_shares.items():
                try:
                    fv = float(dv)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fv) and 0.0 < fv < 1.0:
                    cap_v = norm_diff_caps.get(int(dk))
                    norm_diff_floors[int(dk)] = min(fv, cap_v) if cap_v is not None else fv

        norm_scen_cap: Optional[float] = None
        if max_scenario_row_share is not None:
            try:
                _sv = float(max_scenario_row_share)
                if math.isfinite(_sv) and 0.0 < _sv < 1.0:
                    norm_scen_cap = _sv
            except (TypeError, ValueError):
                pass

        retained_spans: List[Tuple[Path, List[Tuple[int, int]], int, int, Dict[str, Tuple[Tuple[int, ...], Any]]]] = []
        episode_boundary_cut = False
        single_episode_exceeded_cap = False
        diff_quota_applied = False
        scenario_quota_applied = False
        merged_scenario_rows = 0
        merged_scenario_eps = 0
        merged_full_eps = 0

        if (norm_diff_caps or norm_scen_cap is not None) and "episode_id" in keys and "diff_id" in keys:
            eff_cap = cap if cap > 0 else total_input_rows
            uncapped_full_eps: List[Tuple[int, int, int, int]] = []  # (shard_idx, start, end, diff_id)
            scen_eps: List[Tuple[int, int, int, int]] = []  # strictly causal turn[ep_start] > 0
            capped_eps_by_diff: Dict[int, List[Tuple[int, int, int, int]]] = {d: [] for d in norm_diff_caps}
            has_turn_col = "turn" in keys
            for s_idx, (p, shard_n, _l_s, _hdrs) in enumerate(scanned):
                with np.load(p, allow_pickle=False) as z:
                    ep_col = np.asarray(z["episode_id"])
                    diff_col = np.asarray(z["diff_id"])
                    turn_col = np.asarray(z["turn"]) if has_turn_col else None
                if shard_n <= 0:
                    continue
                ep_start = 0
                cur_ep = int(ep_col[0])
                for r_idx in range(1, shard_n + 1):
                    if r_idx == shard_n or int(ep_col[r_idx]) != cur_ep:
                        ep_d = int(diff_col[ep_start])
                        is_scen_ep = bool(turn_col is not None and int(turn_col[ep_start]) > 0)
                        rec = (s_idx, ep_start, r_idx, ep_d)
                        if norm_scen_cap is not None and is_scen_ep:
                            scen_eps.append(rec)
                        elif ep_d in norm_diff_caps:
                            capped_eps_by_diff[ep_d].append(rec)
                        else:
                            uncapped_full_eps.append(rec)
                        if r_idx < shard_n:
                            ep_start = r_idx
                            cur_ep = int(ep_col[r_idx])
                del ep_col, diff_col, turn_col

            if uncapped_full_eps or (norm_scen_cap is not None and scen_eps):
                diff_quota_applied = bool(norm_diff_caps)
                chosen_by_shard: Dict[int, List[Tuple[int, int]]] = {}
                # Strictly causal Turn-0 diff_id floor reservation: if a capped diff (e.g. Prince)
                # has a configured floor AND available episodes, reserve up to its floor rows first
                # so high-volume King/Emperor chunks never starve Prince down to 0%.
                floor_reserved_rows = 0
                floor_used_by_diff: Dict[int, int] = {}
                floor_taken_eps: Dict[int, set[Tuple[int, int, int]]] = {}
                for d_id, min_share in sorted(norm_diff_floors.items()):
                    if d_id not in capped_eps_by_diff or not capped_eps_by_diff[d_id]:
                        continue
                    floor_budget = int(math.floor(float(eff_cap) * min_share))
                    cap_budget = int(math.floor(float(eff_cap) * norm_diff_caps.get(d_id, 1.0)))
                    d_used = 0
                    taken_set: set[Tuple[int, int, int]] = set()
                    for s_idx, st, en, _d in capped_eps_by_diff[d_id]:
                        ep_len = en - st
                        if d_used > 0 and d_used + ep_len > cap_budget:
                            continue
                        if d_used == 0 and ep_len > max(floor_budget, cap_budget):
                            continue
                        chosen_by_shard.setdefault(s_idx, []).append((st, en))
                        taken_set.add((s_idx, st, en))
                        d_used += ep_len
                        merged_full_eps += 1
                        if d_used >= floor_budget:
                            break
                    floor_used_by_diff[d_id] = d_used
                    floor_taken_eps[d_id] = taken_set
                    floor_reserved_rows += d_used

                # Bug #33: Strictly causal scenario-bank quota (turn[ep_start] > 0) — reserve up to
                # `eff_cap * norm_scen_cap` for scenario episodes while leaving full-game capacity
                # guaranteed whenever full games are present (never 100% scenario or 0% scenario!).
                scen_rows_used = 0
                if norm_scen_cap is not None and scen_eps:
                    scenario_quota_applied = True
                    has_full_pool = bool(uncapped_full_eps or any(capped_eps_by_diff.values()))
                    scen_budget = (
                        int(math.floor(float(eff_cap) * norm_scen_cap))
                        if has_full_pool
                        else eff_cap
                    )
                    for s_idx, st, en, _d in scen_eps:
                        ep_len = en - st
                        if scen_rows_used > 0 and scen_rows_used + ep_len > scen_budget:
                            episode_boundary_cut = True
                            continue
                        if scen_rows_used == 0 and ep_len > scen_budget and has_full_pool:
                            continue
                        chosen_by_shard.setdefault(s_idx, []).append((st, en))
                        scen_rows_used += ep_len
                        merged_scenario_rows += ep_len
                        merged_scenario_eps += 1
                        if scen_rows_used >= scen_budget:
                            episode_boundary_cut = True
                            break

                uncapped_cap = max(1, eff_cap - floor_reserved_rows - scen_rows_used)
                uncapped_rows = 0
                for s_idx, st, en, _d in uncapped_full_eps:
                    ep_len = en - st
                    if uncapped_rows > 0 and uncapped_rows + ep_len > uncapped_cap:
                        episode_boundary_cut = True
                        continue
                    chosen_by_shard.setdefault(s_idx, []).append((st, en))
                    uncapped_rows += ep_len
                    merged_full_eps += 1
                    if uncapped_rows >= uncapped_cap:
                        if uncapped_rows + floor_reserved_rows + scen_rows_used > eff_cap:
                            single_episode_exceeded_cap = True
                        episode_boundary_cut = True
                        break

                selected_rows = uncapped_rows + floor_reserved_rows + scen_rows_used
                non_capped_rows = uncapped_rows + scen_rows_used
                for d_id, max_share in sorted(norm_diff_caps.items()):
                    if selected_rows >= eff_cap or max_share <= 0.0:
                        continue
                    max_by_ratio = int(math.floor(float(non_capped_rows) * max_share / max(1e-9, 1.0 - max_share)))
                    d_already = int(floor_used_by_diff.get(d_id, 0))
                    d_budget = min(max(0, max_by_ratio - d_already), max(0, eff_cap - selected_rows))
                    d_used = 0
                    taken_set = floor_taken_eps.get(d_id, set())
                    for s_idx, st, en, _d in capped_eps_by_diff.get(d_id, []):
                        if (s_idx, st, en) in taken_set:
                            continue
                        ep_len = en - st
                        if d_used + ep_len > d_budget:
                            episode_boundary_cut = True
                            continue
                        chosen_by_shard.setdefault(s_idx, []).append((st, en))
                        d_used += ep_len
                        selected_rows += ep_len
                        merged_full_eps += 1

                for s_idx, (p, shard_n, l_s, hdrs) in enumerate(scanned):
                    spans = chosen_by_shard.get(s_idx)
                    if not spans:
                        continue
                    spans.sort()
                    merged_spans: List[Tuple[int, int]] = []
                    for st, en in spans:
                        if merged_spans and merged_spans[-1][1] == st:
                            merged_spans[-1] = (merged_spans[-1][0], en)
                        else:
                            merged_spans.append((st, en))
                    keep_n = sum(en - st for st, en in merged_spans)
                    if keep_n > 0:
                        retained_spans.append((p, merged_spans, keep_n, shard_n, l_s, hdrs))

        if not retained_spans:
            remaining = cap if cap > 0 else total_input_rows
            accum_rows = 0
            for p, shard_n, l_s, hdrs in scanned:
                if remaining <= 0:
                    break
                if shard_n <= remaining:
                    retained_spans.append((p, [(0, shard_n)], shard_n, shard_n, l_s, hdrs))
                    remaining -= shard_n
                    accum_rows += shard_n
                    continue
                keep_n = remaining
                if "episode_id" in hdrs:
                    with np.load(p, allow_pickle=False) as z:
                        ep_col = np.asarray(z["episode_id"])
                        seed_col = np.asarray(z["seed"]) if "seed" in hdrs else None
                        diff_col = np.asarray(z["diff_id"]) if "diff_id" in hdrs else None
                    if keep_n > 0 and keep_n < shard_n:
                        split_ep = int(ep_col[keep_n - 1])
                        same_ep = int(ep_col[keep_n]) == split_ep
                        same_grp = (
                            seed_col is not None
                            and diff_col is not None
                            and int(seed_col[keep_n - 1]) == int(seed_col[keep_n])
                            and int(diff_col[keep_n - 1]) == int(diff_col[keep_n])
                        )
                        if same_ep or same_grp:
                            ep_start = keep_n - 1
                            if same_grp and seed_col is not None and diff_col is not None:
                                g_seed = int(seed_col[keep_n - 1])
                                g_diff = int(diff_col[keep_n - 1])
                                while ep_start > 0 and (
                                    int(ep_col[ep_start - 1]) == split_ep
                                    or (int(seed_col[ep_start - 1]) == g_seed and int(diff_col[ep_start - 1]) == g_diff)
                                ):
                                    ep_start -= 1
                            else:
                                while ep_start > 0 and int(ep_col[ep_start - 1]) == split_ep:
                                    ep_start -= 1
                            if ep_start > 0:
                                keep_n = ep_start
                                episode_boundary_cut = True
                            elif accum_rows > 0:
                                keep_n = 0
                                episode_boundary_cut = True
                            else:
                                # Single episode/group alone exceeds cap: retain complete episode cleanly (never fake done=True)
                                ep_end = keep_n
                                while ep_end < shard_n and int(ep_col[ep_end]) == split_ep:
                                    ep_end += 1
                                keep_n = ep_end
                                episode_boundary_cut = True
                                single_episode_exceeded_cap = True
                    del ep_col
                    if seed_col is not None:
                        del seed_col
                    if diff_col is not None:
                        del diff_col
                if keep_n > 0:
                    retained_spans.append((p, [(0, keep_n)], keep_n, shard_n, l_s, hdrs))
                    accum_rows += keep_n
                remaining -= keep_n
                # A subsequent shard may have a complete episode small enough to fit.

        n_total = sum(item[2] for item in retained_spans)
        target_l = max((item[4] for item in retained_spans), default=0)
        if cap > 0 and n_total < total_input_rows:
            decisions_capped_from = total_input_rows

        # Pre-validate strictly disjoint episode_id & decision_id across retained shards (tiny 1D int64 arrays)
        seen_ids: Dict[str, set[int]] = {
            id_key: set() for id_key in ("episode_id", "decision_id") if id_key in keys
        }
        truncated_last_episode = False
        if seen_ids:
            for idx_s, (p, spans, keep_n, shard_n, _l_s, _hdrs) in enumerate(retained_spans):
                with np.load(p, allow_pickle=False) as z:
                    for id_key, seen_set in seen_ids.items():
                        full_id = np.asarray(z[id_key])
                        parts = [full_id[st:en] for st, en in spans]
                        arr_id = parts[0] if len(parts) == 1 else np.concatenate(parts)
                        shard_ids = set(int(x) for x in np.unique(arr_id).tolist())
                        overlap = seen_set & shard_ids
                        if overlap:
                            sample = sorted(overlap)[:5]
                            raise ValueError(
                                f"Overlapping {id_key} across shards at shard {idx_s}: {len(overlap)} collisions (e.g. {sample})"
                            )
                        seen_set.update(shard_ids)
                        del full_id, parts, arr_id
                    if keep_n < shard_n and "episode_id" in z.files:
                        ep_col = z["episode_id"]
                        for st, en in spans:
                            if st > 0 and int(ep_col[st - 1]) == int(ep_col[st]):
                                truncated_last_episode = True
                            if en < shard_n and int(ep_col[en - 1]) == int(ep_col[en]):
                                truncated_last_episode = True
                        del ep_col

        n_episodes = len(seen_ids["episode_id"]) if "episode_id" in seen_ids else 0
        subsystem_row_share: Dict[str, float] = {}
        diff_row_share: Dict[str, float] = {}

        # Pass 2: Stream key-by-key into output ZIP (.npz) with only ONE bounded key array in RAM at a time
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_npz = out_p.with_name(f".{out_p.stem}.{os.getpid()}.tmp.npz")
        try:
            override_map = dict(override_arrays or {})
            written_keys = set()
            with zipfile.ZipFile(
                tmp_npz, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
            ) as zf:
                for k in keys:
                    if k in override_map:
                        out_arr = np.asarray(override_map[k])
                        if out_arr.shape[0] != n_total:
                            raise ValueError(
                                f"Override array {k!r} length {out_arr.shape[0]} != merged rows {n_total}"
                            )
                        if np.issubdtype(out_arr.dtype, np.floating) and not np.all(np.isfinite(out_arr)):
                            raise ValueError(f"Non-finite (NaN/Inf) values detected in override array {k!r}")
                        with zf.open(f"{k}.npy", "w", force_zip64=True) as entry:
                            npfmt.write_array(entry, out_arr, allow_pickle=False)
                        written_keys.add(k)
                        del out_arr
                        continue
                    first_shape, _ = retained_spans[0][5][k]
                    out_dtype = np.result_type(*[item[5][k][1] for item in retained_spans])
                    out_shape = list(first_shape)
                    out_shape[0] = n_total
                    if k in cand_pad_keys and len(out_shape) >= 2:
                        max_c = max(int(item[5][k][0][1]) for item in retained_spans)
                        out_shape[1] = max(int(target_k), max_c)
                    elif k in world_pad_keys and target_l > 0 and len(out_shape) >= 2:
                        max_w = max(int(item[5][k][0][1]) for item in retained_spans)
                        out_shape[1] = max(int(target_l), max_w)
                    elif k == "world_rel_packed" and target_l > 0 and len(out_shape) == 2:
                        out_shape[1] = (int(target_l) * int(target_l) + 3) // 4

                    if k in ("cand_ptr", "world_hex_qr"):
                        out_arr = np.full(tuple(out_shape), -1, dtype=out_dtype)
                    elif k == "world_rel_packed":
                        out_arr = np.full(tuple(out_shape), 0xFF, dtype=out_dtype)
                    else:
                        out_arr = np.zeros(tuple(out_shape), dtype=out_dtype)

                    row_off = 0
                    for p, spans, _keep_n, _shard_n, l_s, _hdrs in retained_spans:
                        with np.load(p, allow_pickle=False) as z:
                            src_full = z[k]
                            for st, en in spans:
                                arr = src_full[st:en]
                                row_end = row_off + (en - st)
                                if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
                                    raise ValueError(f"Non-finite (NaN/Inf) values detected in merged array {k!r}")
                                if k == "world_rel_packed" and target_l > 0 and arr.ndim == 2 and 0 < l_s < target_l:
                                    padded = _pad_rel_packed_2bit_batch(arr, l_s, target_l)
                                    out_arr[row_off:row_end] = padded
                                    del padded
                                elif arr.ndim >= 2 and arr.shape[1] < out_arr.shape[1]:
                                    out_arr[row_off:row_end, : arr.shape[1]] = arr
                                else:
                                    out_arr[row_off:row_end] = arr
                                del arr
                                row_off = row_end
                            del src_full

                    if k == "sub_id" and n_total > 0:
                        uniq_s, cnts_s = np.unique(out_arr, return_counts=True)
                        for s_val, c_val in zip(uniq_s.tolist(), cnts_s.tolist()):
                            sname = SUBSYSTEM_NAMES.get(int(s_val), f"SUB_{int(s_val)}")
                            subsystem_row_share[sname] = round(float(c_val) / float(n_total), 6)
                    elif k == "diff_id" and n_total > 0:
                        _diff_names = {0: "prince", 1: "king", 2: "emperor", 3: "immortal", 4: "deity"}
                        uniq_d, cnts_d = np.unique(out_arr, return_counts=True)
                        for d_val, c_val in zip(uniq_d.tolist(), cnts_d.tolist()):
                            dname = _diff_names.get(int(d_val), f"diff_{int(d_val)}")
                            diff_row_share[dname] = round(float(c_val) / float(n_total), 6)

                    with zf.open(f"{k}.npy", "w", force_zip64=True) as entry:
                        npfmt.write_array(entry, out_arr, allow_pickle=False)
                    written_keys.add(k)
                    del out_arr
                for k, raw_ov in override_map.items():
                    if k in written_keys:
                        continue
                    out_arr = np.asarray(raw_ov)
                    if out_arr.shape[0] != n_total:
                        raise ValueError(
                            f"Override array {k!r} length {out_arr.shape[0]} != merged rows {n_total}"
                        )
                    if np.issubdtype(out_arr.dtype, np.floating) and not np.all(np.isfinite(out_arr)):
                        raise ValueError(f"Non-finite (NaN/Inf) values detected in override array {k!r}")
                    with zf.open(f"{k}.npy", "w", force_zip64=True) as entry:
                        npfmt.write_array(entry, out_arr, allow_pickle=False)
                    written_keys.add(k)
                    del out_arr

            os.replace(str(tmp_npz), str(out_p))
        except Exception:
            try:
                if tmp_npz.exists():
                    tmp_npz.unlink()
            except OSError:
                pass
            raise
        finally:
            gc.collect()

    meta: Dict[str, Any] = {
        "path": str(out_p),
        "n_shards": len(shard_paths),
        "n_retained_shards": len(retained_spans),
        "retained_rows_by_shard": {str(row[0]): row[2] for row in retained_spans},
        "n_samples": n_total,
        "n_keys": len(keys),
        "n_episodes": n_episodes,
        "cp_leak": int(observed_cp_leak),
        "size_mb": round(out_p.stat().st_size / (1024 * 1024), 2),
        "truncated_last_episode": bool(truncated_last_episode),
        "false_terminal_flags": (1 if truncated_last_episode else 0),
    }
    if target_l > 0:
        meta["max_world_len"] = int(target_l)
    if decisions_capped_from is not None:
        meta["decisions_capped_from"] = decisions_capped_from
    if episode_boundary_cut:
        meta["episode_boundary_cut"] = True
    if single_episode_exceeded_cap:
        meta["single_episode_exceeded_cap"] = True
    if diff_quota_applied:
        meta["diff_quota_applied"] = True
    if scenario_quota_applied:
        meta["scenario_quota_applied"] = True
        meta["scenario_row_share"] = round(float(merged_scenario_rows) / float(max(1, n_total)), 6)
        meta["scenario_episodes"] = int(merged_scenario_eps)
        meta["full_episodes"] = int(merged_full_eps)
    if subsystem_row_share:
        meta["subsystem_row_share"] = subsystem_row_share
    if diff_row_share:
        meta["diff_row_share"] = diff_row_share
    return meta


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write JSON via same-dir temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_name = fh.name
            json.dump(dict(payload), fh, indent=2, sort_keys=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, str(path))
    except Exception:
        if tmp_name:
            try:
                Path(tmp_name).unlink()
            except OSError:
                pass
        raise


def copy_file_atomic(src: Path, dst: Path) -> None:
    """Atomically publish a checkpoint binary to `dst` via temp copy + fsync + os.replace."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(dst.parent),
            prefix=f".{dst.name}.",
            suffix=".tmp",
            delete=False,
        ) as out_fh:
            tmp_name = out_fh.name
            with src.open("rb") as in_fh:
                shutil.copyfileobj(in_fh, out_fh, length=1 << 20)
            out_fh.flush()
            os.fsync(out_fh.fileno())
        os.replace(tmp_name, str(dst))
    except Exception:
        if tmp_name:
            try:
                Path(tmp_name).unlink()
            except OSError:
                pass
        raise


def append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(record), separators=(",", ":")) + "\n")
        fh.flush()


def apply_worker_oom_score_adj(
    score: int = DEFAULT_WORKER_OOM_SCORE_ADJ,
    *,
    proc_path: Union[str, Path] = DEFAULT_OOM_SCORE_ADJ_PATH,
) -> bool:
    """Best-effort zero-sudo OOM shield: set Linux `/proc/self/oom_score_adj` (default 1000).

    Raising `oom_score_adj` (0 -> +1000) requires no sudo on Linux and ensures heavy local
    batch-merge workers always die before `agy` or `harness-watchdog`. Non-fatal on macOS
    or any `OSError`. Returns True if written, False otherwise.
    """
    clamped = max(-1000, min(1000, int(score)))
    try:
        Path(proc_path).write_text(f"{clamped}\n", encoding="utf-8")
        return True
    except OSError:
        return False


def _is_deletable_npz_path(path: Union[str, Path]) -> bool:
    """Strict safety guard: only allow `.npz` files to be unlinked; NEVER `.cvfc` or JSON metadata."""
    raw = str(path or "").strip()
    if not raw:
        return False
    name = Path(raw).name.lower()
    if not name or name == ".npz":
        return False
    if name in PROTECTED_ARTIFACT_NAMES or name.endswith(".cvfc"):
        return False
    return name.endswith(".npz")


def is_valid_npz_file(path: Union[str, Path]) -> bool:
    """Return True iff `path` exists, is non-empty, and is a readable ZIP/`.npz` archive with >= 1 entry."""
    p = Path(path)
    try:
        if not p.is_file() or p.stat().st_size <= 0:
            return False
        with zipfile.ZipFile(p, "r") as zf:
            return bool(zf.namelist()) and zf.testzip() is None
    except (OSError, EOFError, RuntimeError, zipfile.BadZipFile, zlib.error):
        return False


def is_valid_cvfc_file(path: Union[str, Path]) -> bool:
    """Return True iff `path` exists as a regular non-empty file."""
    p = Path(path)
    try:
        return p.is_file() and p.stat().st_size > 0
    except OSError:
        return False


def cleanup_remote_actor_batch(
    vm_ip: str,
    remote_batch_path: str,
    local_validated_path: Union[str, Path],
    *,
    run_cmd_fn: Optional[Callable[..., subprocess.CompletedProcess]] = None,
    timeout: float = SSH_CLEANUP_TIMEOUT_SEC,
) -> bool:
    """Tier-1 cleanup: delete a remote CPU actor VM's `batch.npz` via SSH ONLY after local pull & validation.

    Never deletes non-`.npz` files (`.cvfc`, `manifest.json`, `telemetry.json`, `metrics.json`) and
    never deletes remote source if `local_validated_path` fails `.npz` validation.
    """
    ip = str(vm_ip or "").strip()
    remote_str = str(remote_batch_path or "").strip()
    if not ip or not _is_deletable_npz_path(remote_str):
        return False
    if not is_valid_npz_file(local_validated_path):
        return False

    runner = run_cmd_fn or subprocess.run
    ssh_cmd = [*_ssh_base(ip), f"rm -f -- {shlex.quote(remote_str)}"]
    try:
        proc = runner(
            ssh_cmd,
            capture_output=True,
            text=True,
            timeout=float(timeout),
        )
        return int(getattr(proc, "returncode", 1)) == 0
    except Exception:
        return False


def cleanup_merged_controller_shards(
    merged_batch_path: Union[str, Path],
    shard_paths: Sequence[Union[str, Path]],
) -> List[Path]:
    """Tier-2 cleanup: unlink constituent controller `shard_*.npz` files ONLY after merged `batch.npz` validates.

    Never deletes `merged_batch_path` itself or any non-`.npz` file (`.cvfc`, `manifest.json`,
    `telemetry.json`, `metrics.json`). Returns the list of unlinked shard paths.
    """
    merged = Path(merged_batch_path)
    if not _is_deletable_npz_path(merged) or not is_valid_npz_file(merged):
        return []
    try:
        merged_resolved = merged.resolve()
    except OSError:
        merged_resolved = merged

    removed: List[Path] = []
    for raw in shard_paths:
        p = Path(raw)
        if not _is_deletable_npz_path(p):
            continue
        try:
            if p.resolve() == merged_resolved:
                continue
        except OSError:
            if p == merged:
                continue
        try:
            if p.is_file():
                p.unlink()
                removed.append(p)
        except OSError:
            continue
    return removed


def cleanup_post_train_batches(
    verified_cvfc_path: Union[str, Path],
    *,
    gpu_ip: Optional[str] = None,
    remote_gpu_batch_paths: Optional[Union[str, Sequence[str]]] = None,
    controller_batch_path: Optional[Union[str, Path]] = None,
    controller_work_dir: Optional[Union[str, Path]] = None,
    keep_last_batches: int = 0,
    run_cmd_fn: Optional[Callable[..., subprocess.CompletedProcess]] = None,
    timeout: float = SSH_CLEANUP_TIMEOUT_SEC,
) -> Dict[str, Any]:
    """Tier-3 cleanup: after `pi_XXXX.cvfc` is pulled & verified non-empty, delete GPU + controller `.npz` batches.

    Deletes remote GPU `train_iter_XXXX/batch.npz` via SSH (`rm -f -- ...`) AND unlinks controller
    `iter_XXXX/batch.npz` (keeping at most `keep_last_batches` newest controller batches, default `0`).
    Never deletes `.cvfc`, `manifest.json`, `telemetry.json`, or `metrics.json`, and does NOTHING if
    `verified_cvfc_path` is missing or empty.
    """
    if not is_valid_cvfc_file(verified_cvfc_path):
        return {
            "verified": False,
            "remote_deleted": [],
            "local_deleted": [],
            "local_kept": [],
        }

    # 1. Remote GPU batch cleanup via SSH
    remote_candidates: List[str] = []
    if isinstance(remote_gpu_batch_paths, str):
        raw_items: Sequence[str] = [tok.strip() for tok in remote_gpu_batch_paths.split(",")]
    elif remote_gpu_batch_paths is not None:
        raw_items = [str(x).strip() for x in remote_gpu_batch_paths]
    else:
        raw_items = ()
    for item in raw_items:
        if item and _is_deletable_npz_path(item) and item not in remote_candidates:
            remote_candidates.append(item)

    remote_deleted: List[str] = []
    eff_gpu_ip = str(gpu_ip or "").strip()
    if eff_gpu_ip and remote_candidates:
        runner = run_cmd_fn or subprocess.run
        quoted = " ".join(shlex.quote(p) for p in remote_candidates)
        ssh_cmd = [*_ssh_base(eff_gpu_ip), f"rm -f -- {quoted}"]
        try:
            proc = runner(
                ssh_cmd,
                capture_output=True,
                text=True,
                timeout=float(timeout),
            )
            if int(getattr(proc, "returncode", 1)) == 0:
                remote_deleted.extend(remote_candidates)
        except Exception:
            pass

    # 2. Controller `.npz` batch cleanup (respecting `--keep-last-batches`, default 0)
    keep_n = max(0, int(keep_last_batches))
    scan_root: Optional[Path] = None
    if controller_work_dir is not None:
        scan_root = Path(controller_work_dir)
    elif controller_batch_path is not None:
        cb = Path(controller_batch_path)
        if cb.parent.name.startswith("iter_"):
            scan_root = cb.parent.parent

    seen_resolved: Dict[Path, Path] = {}
    if scan_root is not None and scan_root.is_dir():
        for cand in sorted(scan_root.glob("iter_*/batch.npz")):
            if _is_deletable_npz_path(cand) and cand.is_file():
                try:
                    key = cand.resolve()
                except OSError:
                    key = cand
                seen_resolved[key] = cand
    if controller_batch_path is not None:
        cb = Path(controller_batch_path)
        if _is_deletable_npz_path(cb) and cb.is_file():
            try:
                key = cb.resolve()
            except OSError:
                key = cb
            seen_resolved[key] = cb

    ordered_local = sorted(
        seen_resolved.values(),
        key=lambda p: (p.parent.name, p.name, str(p)),
    )
    if keep_n <= 0:
        to_keep: List[Path] = []
        to_delete: List[Path] = ordered_local
    else:
        to_keep = ordered_local[-keep_n:]
        to_delete = ordered_local[:-keep_n]

    local_deleted: List[str] = []
    for p in to_delete:
        if not _is_deletable_npz_path(p):
            continue
        try:
            if p.is_file():
                p.unlink()
                local_deleted.append(str(p))
        except OSError:
            continue

    return {
        "verified": True,
        "remote_deleted": remote_deleted,
        "local_deleted": local_deleted,
        "local_kept": [str(p) for p in to_keep],
    }


@contextlib.contextmanager
def termination_signal_guard(
    label: str = "fc_online_rl",
    stop_event: Optional[threading.Event] = None,
) -> Iterator[None]:
    """Install SIGTERM + SIGHUP handlers raising SystemExit so `finally:` VM teardown always runs."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    sigs = [
        s
        for s in (getattr(signal, "SIGTERM", None), getattr(signal, "SIGHUP", None))
        if s is not None
    ]
    prev_handlers: Dict[int, Any] = {}
    triggered = {"done": False}

    def _handle(signum: int, _frame: Any) -> None:
        try:
            sig_name = signal.Signals(signum).name
        except Exception:
            sig_name = str(signum)
        if stop_event is not None:
            stop_event.set()
        if triggered["done"]:
            print(f"[{label}] Ignoring duplicate {sig_name} during teardown.", flush=True)
            return
        triggered["done"] = True
        print(
            f"[{label}] Caught {sig_name} (signum={signum}); triggering clean VM/lease teardown.",
            flush=True,
        )
        raise SystemExit(128 + int(signum))

    for sig in sigs:
        prev_handlers[sig] = signal.getsignal(sig)
        signal.signal(sig, _handle)
    try:
        yield
    finally:
        for sig, prev in prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except Exception:
                pass


# ============================================================================
# Physical-Core Worker Cap (Zero-SMT Speed)
# ============================================================================

def compute_physical_worker_cap(
    vcpus: int,
    *,
    threads_per_core: int = 2,
    reserve_cores: int = 0,
    max_override: Optional[int] = None,
) -> int:
    """Cap actor workers strictly to physical CPU cores to eliminate SMT contention."""
    v = max(1, int(vcpus))
    tpc = max(1, int(threads_per_core))
    phys = max(1, v // tpc)
    cap = max(1, phys - max(0, int(reserve_cores)))
    if max_override is not None and int(max_override) > 0:
        cap = min(cap, int(max_override))
    return cap


def parse_lscpu_physical_cores(lscpu_output: str, fallback_vcpus: int = 128) -> int:
    """Parse `lscpu` output for exact physical core count (Sockets * Cores/socket)."""
    cores_per_socket: Optional[int] = None
    sockets: Optional[int] = None
    cpus: Optional[int] = None
    threads_per_core: Optional[int] = None
    for line in lscpu_output.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        key = k.strip().lower()
        val = v.strip()
        try:
            if key == "core(s) per socket":
                cores_per_socket = int(val)
            elif key == "socket(s)":
                sockets = int(val)
            elif key == "cpu(s)":
                cpus = int(val)
            elif key == "thread(s) per core":
                threads_per_core = int(val)
        except ValueError:
            continue
    if cores_per_socket and sockets:
        return max(1, cores_per_socket * sockets)
    if cpus:
        return compute_physical_worker_cap(cpus, threads_per_core=threads_per_core or 2)
    return compute_physical_worker_cap(fallback_vcpus, threads_per_core=2)


# ============================================================================
# Budget Guard ($750 Default Cap / $20 Reserve Floor + Shared budget_state & HALT lock)
# ============================================================================

@dataclasses.dataclass(frozen=True)
class BudgetStatus:
    total_budget_usd: float
    reserve_floor_usd: float
    ledger_spend_usd: float
    session_spend_usd: float
    total_spend_usd: float
    remaining_usd: float
    can_continue: bool
    reason: str = ""
    shared_budget_spend_usd: float = 0.0
    halt_lock_present: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def read_ledger_spend_usd(ledger_path: Path) -> float:
    """Sum cumulative compute spend from `runs/lab_velocity_ledger.jsonl`."""
    if not ledger_path or not ledger_path.exists():
        return 0.0
    total = 0.0
    for raw in ledger_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = raw.strip()
        if not s:
            continue
        try:
            rec = json.loads(s)
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, dict):
            continue
        cost = rec.get("compute_usd", rec.get("actual_usd", rec.get("cost_usd", 0.0)))
        try:
            c_val = float(cost or 0.0)
        except (TypeError, ValueError):
            c_val = 0.0
        if math.isfinite(c_val) and c_val > 0.0:
            total += c_val
    return total


def read_shared_budget_state_meta(budget_state_path: Path) -> Tuple[float, bool, str, Optional[float], bool]:
    """Read shared `runs/budget_state.json` spend (`effective_spend_usd` or legacy keys), halted flag, note, `ts`, and live flag."""
    if not budget_state_path or not budget_state_path.exists():
        return 0.0, False, "", None, False
    try:
        data = json.loads(budget_state_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return 0.0, False, "", None, False
    if not isinstance(data, dict):
        return 0.0, False, "", None, False

    spend = 0.0
    has_effective_spend = False
    for key in (
        "effective_spend_usd",
        "total_spend_usd",
        "spent_usd",
        "cumulative_spend_usd",
        "spend_usd",
        "compute_usd",
    ):
        raw = data.get(key)
        if raw is not None:
            try:
                val = float(raw)
                if math.isfinite(val):
                    if key == "effective_spend_usd":
                        has_effective_spend = True
                    if val > spend:
                        spend = val
            except (TypeError, ValueError):
                pass
    shared_ts: Optional[float] = None
    raw_ts = data.get("ts")
    if raw_ts is not None and not isinstance(raw_ts, bool):
        try:
            f_ts = float(raw_ts)
            if math.isfinite(f_ts) and f_ts > 0.0:
                shared_ts = f_ts
        except (TypeError, ValueError):
            shared_ts = None
    halted = bool(data.get("halted") or data.get("budget_halted") or data.get("halt"))
    note = str(data.get("reason", data.get("halt_reason", "")) or "").strip()[:200]
    return spend, halted, note, shared_ts, bool(has_effective_spend)


def read_shared_budget_state(budget_state_path: Path) -> Tuple[float, bool, str]:
    """Read shared `runs/budget_state.json` spend and optional halted flag."""
    spend, halted, note, _ts, _has_eff = read_shared_budget_state_meta(budget_state_path)
    return spend, halted, note


def check_budget_guard(
    ledger_path: Path,
    *,
    total_budget_usd: float = DEFAULT_TOTAL_BUDGET_USD,
    reserve_floor_usd: float = DEFAULT_BUDGET_RESERVE_USD,
    session_spend_usd: float = 0.0,
    budget_state_path: Optional[Path] = None,
    halt_lock_path: Optional[Path] = None,
    now_ts: Optional[float] = None,
    hourly_burn_rate_usd: Optional[float] = None,
    uncovered_session_spend_fn: Optional[Callable[[float], float]] = None,
) -> BudgetStatus:
    """Enforce hard `$750` default cap, `$20` reserve floor, `budget_state.json` (`effective_spend_usd` + `ts`), and `BUDGET_HALT.lock`."""
    base_dir = Path(ledger_path).parent if ledger_path else REPO_ROOT / "runs"
    eff_budget_state = Path(budget_state_path) if budget_state_path is not None else (base_dir / "budget_state.json")
    eff_halt_lock = Path(halt_lock_path) if halt_lock_path is not None else (base_dir / "BUDGET_HALT.lock")

    ledger_spend = read_ledger_spend_usd(ledger_path)
    shared_spend, shared_halted, shared_note, shared_ts, shared_has_effective = read_shared_budget_state_meta(
        eff_budget_state
    )
    sess = max(0.0, float(session_spend_usd))
    effective_base_spend = max(ledger_spend, shared_spend)
    if shared_has_effective and shared_ts is not None:
        if uncovered_session_spend_fn is not None:
            uncovered_sess = max(0.0, float(uncovered_session_spend_fn(shared_ts)))
            if sess > 0.0:
                uncovered_sess = min(sess, uncovered_sess)
        elif hourly_burn_rate_usd is not None:
            eff_now = time.time() if now_ts is None else float(now_ts)
            dt_hr = max(0.0, (eff_now - shared_ts) / 3600.0)
            uncovered_sess = dt_hr * max(0.0, float(hourly_burn_rate_usd))
            if sess > 0.0:
                uncovered_sess = min(sess, uncovered_sess)
        else:
            uncovered_sess = 0.0
        ledger_total = ledger_spend + sess
        shared_total = shared_spend + uncovered_sess
        total_spend = max(ledger_total, shared_total)
        reported_sess = uncovered_sess if shared_total >= ledger_total else sess
    else:
        total_spend = effective_base_spend + sess
        reported_sess = sess
    remaining = float(total_budget_usd) - total_spend

    if eff_halt_lock.exists():
        lock_note = ""
        try:
            lock_note = eff_halt_lock.read_text(encoding="utf-8", errors="replace").strip()[:200]
        except OSError:
            pass
        detail = f": {lock_note}" if lock_note else ""
        return BudgetStatus(
            total_budget_usd=float(total_budget_usd),
            reserve_floor_usd=float(reserve_floor_usd),
            ledger_spend_usd=round(effective_base_spend, 4),
            session_spend_usd=round(reported_sess, 4),
            total_spend_usd=round(total_spend, 4),
            remaining_usd=round(remaining, 4),
            can_continue=False,
            reason=f"budget_halt_lock_present({eff_halt_lock.name}){detail}",
            shared_budget_spend_usd=round(shared_spend, 4),
            halt_lock_present=True,
        )

    if shared_halted:
        return BudgetStatus(
            total_budget_usd=float(total_budget_usd),
            reserve_floor_usd=float(reserve_floor_usd),
            ledger_spend_usd=round(effective_base_spend, 4),
            session_spend_usd=round(reported_sess, 4),
            total_spend_usd=round(total_spend, 4),
            remaining_usd=round(remaining, 4),
            can_continue=False,
            reason=f"budget_state_halted({shared_note or 'halted'})",
            shared_budget_spend_usd=round(shared_spend, 4),
            halt_lock_present=False,
        )

    if remaining <= float(reserve_floor_usd) + 1e-9:
        return BudgetStatus(
            total_budget_usd=float(total_budget_usd),
            reserve_floor_usd=float(reserve_floor_usd),
            ledger_spend_usd=round(effective_base_spend, 4),
            session_spend_usd=round(reported_sess, 4),
            total_spend_usd=round(total_spend, 4),
            remaining_usd=round(remaining, 4),
            can_continue=False,
            reason=(
                f"budget_reserve_floor_reached: remaining=${remaining:.2f} "
                f"<= reserve=${reserve_floor_usd:.2f} (spent=${total_spend:.2f}/${total_budget_usd:.2f})"
            ),
            shared_budget_spend_usd=round(shared_spend, 4),
            halt_lock_present=False,
        )
    return BudgetStatus(
        total_budget_usd=float(total_budget_usd),
        reserve_floor_usd=float(reserve_floor_usd),
        ledger_spend_usd=round(effective_base_spend, 4),
        session_spend_usd=round(reported_sess, 4),
        total_spend_usd=round(total_spend, 4),
        remaining_usd=round(remaining, 4),
        can_continue=True,
        reason="ok",
        shared_budget_spend_usd=round(shared_spend, 4),
        halt_lock_present=False,
    )


# ============================================================================
# Curriculum Auto-Ramp (`CurriculumScheduler`, preserving `prior_004`)
# ============================================================================

@dataclasses.dataclass(frozen=True)
class CurriculumMix:
    """Normalized difficulty + map + peaceful Archipelago preservation mix."""

    stage: str  # CurriculumScheduler.VALID_STAGES
    difficulty_weights: Dict[str, float]
    map_weights: Dict[str, float]
    peaceful_archipelago_share: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "difficulty_weights": {k: round(v, 4) for k, v in self.difficulty_weights.items()},
            "map_weights": {k: round(v, 4) for k, v in self.map_weights.items()},
            "peaceful_archipelago_share": round(self.peaceful_archipelago_share, 4),
            "peaceful_anchor": {
                "share": round(self.peaceful_archipelago_share, 4),
                "difficulty": "prince",
                "map_script": "Archipelago",
                "prior_tag": "prior_004",
            },
        }

    def to_mix_spec_json(self) -> str:
        """Serialize full `(difficulty_weights, map_weights, peaceful_anchor)` spec for actors."""
        spec = {
            "stage": self.stage,
            "difficulty_weights": {k: round(v, 4) for k, v in self.difficulty_weights.items()},
            "map_weights": {k: round(v, 4) for k, v in self.map_weights.items()},
            "peaceful_anchor": {
                "share": round(self.peaceful_archipelago_share, 4),
                "difficulty": "prince",
                "map_script": "Archipelago",
                "prior_tag": "prior_004",
            },
            "peaceful_archipelago_share": round(self.peaceful_archipelago_share, 4),
        }
        return json.dumps(spec, sort_keys=True, separators=(",", ":"))

    def to_mix_string(self, total_games: int = 60) -> str:
        """Convert normalized difficulty weights into integer `diff:N,...` counts."""
        n = max(1, int(total_games))
        keys = ("prince", "king", "emperor", "deity")
        raw = {k: float(self.difficulty_weights.get(k, 0.0)) * n for k in keys}
        counts = {k: int(math.floor(raw[k])) for k in keys}
        # Guarantee peaceful Prince floor gets at least ceil(n * peaceful_archipelago_share) when n >= 5
        min_prince = int(math.ceil(n * self.peaceful_archipelago_share - 1e-9)) if n >= 5 else 1
        if counts["prince"] < min_prince:
            counts["prince"] = min(n, min_prince)
        rem = n - sum(counts.values())
        if rem > 0:
            order = sorted(keys, key=lambda k: raw[k] - math.floor(raw[k]), reverse=True)
            for k in order:
                if rem <= 0:
                    break
                if self.difficulty_weights.get(k, 0.0) > 0.0:
                    counts[k] += 1
                    rem -= 1
        elif rem < 0:
            order = sorted(
                [k for k in keys if k != "prince"],
                key=lambda k: counts[k],
                reverse=True,
            )
            for k in order:
                while rem < 0 and counts[k] > 0:
                    counts[k] -= 1
                    rem += 1
        return ",".join(f"{k}:{counts[k]}" for k in keys if counts[k] > 0)


class CurriculumScheduler:
    """Automatic difficulty curriculum with guaranteed >= 20% peaceful Prince/Archipelago floor.

    Stage progression:
      1. `prince_king`   : 60% Prince / 40% King (includes >= 20% peaceful Prince/Archipelago)
      2. `king_emperor`  : shifts when rolling Prince WR >= 65% and King WR >= 15%
                           -> 20% peaceful Prince/Archipelago + 48% King + 32% Emperor
      3. `emperor_deity` : shifts when rolling King WR >= 45% and Emperor WR >= 25%
                           -> 20% peaceful Prince/Archipelago + 40% Emperor + 40% Deity

    Map diversity (`prior_004`) keeps balanced Pangaea / Continents / Archipelago weights
    with Archipelago >= 0.34 (>= 0.20 peaceful Prince/Archipelago floor always enforced).
    """

    STAGE_ORDER: Tuple[str, ...] = ("prince_king", "king_emperor", "emperor_deity")
    DIFFICULTY_KEYS: Tuple[str, ...] = ("prince", "king", "emperor", "immortal", "deity")
    VALID_STAGES: Tuple[str, ...] = ("prince_king", "king_breakthrough", "king_push", "king_only", "king_emperor", "emperor_immortal", "emperor_deity", "deity_anchor", "all4_balanced")

    STAGE_TARGET_WEIGHTS: Dict[str, Dict[str, float]] = {
        "prince_king": {"prince": 0.60, "king": 0.40, "emperor": 0.00, "deity": 0.00},
        "king_breakthrough": {"prince": 0.35, "king": 0.55, "emperor": 0.10, "deity": 0.00},
        "king_push": {"prince": 0.25, "king": 0.55, "emperor": 0.20, "deity": 0.00},
        "king_only": {"prince": 0.00, "king": 1.00, "emperor": 0.00, "deity": 0.00},
        "king_emperor": {"prince": 0.20, "king": 0.48, "emperor": 0.32, "deity": 0.00},
        "emperor_immortal": {"prince": 0.20, "king": 0.00, "emperor": 0.35, "immortal": 0.35, "deity": 0.10},
        "emperor_deity": {"prince": 0.20, "king": 0.00, "emperor": 0.40, "deity": 0.40},
        # Opt-in fixed mix. Fast Emperor completions cannot fill the entire
        # non-Prince stream quota before the first Deity group arrives.
        "deity_anchor": {"prince": 0.20, "king": 0.00, "emperor": 0.00, "deity": 0.80},
        "all4_balanced": {"prince": 0.35, "king": 0.25, "emperor": 0.20, "deity": 0.20},
    }

    DEFAULT_MAP_WEIGHTS: Dict[str, float] = {
        "Pangaea": 0.33,
        "Continents": 0.33,
        "Archipelago": 0.34,
    }

    def __init__(
        self,
        *,
        peaceful_archipelago_floor: float = 0.20,
        prince_to_ke_wr: float = 0.65,
        king_to_ke_wr: float = 0.15,
        king_breakthrough_to_ke_wr: float = 0.20,
        king_breakthrough_prince_floor_wr: float = 0.55,
        king_to_ed_wr: float = 0.45,
        emperor_to_ed_wr: float = 0.25,
        demote_prince_wr: float = 0.50,
        demote_king_wr: float = 0.10,
        smooth_alpha: float = 1.0,
        window_size: int = 40,
        initial_stage: str = "prince_king",
    ) -> None:
        if initial_stage not in self.VALID_STAGES:
            raise ValueError(f"Unknown curriculum stage: {initial_stage!r}")
        floor = max(0.20, min(0.50, float(peaceful_archipelago_floor)))
        self.peaceful_archipelago_floor = floor
        self.prince_to_ke_wr = float(prince_to_ke_wr)
        self.king_to_ke_wr = float(king_to_ke_wr)
        self.king_breakthrough_to_ke_wr = float(king_breakthrough_to_ke_wr)
        self.king_breakthrough_prince_floor_wr = float(king_breakthrough_prince_floor_wr)
        self.king_to_ed_wr = float(king_to_ed_wr)
        self.emperor_to_ed_wr = float(emperor_to_ed_wr)
        self.demote_prince_wr = float(demote_prince_wr)
        self.demote_king_wr = float(demote_king_wr)
        self.smooth_alpha = max(0.05, min(1.0, float(smooth_alpha)))
        self.window_size = max(5, int(window_size))

        self.stage: str = initial_stage
        self._weights: Dict[str, float] = self._target_weights_for_stage(initial_stage)
        self._history: Dict[str, Deque[int]] = {
            d: deque(maxlen=self.window_size) for d in self.DIFFICULTY_KEYS
        }
        self._transitions: List[Dict[str, Any]] = []

    def _target_weights_for_stage(self, stage: str) -> Dict[str, float]:
        base = dict(self.STAGE_TARGET_WEIGHTS[stage])
        if stage == "king_only":
            return base
        return self._enforce_peaceful_floor(base)

    def _enforce_peaceful_floor(self, weights: Mapping[str, float]) -> Dict[str, float]:
        keys = self.DIFFICULTY_KEYS if float(weights.get("immortal", 0.0) or 0.0) > 0.0 else ("prince", "king", "emperor", "deity")
        out = {k: max(0.0, float(weights.get(k, 0.0))) for k in keys}
        total = sum(out.values())
        if total <= 0.0:
            out = dict(self.STAGE_TARGET_WEIGHTS["prince_king"])
            total = sum(out.values())
        out = {k: v / total for k, v in out.items()}

        if out["prince"] < self.peaceful_archipelago_floor:
            deficit = self.peaceful_archipelago_floor - out["prince"]
            non_prince = sum(out[k] for k in keys if k != "prince")
            out["prince"] = self.peaceful_archipelago_floor
            if non_prince > 0.0:
                scale = max(0.0, 1.0 - self.peaceful_archipelago_floor) / non_prince
                for k in keys:
                    if k != "prince":
                        out[k] *= scale
            else:
                out["prince"] = 1.0
        # Final exact normalization while preserving floor
        s = sum(out.values())
        if s > 0.0:
            out = {k: v / s for k, v in out.items()}
        if out["prince"] < self.peaceful_archipelago_floor:
            out["prince"] = self.peaceful_archipelago_floor
        return out

    def current_mix(self) -> CurriculumMix:
        if self.stage == "king_only":
            w = dict(self.STAGE_TARGET_WEIGHTS["king_only"])
            map_w = dict(self.DEFAULT_MAP_WEIGHTS)
            return CurriculumMix(
                stage=self.stage,
                difficulty_weights=w,
                map_weights=map_w,
                peaceful_archipelago_share=0.0,
            )
        w = self._enforce_peaceful_floor(self._weights)
        map_w = dict(self.DEFAULT_MAP_WEIGHTS)
        if map_w["Archipelago"] < self.peaceful_archipelago_floor:
            map_w["Archipelago"] = self.peaceful_archipelago_floor
            rem = 1.0 - map_w["Archipelago"]
            map_w["Pangaea"] = rem / 2.0
            map_w["Continents"] = rem / 2.0
        return CurriculumMix(
            stage=self.stage,
            difficulty_weights=w,
            map_weights=map_w,
            peaceful_archipelago_share=self.peaceful_archipelago_floor,
        )

    def record_game_result(self, difficulty: str, won: bool) -> None:
        d = str(difficulty).strip().lower()
        if d in self._history:
            self._history[d].append(1 if won else 0)

    def rolling_win_rates(self) -> Dict[str, Optional[float]]:
        out: Dict[str, Optional[float]] = {}
        for d, buf in self._history.items():
            out[d] = (sum(buf) / len(buf)) if buf else None
        return out

    def to_mix_spec_json(self) -> str:
        """Return full JSON mix spec `(difficulty_weights, map_weights, peaceful_anchor)`."""
        return self.current_mix().to_mix_spec_json()

    def update(
        self,
        *,
        prince_wr: Optional[float] = None,
        king_wr: Optional[float] = None,
        emperor_wr: Optional[float] = None,
        deity_wr: Optional[float] = None,
        iteration: Optional[int] = None,
    ) -> CurriculumMix:
        """Evaluate bi-directional stage promotion & demotion thresholds and blend toward target mix.

        Promotions:
          - `prince_king -> king_emperor`: `prince_wr >= 0.65` AND `king_wr >= 0.15`
          - `king_emperor -> emperor_deity`: `king_wr >= 0.45` AND `emperor_wr >= 0.25`
        Demotions (preventing peaceful Prince / King forgetting):
          - `emperor_deity -> king_emperor`: `king_wr < 0.10` OR `prince_wr < 0.50`
          - `king_emperor -> prince_king`: `prince_wr < 0.50`
        """
        hist_wr = self.rolling_win_rates()
        p_wr = hist_wr["prince"] if prince_wr is None else float(prince_wr)
        k_wr = hist_wr["king"] if king_wr is None else float(king_wr)
        e_wr = hist_wr["emperor"] if emperor_wr is None else float(emperor_wr)

        prev_stage = self.stage
        direction = ""
        if self.stage == "prince_king":
            if (
                p_wr is not None
                and k_wr is not None
                and p_wr >= self.prince_to_ke_wr - 1e-9
                and k_wr >= self.king_to_ke_wr - 1e-9
            ):
                self.stage = "king_emperor"
                direction = "promote"
        elif self.stage == "king_breakthrough":
            if p_wr is not None and p_wr < self.demote_prince_wr - 1e-9:
                self.stage = "prince_king"
                direction = "demote"
            elif (
                k_wr is not None
                and k_wr >= self.king_breakthrough_to_ke_wr - 1e-9
                and (p_wr is None or p_wr >= self.king_breakthrough_prince_floor_wr - 1e-9)
            ):
                self.stage = "king_emperor"
                direction = "promote"
        elif self.stage == "king_only":
            # Pinned 100% King research-isolation stage (Council Ranked Test #3: zero Prince/Emperor auxiliary transfer)
            pass
        elif self.stage == "king_push":
            # Pinned King+Emperor breakthrough stage (never demotes to prince_king; promotes to emperor_deity once mastered)
            if (
                k_wr is not None
                and e_wr is not None
                and k_wr >= self.king_to_ed_wr - 1e-9
                and e_wr >= self.emperor_to_ed_wr - 1e-9
            ):
                self.stage = "emperor_deity"
                direction = "promote"
        elif self.stage == "king_emperor":
            if p_wr is not None and p_wr < self.demote_prince_wr - 1e-9:
                self.stage = "prince_king"
                direction = "demote"
            elif (
                k_wr is not None
                and e_wr is not None
                and k_wr >= self.king_to_ed_wr - 1e-9
                and e_wr >= self.emperor_to_ed_wr - 1e-9
            ):
                self.stage = "emperor_deity"
                direction = "promote"
        elif self.stage == "emperor_deity":
            if (k_wr is not None and k_wr < self.demote_king_wr - 1e-9) or (
                p_wr is not None and p_wr < self.demote_prince_wr - 1e-9
            ):
                self.stage = "king_emperor"
                direction = "demote"

        if self.stage != prev_stage:
            self._transitions.append(
                {
                    "iteration": iteration,
                    "direction": direction,
                    "from_stage": prev_stage,
                    "to_stage": self.stage,
                    "prince_wr": p_wr,
                    "king_wr": k_wr,
                    "emperor_wr": e_wr,
                    "deity_wr": deity_wr,
                    "ts": utc_now_iso(),
                }
            )

        target = self._target_weights_for_stage(self.stage)
        a = self.smooth_alpha
        blended = {
            k: (1.0 - a) * self._weights.get(k, 0.0) + a * target.get(k, 0.0)
            for k in self.DIFFICULTY_KEYS
        }
        self._weights = self._enforce_peaceful_floor(blended)
        return self.current_mix()

    def sample_game_spec(self, rng: Optional[random.Random] = None) -> Dict[str, Any]:
        """Sample a single game configuration honoring both difficulty mix and >=20% peaceful Archipelago."""
        r = rng or random
        mix = self.current_mix()
        u = r.random()
        if u < mix.peaceful_archipelago_share:
            return {
                "difficulty": "prince",
                "map_script": "Archipelago",
                "peaceful_anchor": True,
                "prior_tag": "prior_004",
            }
        # Rescale remaining (1 - floor) across remaining difficulty shares
        rem_weights = dict(mix.difficulty_weights)
        rem_weights["prince"] = max(0.0, rem_weights["prince"] - mix.peaceful_archipelago_share)
        total_rem = sum(rem_weights.values())
        pick = r.random() * max(1e-9, total_rem)
        acc = 0.0
        chosen_diff = "prince"
        for d in self.DIFFICULTY_KEYS:
            acc += float(rem_weights.get(d, 0.0))
            if pick <= acc:
                chosen_diff = d
                break

        m_pick = r.random()
        m_acc = 0.0
        chosen_map = "Archipelago"
        for m_name, m_w in mix.map_weights.items():
            m_acc += m_w
            if m_pick <= m_acc:
                chosen_map = m_name
                break
        return {
            "difficulty": chosen_diff,
            "map_script": chosen_map,
            "peaceful_anchor": False,
            "prior_tag": "prior_004" if chosen_map == "Archipelago" else "",
        }

    def to_state_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "weights": dict(self._weights),
            "peaceful_archipelago_floor": self.peaceful_archipelago_floor,
            "transitions": list(self._transitions),
        }

    @classmethod
    def from_state_dict(cls, data: Mapping[str, Any], **kwargs: Any) -> "CurriculumScheduler":
        sched = cls(
            initial_stage=str(data.get("stage", "prince_king")),
            peaceful_archipelago_floor=float(data.get("peaceful_archipelago_floor", 0.20)),
            **kwargs,
        )
        if isinstance(data.get("weights"), Mapping):
            sched._weights = sched._enforce_peaceful_floor(data["weights"])
        if isinstance(data.get("transitions"), list):
            sched._transitions = list(data["transitions"])
        return sched


# ============================================================================
# Instant Inner Kill-Switches (`evaluate_inner_kill_switch`)
# ============================================================================

@dataclasses.dataclass(frozen=True)
class KillSwitchThresholds:
    max_cp_leak: int = 0
    max_dow_rate: float = 0.10
    max_bankrupt_turns_delta: float = 15.0
    min_t100_cities: float = 3.5
    min_t100_cities_delta: float = -0.40
    max_val_sub_kl: float = 0.15
    max_cum_kl_from_pi0: float = 0.35
    min_policy_entropy: float = 0.25
    max_prince_wr_drop_pp: float = 8.0
    min_archipelago_wr_ratio: float = 0.70
    min_rollout_z_score: float = 2.33
    min_baseline_wr_games: int = 8


def _maybe_latch_wr_baseline(
    current_base: Optional[float],
    current_games: Optional[int],
    obs_wr: Optional[float],
    obs_games: Optional[int],
    *,
    min_games: int = 8,
) -> Tuple[Optional[float], Optional[int]]:
    """Bug #73: Latch a Prince/Archipelago win-rate baseline only from a valid positive reference.

    Prevents a 0/N (zero win-rate) or tiny-sample (n < min_games) batch from permanently
    making `prince_wr_drop_pp > 8.0` unreachable and `archipelago_wr_ratio` perpetually None.
    If a manifest previously latched `0.0`, upgrades it once a valid positive sample arrives.
    """
    obs_wr_f = _coerce_finite_float(obs_wr)
    obs_n = _coerce_positive_int(obs_games)
    if current_base is not None and float(current_base) > 0.0:
        if current_games is None and obs_n is not None and obs_n >= max(1, int(min_games)):
            return float(current_base), obs_n
        return float(current_base), current_games
    if obs_wr_f is None or obs_wr_f <= 0.0:
        return current_base, current_games
    if obs_n is not None and obs_n < max(1, int(min_games)):
        return current_base, current_games
    return float(obs_wr_f), (obs_n if obs_n is not None else current_games)


@dataclasses.dataclass(frozen=True)
class OnlineTelemetry:
    """Rolling online actor + learner validation metrics for one update cycle."""

    decisions: int = 0
    games_completed: int = 0
    cp_leak: int = 0
    dow_rate: float = 0.0
    bankrupt_turns_delta: Optional[float] = None
    t100_cities: Optional[float] = None
    t100_cities_delta: Optional[float] = None
    baseline_t100_cities: Optional[float] = None
    val_max_sub_kl: float = 0.0
    cum_kl_from_pi0: Optional[float] = None
    policy_entropy: Optional[float] = None
    prince_wr_drop_pp: Optional[float] = None
    archipelago_wr_ratio: Optional[float] = None
    rolling_t200_sci: Optional[float] = None
    rolling_wr: Optional[float] = None
    prince_wr: Optional[float] = None
    baseline_prince_wr: Optional[float] = None
    prince_games: Optional[int] = None
    baseline_prince_games: Optional[int] = None
    king_wr: Optional[float] = None
    emperor_wr: Optional[float] = None
    deity_wr: Optional[float] = None
    archipelago_wr: Optional[float] = None
    baseline_archipelago_wr: Optional[float] = None
    archipelago_games: Optional[int] = None
    baseline_archipelago_games: Optional[int] = None
    bankrupt_turns: Optional[float] = None
    baseline_bankrupt_turns: Optional[float] = None
    val_loss: Optional[float] = None
    extra: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class KillSwitchResult:
    tripped: bool
    action: str  # "advance" | "rollback"
    reasons: Tuple[str, ...]
    metrics: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tripped": self.tripped,
            "action": self.action,
            "reasons": list(self.reasons),
            "metrics": dict(self.metrics),
        }


def _extract_metric(
    telemetry: Union[OnlineTelemetry, Mapping[str, Any]],
    key: str,
    default: Any = None,
) -> Any:
    if isinstance(telemetry, Mapping):
        return telemetry.get(key, default)
    return getattr(telemetry, key, default)


def _coerce_positive_int(val: Any) -> Optional[int]:
    if val is None:
        return None
    try:
        iv = int(val)
    except (TypeError, ValueError):
        return None
    return iv if iv > 0 else None


def evaluate_inner_kill_switch(
    telemetry: Union[OnlineTelemetry, Mapping[str, Any]],
    *,
    thresholds: KillSwitchThresholds = KillSwitchThresholds(),
    baseline_bankrupt_turns: Optional[float] = None,
    baseline_t100_cities: Optional[float] = None,
    baseline_prince_wr: Optional[float] = None,
    baseline_archipelago_wr: Optional[float] = None,
    baseline_prince_games: Optional[int] = None,
    baseline_archipelago_games: Optional[int] = None,
    iteration: Optional[int] = None,
    skip_rollout_regression_checks: bool = False,
) -> KillSwitchResult:
    """Evaluate hard online kill-switches for moving-anchor advancement vs 1-step rollback.

    Attribution semantics:
      - On `iteration == 1` or when `skip_rollout_regression_checks=True` (e.g. streaming mode
        immediately following a rollback, where collected rollouts came from the already-safe
        rolled-back checkpoint rather than the newly trained candidate), rollout regression checks
        (`dow_rate`, `t100_cities`, `t100_cities_delta`, `bankrupt_turns_delta`,
        `prince_wr_drop_pp`, `archipelago_wr_ratio`) are skipped while strictly enforcing rollout
        `cp_leak == 0`, post-update learner metrics (`val_max_sub_kl`, `cum_kl_from_pi0`,
        `policy_entropy`), and finite (non-NaN/Inf) telemetry checks.
      - On `iteration >= 2` (or direct calls with `iteration is None`) with
        `skip_rollout_regression_checks=False`, enforces all rollout and learner limits. When
        sample counts (`prince_games`/`baseline_prince_games` or `archipelago_games`/
        `baseline_archipelago_games`) are provided, rollout proportion/mean regressions
        (`prince_wr_drop_pp`, `archipelago_wr_ratio`, `t100_cities_delta`) additionally require
        one-sided statistical significance `z >= thresholds.min_rollout_z_score` (default 2.33,
        p < 0.01) to prevent small-sample binomial rollbacks; when counts are omitted, legacy
        threshold behavior is preserved verbatim.
    """
    reasons: List[str] = []
    snapshot: Dict[str, Any] = {}
    warnings: List[str] = []

    is_iter1 = iteration is not None and int(iteration) == 1
    is_iter2_plus = iteration is not None and int(iteration) >= 2
    skip_rollout = bool(is_iter1 or skip_rollout_regression_checks)
    if is_iter1:
        snapshot["iter1_rollout_attribution_skipped"] = True
    if skip_rollout_regression_checks:
        snapshot["post_rollback_rollout_attribution_skipped"] = True

    n_prince_cur = _coerce_positive_int(_extract_metric(telemetry, "prince_games", None))
    n_prince_base = _coerce_positive_int(
        baseline_prince_games
        if baseline_prince_games is not None
        else _extract_metric(telemetry, "baseline_prince_games", None)
    )
    n_arch_cur = _coerce_positive_int(_extract_metric(telemetry, "archipelago_games", None))
    n_arch_base = _coerce_positive_int(
        baseline_archipelago_games
        if baseline_archipelago_games is not None
        else _extract_metric(telemetry, "baseline_archipelago_games", None)
    )
    if n_prince_cur is not None:
        snapshot["prince_games"] = n_prince_cur
    if n_prince_base is not None:
        snapshot["baseline_prince_games"] = n_prince_base
    if n_arch_cur is not None:
        snapshot["archipelago_games"] = n_arch_cur
    if n_arch_base is not None:
        snapshot["baseline_archipelago_games"] = n_arch_base

    cp_leak_raw = _extract_metric(telemetry, "cp_leak", 0)
    if cp_leak_raw is not None:
        cp_leak = int(cp_leak_raw)
        snapshot["cp_leak"] = cp_leak
        if cp_leak > thresholds.max_cp_leak:
            reasons.append(f"cp_leak({cp_leak}>{thresholds.max_cp_leak})")

    dow_raw = _extract_metric(telemetry, "dow_rate", None)
    if dow_raw is not None:
        dow_rate = float(dow_raw)
        snapshot["dow_rate"] = dow_rate
        if not math.isfinite(dow_rate):
            reasons.append("non_finite_dow_rate")
        elif (not skip_rollout) and dow_rate > thresholds.max_dow_rate:
            reasons.append(f"dow_rate({dow_rate:.4f}>{thresholds.max_dow_rate:.2f})")

    bkr_delta_raw = _extract_metric(telemetry, "bankrupt_turns_delta", None)
    if bkr_delta_raw is None:
        bkr_cur = _extract_metric(telemetry, "bankrupt_turns", None)
        bkr_base = (
            baseline_bankrupt_turns
            if baseline_bankrupt_turns is not None
            else _extract_metric(telemetry, "baseline_bankrupt_turns", None)
        )
        if bkr_cur is not None and bkr_base is not None:
            bkr_delta_raw = float(bkr_cur) - float(bkr_base)
    if bkr_delta_raw is not None:
        bkr_delta = float(bkr_delta_raw)
        snapshot["bankrupt_turns_delta"] = bkr_delta
        if not math.isfinite(bkr_delta):
            reasons.append("non_finite_bankrupt_turns_delta")
        elif (not skip_rollout) and bkr_delta > thresholds.max_bankrupt_turns_delta:
            reasons.append(
                f"bankrupt_turns_delta(+{bkr_delta:.2f}>+{thresholds.max_bankrupt_turns_delta:.1f})"
            )

    t100_base_raw = (
        baseline_t100_cities
        if baseline_t100_cities is not None
        else _extract_metric(telemetry, "baseline_t100_cities", None)
    )
    t100_base_val = _coerce_finite_float(t100_base_raw)
    effective_min_t100_cities = (
        min(float(thresholds.min_t100_cities), t100_base_val - 0.35)
        if t100_base_val is not None
        else float(thresholds.min_t100_cities)
    )
    snapshot["effective_min_t100_cities"] = round(effective_min_t100_cities, 6)

    games_completed = int(_extract_metric(telemetry, "games_completed", 0) or 0)
    t100_raw = _extract_metric(telemetry, "t100_cities", None)
    t100_delta_raw = _extract_metric(telemetry, "t100_cities_delta", None)
    if t100_delta_raw is None and t100_raw is not None and t100_base_val is not None:
        t100_delta_raw = float(t100_raw) - t100_base_val
    t100_z: Optional[float] = None
    if t100_delta_raw is not None:
        t100_delta_f = float(t100_delta_raw)
        if n_prince_cur is not None and n_prince_base is not None and math.isfinite(t100_delta_f):
            se_c = 1.4 * math.sqrt(1.0 / float(n_prince_base) + 1.0 / float(n_prince_cur))
            t100_z = (-t100_delta_f) / se_c
            snapshot["t100_cities_z"] = t100_z

    if t100_raw is not None:
        t100_cities = float(t100_raw)
        snapshot["t100_cities"] = t100_cities
        if not math.isfinite(t100_cities):
            reasons.append("non_finite_t100_cities")
        elif (not skip_rollout) and t100_cities < effective_min_t100_cities:
            # Bug #32: Guard relative `effective_min_t100_cities` drops against small-n Prince noise
            # using the same `t100_z >= min_rollout_z_score` check as `t100_cities_delta` (while still
            # catching catastrophic 1-city collapse `< 1.75` immediately regardless of `n`!).
            catastrophic_t100 = t100_cities < 1.75
            if catastrophic_t100 or t100_z is None or t100_z >= thresholds.min_rollout_z_score:
                z_suffix = f",z={t100_z:.2f}" if (t100_z is not None and not catastrophic_t100) else ""
                reasons.append(f"t100_cities({t100_cities:.2f}<{effective_min_t100_cities:.2f}{z_suffix})")
    else:
        snapshot["t100_cities"] = None
        if games_completed > 0:
            warnings.append("missing_t100_cities")
            if is_iter2_plus and not skip_rollout:
                reasons.append("missing_t100_cities")

    if t100_delta_raw is not None:
        t100_delta = float(t100_delta_raw)
        snapshot["t100_cities_delta"] = t100_delta
        if not math.isfinite(t100_delta):
            reasons.append("non_finite_t100_cities_delta")
        elif (not skip_rollout) and t100_delta < thresholds.min_t100_cities_delta:
            if t100_z is None or t100_z >= thresholds.min_rollout_z_score:
                z_suffix = f",z={t100_z:.2f}" if t100_z is not None else ""
                reasons.append(
                    f"t100_cities_delta({t100_delta:+.2f}<{thresholds.min_t100_cities_delta:+.2f}{z_suffix})"
                )

    kl_raw = _extract_metric(telemetry, "val_max_sub_kl", None)
    if kl_raw is not None:
        val_max_sub_kl = float(kl_raw)
        snapshot["val_max_sub_kl"] = val_max_sub_kl
        if not math.isfinite(val_max_sub_kl):
            reasons.append("non_finite_val_max_sub_kl")
        elif val_max_sub_kl > thresholds.max_val_sub_kl:
            reasons.append(
                f"val_max_sub_kl({val_max_sub_kl:.4f}>{thresholds.max_val_sub_kl:.2f})"
            )

    cum_kl_raw = _extract_metric(telemetry, "cum_kl_from_pi0", None)
    if cum_kl_raw is not None:
        cum_kl = float(cum_kl_raw)
        snapshot["cum_kl_from_pi0"] = cum_kl
        if not math.isfinite(cum_kl):
            reasons.append("non_finite_cum_kl_from_pi0")
        elif cum_kl > thresholds.max_cum_kl_from_pi0:
            reasons.append(
                f"cum_kl_from_pi0({cum_kl:.4f}>{thresholds.max_cum_kl_from_pi0:.2f})"
            )

    ent_raw = _extract_metric(telemetry, "policy_entropy", None)
    if ent_raw is not None:
        ent = float(ent_raw)
        snapshot["policy_entropy"] = ent
        if not math.isfinite(ent):
            reasons.append("non_finite_policy_entropy")
        elif ent < thresholds.min_policy_entropy:
            reasons.append(
                f"policy_entropy({ent:.4f}<{thresholds.min_policy_entropy:.2f})"
            )

    p_cur_raw = _extract_metric(telemetry, "prince_wr", None)
    p_base_raw = (
        baseline_prince_wr
        if baseline_prince_wr is not None
        else _extract_metric(telemetry, "baseline_prince_wr", None)
    )
    p_cur_check = _coerce_finite_float(p_cur_raw)
    p_base_check = _coerce_finite_float(p_base_raw)
    if p_base_check is not None and p_base_check <= 0.0:
        snapshot["prince_guard_inert"] = True
        warnings.append("prince_baseline_zero_guard_inert")
    elif (
        p_cur_check is not None
        and p_cur_check == 0.0
        and n_prince_cur is not None
        and n_prince_cur >= max(1, int(thresholds.min_baseline_wr_games))
        and p_base_check is None
    ):
        snapshot["prince_guard_inert"] = True
        warnings.append("prince_zero_wr_no_positive_baseline")
    prince_drop_raw = _extract_metric(telemetry, "prince_wr_drop_pp", None)
    if (
        prince_drop_raw is None
        and p_cur_raw is not None
        and p_base_raw is not None
        and float(p_base_raw) > 0.0
    ):
        prince_drop_raw = (float(p_base_raw) - float(p_cur_raw)) * 100.0
    if prince_drop_raw is not None:
        prince_drop = float(prince_drop_raw)
        snapshot["prince_wr_drop_pp"] = prince_drop
        p_cur_f = _coerce_finite_float(p_cur_raw)
        p_base_f = _coerce_finite_float(p_base_raw)
        prince_z: Optional[float] = None
        if (
            n_prince_cur is not None
            and n_prince_base is not None
            and p_cur_f is not None
            and p_base_f is not None
        ):
            p_pool = (p_base_f * n_prince_base + p_cur_f * n_prince_cur) / float(n_prince_base + n_prince_cur)
            se = math.sqrt(
                max(p_pool * (1.0 - p_pool), 1e-6) * (1.0 / float(n_prince_base) + 1.0 / float(n_prince_cur))
            )
            prince_z = (p_base_f - p_cur_f) / se
            snapshot["prince_wr_z"] = prince_z
        if not math.isfinite(prince_drop):
            reasons.append("non_finite_prince_wr_drop_pp")
        elif (not skip_rollout) and prince_drop > thresholds.max_prince_wr_drop_pp:
            if prince_z is None or prince_z >= thresholds.min_rollout_z_score:
                z_suffix = f",z={prince_z:.2f}" if prince_z is not None else ""
                reasons.append(
                    f"prince_wr_drop_pp({prince_drop:.2f}pp>{thresholds.max_prince_wr_drop_pp:.1f}pp{z_suffix})"
                )

    a_cur_raw = _extract_metric(telemetry, "archipelago_wr", None)
    a_base_raw = (
        baseline_archipelago_wr
        if baseline_archipelago_wr is not None
        else _extract_metric(telemetry, "baseline_archipelago_wr", None)
    )
    a_base_check = _coerce_finite_float(a_base_raw)
    if a_base_check is not None and a_base_check <= 0.0:
        snapshot["archipelago_guard_inert"] = True
        warnings.append("archipelago_baseline_zero_guard_inert")
    arch_ratio_raw = _extract_metric(telemetry, "archipelago_wr_ratio", None)
    if arch_ratio_raw is None and a_cur_raw is not None and a_base_raw is not None and float(a_base_raw) > 0.0:
        arch_ratio_raw = float(a_cur_raw) / float(a_base_raw)
    if arch_ratio_raw is not None:
        arch_ratio = float(arch_ratio_raw)
        snapshot["archipelago_wr_ratio"] = arch_ratio
        a_cur_f = _coerce_finite_float(a_cur_raw)
        a_base_f = _coerce_finite_float(a_base_raw)
        arch_z: Optional[float] = None
        if (
            n_arch_cur is not None
            and n_arch_base is not None
            and a_cur_f is not None
            and a_base_f is not None
        ):
            p_pool = (a_base_f * n_arch_base + a_cur_f * n_arch_cur) / float(n_arch_base + n_arch_cur)
            se = math.sqrt(
                max(p_pool * (1.0 - p_pool), 1e-6) * (1.0 / float(n_arch_base) + 1.0 / float(n_arch_cur))
            )
            arch_z = (a_base_f - a_cur_f) / se
            snapshot["archipelago_wr_z"] = arch_z
        if not math.isfinite(arch_ratio):
            reasons.append("non_finite_archipelago_wr_ratio")
        elif (not skip_rollout) and arch_ratio < thresholds.min_archipelago_wr_ratio:
            if arch_z is None or arch_z >= thresholds.min_rollout_z_score:
                z_suffix = f",z={arch_z:.2f}" if arch_z is not None else ""
                reasons.append(
                    f"archipelago_wr_ratio({arch_ratio:.4f}<{thresholds.min_archipelago_wr_ratio:.2f}{z_suffix})"
                )

    if warnings:
        snapshot["telemetry_warnings"] = list(warnings)

    tripped = bool(reasons)
    return KillSwitchResult(
        tripped=tripped,
        action="rollback" if tripped else "advance",
        reasons=tuple(reasons),
        metrics=snapshot,
    )


# ============================================================================
# Rolling Frontier VGS Hook (`should_trigger_frontier_vgs`)
# ============================================================================

def is_frozen_arm_d_checkpoint(checkpoint_path: Union[str, Path]) -> bool:
    name = Path(checkpoint_path).name.lower()
    return any(marker in name for marker in FROZEN_ARM_D_MARKERS)


def should_trigger_frontier_vgs(
    iteration: int,
    *,
    vgs_every: int = 10,
    last_vgs_iteration: int = 0,
    rolled_back: bool = False,
) -> bool:
    """Return True when rolling Value-Guided Search should fire on current frontier `pi_k`."""
    if rolled_back:
        return False
    it = int(iteration)
    every = int(vgs_every)
    last_it = int(last_vgs_iteration)
    if it <= 0 or every <= 0 or it <= last_it:
        return False
    return (it - last_it) >= every


def build_frontier_vgs_command(
    frontier_cvfc: Path,
    *,
    trajectory_input: Path,
    out_json: Path,
    python_exe: str = sys.executable,
    top_k: int = 3,
    window: int = 10,
    min_gap_turns: int = 15,
    allow_frozen_arm_d: bool = False,
) -> List[str]:
    """Construct `fc_value_guided_search.py` command strictly targeting frontier `pi_k` (never frozen Arm D)."""
    ckpt = Path(frontier_cvfc)
    if not allow_frozen_arm_d and is_frozen_arm_d_checkpoint(ckpt):
        raise ValueError(
            f"Frontier VGS must run on current frontier pi_k, NOT frozen Arm D checkpoint ({ckpt.name})"
        )
    return [
        python_exe,
        str(SCRIPTS_DIR / "fc_value_guided_search.py"),
        "turning-points",
        "--input",
        str(trajectory_input),
        "--checkpoint",
        str(ckpt),
        "--top-k",
        str(int(top_k)),
        "--window",
        str(int(window)),
        "--min-gap-turns",
        str(int(min_gap_turns)),
        "--out-json",
        str(out_json),
    ]


# ============================================================================
# Decoupled Outer Certification (`should_trigger_outer_gate`)
# ============================================================================

@dataclasses.dataclass(frozen=True)
class OuterGateDecision:
    should_trigger: bool
    reasons: Tuple[str, ...]
    delta_t200_sci: float = 0.0
    delta_wr_pp: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "should_trigger": self.should_trigger,
            "reasons": list(self.reasons),
            "delta_t200_sci": round(self.delta_t200_sci, 3),
            "delta_wr_pp": round(self.delta_wr_pp, 3),
        }


def should_trigger_outer_gate(
    iteration: int,
    *,
    outer_gate_every: int = 15,
    last_gate_iteration: int = 0,
    rolling_t200_sci: Optional[float] = None,
    baseline_t200_sci: Optional[float] = None,
    rolling_wr: Optional[float] = None,
    baseline_wr: Optional[float] = None,
    sci_jump_threshold: float = 35.0,
    wr_jump_pp_threshold: float = 10.0,
    rolled_back: bool = False,
) -> OuterGateDecision:
    """Decide whether `pi_k` should be enqueued for an async N=36 Virgin Gate.

    Fires ONLY when:
      1. `(iteration - last_gate_iteration) >= outer_gate_every` (default 15), OR
      2. Rolling online `T200_Sci` jumps `>= +35.0` vs last gated baseline, OR
      3. Rolling online WR jumps `>= +10.0pp` (`+0.10`) vs last gated baseline.
    Never fires on rolled-back steps or micro-steps below thresholds.
    """
    if rolled_back or int(iteration) <= 0:
        return OuterGateDecision(False, ())

    reasons: List[str] = []
    it = int(iteration)
    every = int(outer_gate_every)
    last_it = int(last_gate_iteration)
    if every > 0 and it > last_it and (it - last_it) >= every:
        reasons.append(f"cadence_every_{every}(iter={it})")

    delta_sci = 0.0
    if rolling_t200_sci is not None and baseline_t200_sci is not None:
        delta_sci = float(rolling_t200_sci) - float(baseline_t200_sci)
        if math.isfinite(delta_sci) and delta_sci >= float(sci_jump_threshold) - 1e-9:
            reasons.append(f"t200_sci_jump(+{delta_sci:.1f}>=+{sci_jump_threshold:.1f})")

    delta_wr_pp = 0.0
    if rolling_wr is not None and baseline_wr is not None:
        delta_wr_pp = (float(rolling_wr) - float(baseline_wr)) * 100.0
        if math.isfinite(delta_wr_pp) and delta_wr_pp >= float(wr_jump_pp_threshold) - 1e-9:
            reasons.append(f"wr_jump(+{delta_wr_pp:.1f}pp>=+{wr_jump_pp_threshold:.1f}pp)")

    return OuterGateDecision(
        should_trigger=bool(reasons),
        reasons=tuple(reasons),
        delta_t200_sci=delta_sci,
        delta_wr_pp=delta_wr_pp,
    )


def _compute_linear_slope(values: Sequence[float]) -> Optional[float]:
    """Compute least-squares slope per step over a sequence of finite floats."""
    pts = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(pts)
    if n < 2:
        return None
    x_mean = (n - 1) / 2.0
    y_mean = sum(pts) / n
    denom = sum((i - x_mean) ** 2 for i in range(n))
    if denom <= 0.0:
        return 0.0
    num = sum((i - x_mean) * (pts[i] - y_mean) for i in range(n))
    return num / denom


def evaluate_outer_plateau(
    manifest: Mapping[str, Any],
    *,
    queue_path: Optional[Path] = None,
    auto_enqueue: bool = True,
) -> str:
    """Detect outer-gate proxy reward hacking and `d=128 -> d=256` capacity saturation.

    Returns:
      - `"FREEZE_SHAPING_AND_COUNCIL"` when proxy reward hacking is detected:
        `rolling_t200_sci_delta >= +20` while `outer_gate_net_wins <= 0` across `>= 2`
        consecutive outer gates.
      - `"ESCALATE_CAPACITY_D256"` when capacity saturation is detected:
        `accepted_updates >= 20` with flat `val_loss_slope > -1e-4` and
        `outer_gate_fail_streak >= 2`. Auto-enqueues a `d=256` Gate-0 probe in
        `runs/candidates.jsonl` (when `auto_enqueue=True`).
      - `"OK"` otherwise.
    """
    raw_gates = manifest.get("outer_gate_results")
    gate_list: List[Mapping[str, Any]] = (
        [g for g in raw_gates if isinstance(g, Mapping)] if isinstance(raw_gates, list) else []
    )

    # 1. Proxy reward hacking check: rolling_t200_sci_delta >= +20 while net_wins <= 0 across >= 2 consecutive gates
    hacking_detected = False
    if len(gate_list) >= 2:
        last_two = gate_list[-2:]
        all_hacking = True
        for g in last_two:
            sci_d = g.get(
                "rolling_t200_sci_delta",
                g.get("delta_t200_sci", manifest.get("rolling_t200_sci_delta")),
            )
            net_w = g.get("outer_gate_net_wins", g.get("net_wins"))
            if sci_d is None or net_w is None:
                all_hacking = False
                break
            if not (float(sci_d) >= 20.0 - 1e-9 and float(net_w) <= 0.0 + 1e-9):
                all_hacking = False
                break
        if all_hacking:
            hacking_detected = True

    if not hacking_detected:
        top_sci_delta = manifest.get("rolling_t200_sci_delta")
        top_net_wins = manifest.get("outer_gate_net_wins")
        streak_raw = manifest.get(
            "outer_gate_fail_streak",
            manifest.get(
                "outer_gate_no_win_streak",
                manifest.get("consecutive_outer_gates", 0),
            ),
        )
        if top_sci_delta is not None and top_net_wins is not None and int(streak_raw or 0) >= 2:
            if float(top_sci_delta) >= 20.0 - 1e-9 and float(top_net_wins) <= 0.0 + 1e-9:
                hacking_detected = True

    if hacking_detected:
        return "FREEZE_SHAPING_AND_COUNCIL"

    # 2. Capacity saturation check: accepted_updates >= 20, val_loss_slope > -1e-4, outer_gate_fail_streak >= 2
    accepted_updates = int(
        manifest.get("accepted_updates", manifest.get("accepted_steps", 0)) or 0
    )
    slope_raw = manifest.get("val_loss_slope")
    if slope_raw is None and isinstance(manifest.get("val_losses"), list):
        slope_raw = _compute_linear_slope(manifest["val_losses"])
    val_loss_slope: Optional[float] = None
    if slope_raw is not None:
        try:
            s_val = float(slope_raw)
            if math.isfinite(s_val):
                val_loss_slope = s_val
        except (TypeError, ValueError):
            val_loss_slope = None

    fail_streak = manifest.get("outer_gate_fail_streak")
    if fail_streak is None and gate_list:
        streak_cnt = 0
        for g in reversed(gate_list):
            nw = g.get("outer_gate_net_wins", g.get("net_wins"))
            promoted = g.get("promoted")
            passed = g.get("passed")
            failed = (
                (nw is not None and float(nw) <= 0.0 + 1e-9)
                or (promoted is False)
                or (passed is False)
            )
            if failed:
                streak_cnt += 1
            else:
                break
        fail_streak = streak_cnt
    fail_streak_int = int(fail_streak or 0)

    if accepted_updates >= 20 and val_loss_slope is not None and val_loss_slope > -1e-4 and fail_streak_int >= 2:
        if auto_enqueue:
            q_path = (
                Path(queue_path)
                if queue_path is not None
                else (Path(manifest["queue_path"]) if manifest.get("queue_path") else DEFAULT_QUEUE_PATH)
            )
            lineage_id = str(manifest.get("lineage_id", "online_rl"))
            cand_id = f"{lineage_id}_d256_gate0_probe"
            existing = fc_lab_coord.get_latest_candidates(q_path)
            if cand_id not in existing:
                fc_lab_coord.enqueue_candidate(
                    q_path,
                    candidate_id=cand_id,
                    checkpoint_path=str(manifest.get("current_cvfc", manifest.get("init_cvfc", ""))),
                    engine_sha256=str(manifest.get("engine_sha256", "v24_unverified")),
                    baseline_id=str(manifest.get("baseline_id", DEFAULT_BASELINE_ID)),
                    seed_panel="gate0_d256_probe",
                    state="queued_virgin",
                    owner=f"online_rl:{lineage_id}",
                    mechanism_tag="capacity_escalation_d256_gate0",
                    screen_metrics={
                        "d_model": 256,
                        "from_d_model": 128,
                        "accepted_updates": accepted_updates,
                        "val_loss_slope": round(val_loss_slope, 8),
                        "outer_gate_fail_streak": fail_streak_int,
                    },
                    note=(
                        f"Auto-enqueued d=128 -> d=256 Gate-0 probe after capacity saturation "
                        f"(accepted_updates={accepted_updates}, val_loss_slope={val_loss_slope:.6g}, "
                        f"outer_gate_fail_streak={fail_streak_int})"
                    ),
                )
        return "ESCALATE_CAPACITY_D256"

    return "OK"


# ============================================================================
# Persistent Actor Hot-Reload Tracker (Zero Cold-Boot Per Iteration)
# ============================================================================

@dataclasses.dataclass
class HotReloadState:
    version: int
    cvfc_path: str
    sha256: str
    curriculum_mix: Dict[str, Any] = dataclasses.field(default_factory=dict)
    updated_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


class HotReloadTracker:
    """Lightweight atomic pointer reader checked by persistent actor workers before every new game."""

    def __init__(self, pointer_path: Path) -> None:
        self.pointer_path = Path(pointer_path)
        self.current_version: int = -1
        self.current_sha256: str = ""
        self.current_cvfc: Optional[Path] = None
        self.current_mix: Dict[str, Any] = {}
        self.reload_count: int = 0

    def check_and_reload(self) -> bool:
        """Atomically detect and adopt updated `.cvfc` without restarting the worker process."""
        if not self.pointer_path.exists():
            return False
        try:
            data = json.loads(self.pointer_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        ver = int(data.get("policy_iter", data.get("version", -1)))
        sha = str(data.get("sha256", ""))
        cvfc_str = str(data.get("ckpt_path", data.get("cvfc_path", "")))
        if not cvfc_str:
            return False
        if ver != self.current_version or sha != self.current_sha256 or str(self.current_cvfc or "") != cvfc_str:
            self.current_version = ver
            self.current_sha256 = sha
            self.current_cvfc = Path(cvfc_str)
            self.current_mix = dict(data.get("curriculum_mix", {}))
            self.reload_count += 1
            return True
        return False


def publish_hot_reload_pointer(
    work_dir: Path,
    *,
    source_cvfc: Path,
    version: int,
    curriculum_mix: Mapping[str, Any],
    sha256: Optional[str] = None,
) -> HotReloadState:
    """Atomically publish immutable `ckpt_<sha12>.cvfc` + `latest.cvfc` symlink + `latest.json`."""
    hot_dir = work_dir / "hot_reload"
    hot_dir.mkdir(parents=True, exist_ok=True)
    latest_cvfc = hot_dir / "latest.cvfc"
    src = Path(source_cvfc)
    full_sha = sha256 or (sha256_file_full(src) if src.is_file() else "")
    sha12 = full_sha[:12] if full_sha else f"iter{int(version):04d}"
    immutable_cvfc = hot_dir / f"ckpt_{sha12}.cvfc"
    if src.is_file():
        if src.resolve() != immutable_cvfc.resolve():
            copy_file_atomic(src, immutable_cvfc)
        eff_cvfc = immutable_cvfc
        eff_sha = full_sha or sha256_file_full(immutable_cvfc)
        # Atomically update `latest.cvfc` symlink (legacy callers) to the immutable snapshot
        tmp_link = hot_dir / f".latest.cvfc.lnk.{os.getpid()}.{threading.get_ident()}"
        try:
            if tmp_link.exists() or tmp_link.is_symlink():
                tmp_link.unlink()
            os.symlink(immutable_cvfc.name, str(tmp_link))
            os.replace(str(tmp_link), str(latest_cvfc))
        except OSError:
            copy_file_atomic(immutable_cvfc, latest_cvfc)
    else:
        eff_cvfc = src
        eff_sha = full_sha

    state = HotReloadState(
        version=int(version),
        cvfc_path=str(eff_cvfc),
        sha256=eff_sha,
        curriculum_mix=dict(curriculum_mix),
        updated_at=utc_now_iso(),
    )
    payload = state.to_dict()
    payload["ckpt_path"] = str(eff_cvfc)
    payload["policy_iter"] = int(version)
    write_json_atomic(hot_dir / "latest.json", payload)
    return state


# ============================================================================
# Spot CPU Fleet & GPU Lease Manager (fc_lab_coord + Stockout Backfill)
# ============================================================================

def _gcloud_auth_args() -> List[str]:
    args = [f"--project={GCP_PROJECT}"]
    if GCP_ACCOUNT:
        args.append(f"--account={GCP_ACCOUNT}")
    return args


def _ssh_base(ip: str) -> List[str]:
    return [
        "ssh",
        "-n",
        "-i",
        SSH_KEY,
        "-o",
        "BatchMode=yes",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        "ControlMaster=auto",
        "-o",
        "ControlPersist=600",
        "-o",
        "ControlPath=/tmp/civ5_rl_ssh_%C",
        f"guido@{ip}",
    ]


def _scp_base() -> List[str]:
    return [
        "scp",
        "-q",
        "-i",
        SSH_KEY,
        "-o",
        "BatchMode=yes",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ControlMaster=auto",
        "-o",
        "ControlPersist=600",
        "-o",
        "ControlPath=/tmp/civ5_rl_ssh_%C",
    ]


def _scp_to_vm(
    local_path: Path,
    ip: str,
    remote_path: str,
    *,
    run_cmd_fn: Any = subprocess.run,
    timeout: float = SCP_TIMEOUT_SEC,
) -> None:
    """Upload a local file to `guido@{ip}:{remote_path}` via SCP."""
    src = Path(local_path)
    if not src.is_file():
        raise FileNotFoundError(f"SCP upload source not found: {src}")
    cmd = [*_scp_base(), str(src), f"guido@{ip}:{remote_path}"]
    proc = run_cmd_fn(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[:300]
        raise RuntimeError(f"SCP upload failed ({src.name} -> {ip}:{remote_path}, rc={proc.returncode}): {err}")


def _scp_from_vm(
    ip: str,
    remote_path: str,
    local_path: Path,
    *,
    run_cmd_fn: Any = subprocess.run,
    timeout: float = SCP_TIMEOUT_SEC,
) -> Path:
    """Atomically download `guido@{ip}:{remote_path}` to `local_path` (temp file + os.replace)."""
    dst = Path(local_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.parent / f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    cmd = [*_scp_base(), f"guido@{ip}:{remote_path}", str(tmp_path)]
    try:
        proc = run_cmd_fn(cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()[:300]
            raise RuntimeError(
                f"SCP download failed ({ip}:{remote_path} -> {dst}, rc={proc.returncode}): {err}"
            )
        if not tmp_path.is_file():
            raise RuntimeError(
                f"SCP download succeeded (rc=0) but destination temp file is missing: {tmp_path}"
            )
        os.replace(str(tmp_path), str(dst))
        return dst
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def critic_sidecar_path(cvfc_path: Union[str, Path]) -> Path:
    """Canonical sibling `.critic.pt` sidecar path for a `.cvfc` checkpoint."""
    return Path(f"{cvfc_path}.critic.pt")


def cleanup_remote_path(
    ip: str,
    remote_path: str,
    *,
    run_cmd_fn: Any = subprocess.run,
    timeout: float = SSH_TIMEOUT_SEC,
) -> bool:
    """Safely remove a verified remote shard/iteration directory on a Spot CPU or GPU VM."""
    raw = str(remote_path or "").strip()
    if not raw or not raw.startswith("/"):
        return False
    parts = [p for p in raw.split("/") if p]
    if ".." in parts or len(parts) < 3:
        return False
    norm = "/" + "/".join(parts)
    try:
        proc = run_cmd_fn(
            [*_ssh_base(ip), f"rm -rf -- {shlex.quote(norm)}"],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()[:200]
            print(f"[fc_online_rl] WARN: remote cleanup failed ({ip}:{norm}, rc={proc.returncode}): {err}", flush=True)
            return False
        return True
    except Exception as exc:
        print(f"[fc_online_rl] WARN: remote cleanup error ({ip}:{norm}): {type(exc).__name__}: {exc}", flush=True)
        return False


def wait_for_ssh_ready(
    ip: str,
    *,
    timeout_sec: float = SSH_READY_TIMEOUT_SEC,
    initial_backoff_sec: float = 2.0,
    max_backoff_sec: float = 8.0,
    run_cmd_fn: Any = subprocess.run,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> Tuple[bool, str]:
    """Poll `ssh ... true` with bounded backoff up to `timeout_sec` (default 90s)."""
    deadline = clock_fn() + max(1.0, float(timeout_sec))
    backoff = max(0.5, float(initial_backoff_sec))
    max_b = max(backoff, float(max_backoff_sec))
    last_err = ""
    while True:
        remaining = deadline - clock_fn()
        if remaining <= 0.0:
            break
        try:
            r = run_cmd_fn(
                [*_ssh_base(ip), "true"],
                capture_output=True,
                text=True,
                timeout=min(15.0, max(1.0, remaining)),
            )
            if r.returncode == 0:
                return True, ""
            last_err = (r.stderr or r.stdout or f"rc={r.returncode}").strip()[:160]
        except subprocess.TimeoutExpired:
            last_err = "ssh_probe_timeout"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"[:160]

        remaining = deadline - clock_fn()
        if remaining <= 0.0:
            break
        sleep_fn(min(backoff, remaining))
        backoff = min(max_b, backoff * 1.5)
    return False, f"sshd_readiness_timeout({timeout_sec:.0f}s): {last_err or 'unreachable'}"


def _default_vm_start(
    vm: VMNode,
    *,
    run_cmd_fn: Any = subprocess.run,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
    ssh_ready_timeout_sec: Optional[float] = None,
) -> Tuple[bool, str, str]:
    """Start a GCP VM via gcloud, resolve its internal VPC IP (or external fallback), and wait for sshd readiness."""
    eff_ssh_timeout = (
        float(ssh_ready_timeout_sec)
        if ssh_ready_timeout_sec is not None
        else (GPU_SSH_READY_TIMEOUT_SEC if vm.kind == "gpu" else SSH_READY_TIMEOUT_SEC)
    )
    acct_args = _gcloud_auth_args()
    try:
        r = run_cmd_fn(
            ["gcloud", "compute", "instances", "start", vm.name, f"--zone={vm.zone}", *acct_args, "--quiet"],
            capture_output=True,
            text=True,
            timeout=GCLOUD_START_TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired:
        return False, "", f"start_timeout({GCLOUD_START_TIMEOUT_SEC:.0f}s)"
    except Exception as exc:
        return False, "", f"{type(exc).__name__}: {exc}"
    if r.returncode != 0:
        return False, "", (r.stderr or r.stdout or "").strip()[:200]

    ip = ""
    try:
        for _ in range(30):
            try:
                d = run_cmd_fn(
                    [
                        "gcloud",
                        "compute",
                        "instances",
                        "describe",
                        vm.name,
                        f"--zone={vm.zone}",
                        *acct_args,
                        "--format=value(networkInterfaces[0].networkIP,networkInterfaces[0].accessConfigs[0].natIP)",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=GCLOUD_DESCRIBE_TIMEOUT_SEC,
                )
                parts = [tok.strip() for tok in (d.stdout or "").strip().split() if tok.strip()]
                cand_ip = parts[0] if parts else ""
                if cand_ip:
                    ip = cand_ip
                    break
            except subprocess.TimeoutExpired:
                pass
            sleep_fn(3)
        if not ip:
            _default_vm_stop(
                vm,
                run_cmd_fn=run_cmd_fn,
                max_attempts=2 if run_cmd_fn is subprocess.run else 1,
            )
            return False, "", "describe_ip_timeout"

        ssh_ok, ssh_err = wait_for_ssh_ready(
            ip,
            timeout_sec=eff_ssh_timeout,
            run_cmd_fn=run_cmd_fn,
            sleep_fn=sleep_fn,
            clock_fn=clock_fn,
        )
        if not ssh_ok:
            _default_vm_stop(
                vm,
                run_cmd_fn=run_cmd_fn,
                max_attempts=2 if run_cmd_fn is subprocess.run else 1,
            )
            return False, "", ssh_err
        return True, ip, ""
    except Exception as exc:
        _default_vm_stop(
            vm,
            run_cmd_fn=run_cmd_fn,
            max_attempts=2 if run_cmd_fn is subprocess.run else 1,
        )
        return False, "", f"{type(exc).__name__}: {exc}"


def _default_vm_stop(
    vm: VMNode,
    *,
    run_cmd_fn: Any = subprocess.run,
    max_attempts: int = 2,
) -> bool:
    """Stop a GCP VM with explicit timeout and 1 retry."""
    cmd = [
        "gcloud",
        "compute",
        "instances",
        "stop",
        vm.name,
        f"--zone={vm.zone}",
        *_gcloud_auth_args(),
        "--quiet",
    ]
    attempts = max(1, int(max_attempts))
    for attempt in range(attempts):
        try:
            r = run_cmd_fn(cmd, capture_output=True, text=True, timeout=GCLOUD_STOP_TIMEOUT_SEC)
            if r.returncode == 0:
                return True
        except Exception:
            pass
        if attempt + 1 < attempts:
            time.sleep(2.0)
    return False


def _default_vm_delete(vm: VMNode, *, run_cmd_fn: Any = subprocess.run) -> bool:
    """Unconditionally delete a temporary burst GCP VM and confirm NOT_FOUND."""
    cmd = [
        "gcloud",
        "compute",
        "instances",
        "delete",
        vm.name,
        f"--zone={vm.zone}",
        *_gcloud_auth_args(),
        "--quiet",
    ]
    deleted = False
    for attempt in range(2):
        try:
            r = run_cmd_fn(cmd, capture_output=True, text=True, timeout=GCLOUD_STOP_TIMEOUT_SEC)
            if r.returncode == 0 or "not found" in (r.stderr or "").lower():
                deleted = True
                break
        except Exception:
            pass
        if attempt == 0:
            time.sleep(2.0)
    if deleted:
        desc_cmd = [
            "gcloud",
            "compute",
            "instances",
            "describe",
            vm.name,
            f"--zone={vm.zone}",
            *_gcloud_auth_args(),
            "--format=value(status)",
        ]
        for _ in range(30):
            try:
                d = run_cmd_fn(desc_cmd, capture_output=True, text=True, timeout=GCLOUD_DESCRIBE_TIMEOUT_SEC)
                if d.returncode != 0:
                    break
            except Exception:
                break
            time.sleep(2.0)
    return deleted


def _create_l4_burst_vm(
    burst_name: str,
    *,
    candidates: Sequence[Tuple[str, str, float, bool]] = L4_BURST_CANDIDATES,
    ssh_pub_key_path: str = SSH_PUB_KEY,
    run_cmd_fn: Any = subprocess.run,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> Tuple[bool, Optional[VMNode], str, str]:
    """Provision a temporary multi-zone L4 burst VM when `civ5-rl-gpu-v2` hits Spot stockout."""
    pub_p = Path(ssh_pub_key_path)
    if not pub_p.is_file():
        return False, None, "", f"missing_ssh_pub_key({ssh_pub_key_path})"
    pubkey = pub_p.read_text(encoding="utf-8").strip()
    acct_args = _gcloud_auth_args()
    errors: List[str] = []

    for zone, mtype, rate_hr, is_spot in candidates:
        pm_tag = "SPOT" if is_spot else "STD"
        print(
            f"[fc_online_rl] Trying {pm_tag} L4 burst {burst_name} ({mtype}, ${rate_hr:.2f}/hr) in {zone}...",
            flush=True,
        )
        create_cmd = [
            "gcloud",
            "compute",
            "instances",
            "create",
            burst_name,
            f"--zone={zone}",
            *acct_args,
            f"--machine-type={mtype}",
            "--maintenance-policy=TERMINATE",
            "--image-family=pytorch-2-9-cu129-ubuntu-2404-nvidia-580",
            "--image-project=deeplearning-platform-release",
            "--boot-disk-auto-delete",
            "--boot-disk-size=100GB",
            "--boot-disk-type=pd-balanced",
            "--labels=civ5-managed=burst",
            f"--metadata=ssh-keys=guido:{pubkey}",
            "--quiet",
        ]
        if is_spot:
            create_cmd.extend(["--provisioning-model=SPOT", "--instance-termination-action=DELETE"])
        try:
            r = run_cmd_fn(create_cmd, capture_output=True, text=True, timeout=GCLOUD_START_TIMEOUT_SEC)
        except Exception as exc:
            errors.append(f"{zone}/{mtype}:create_exc:{exc}")
            continue
        if r.returncode != 0:
            err_tail = (r.stderr or r.stdout or "").strip()[:160]
            errors.append(f"{zone}/{mtype}:{err_tail}")
            continue

        vcpus = int(mtype.rsplit("-", 1)[-1]) if mtype.rsplit("-", 1)[-1].isdigit() else 8
        burst_node = VMNode(
            name=burst_name,
            zone=zone,
            vcpus=vcpus,
            threads_per_core=2,
            hourly_usd=float(rate_hr),
            kind="gpu",
            machine_type=mtype,
            is_burst=True,
        )
        # Resolve IP and verify sshd + nvidia-smi readiness; delete unconditionally on failure
        ip = ""
        try:
            for _ in range(40):
                d = run_cmd_fn(
                    [
                        "gcloud",
                        "compute",
                        "instances",
                        "describe",
                        burst_name,
                        f"--zone={zone}",
                        *acct_args,
                        "--format=value(networkInterfaces[0].networkIP,networkInterfaces[0].accessConfigs[0].natIP)",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=GCLOUD_DESCRIBE_TIMEOUT_SEC,
                )
                parts = [tok.strip() for tok in (d.stdout or "").strip().split() if tok.strip()]
                cand_ip = parts[0] if parts else ""
                if cand_ip:
                    ip = cand_ip
                    break
                sleep_fn(3.0)
            if not ip:
                raise RuntimeError("describe_ip_timeout")
            ssh_ok, ssh_err = wait_for_ssh_ready(
                ip,
                timeout_sec=180.0,
                run_cmd_fn=run_cmd_fn,
                sleep_fn=sleep_fn,
                clock_fn=clock_fn,
            )
            if not ssh_ok:
                raise RuntimeError(ssh_err)
            gpu_ready = False
            gpu_deadline = clock_fn() + 180.0
            while clock_fn() < gpu_deadline:
                chk = run_cmd_fn(
                    [*_ssh_base(ip), "nvidia-smi -L >/dev/null"],
                    capture_output=True,
                    text=True,
                    timeout=20.0,
                )
                if chk.returncode == 0:
                    gpu_ready = True
                    break
                sleep_fn(4.0)
            if not gpu_ready:
                raise RuntimeError("nvidia_smi_readiness_timeout(180s)")
            print(f"[fc_online_rl] L4 burst VM {burst_name} ({mtype}, {zone}, {ip}) ready!", flush=True)
            return True, burst_node, ip, ""
        except Exception as exc:
            print(
                f"[fc_online_rl] L4 burst VM {burst_name} ({zone}) failed readiness ({exc}); deleting immediately...",
                flush=True,
            )
            _default_vm_delete(burst_node, run_cmd_fn=run_cmd_fn)
            errors.append(f"{zone}/{mtype}:ready_err:{exc}")
            continue

    return False, None, "", f"all_l4_burst_zones_failed({len(errors)}): {'; '.join(errors[:3])}"


def build_burst_gpu_create_cmd(
    name: str,
    zone: str,
    *,
    machine_type: str = "g2-standard-16",
    accelerator: str = "type=nvidia-l4,count=1",
    image_family: str = "pytorch-latest-gpu",
    image_project: str = "deeplearning-platform-release",
    boot_disk_size_gb: int = 100,
    boot_disk_type: str = "pd-balanced",
    provisioning_model: str = "SPOT",
    labels: Optional[Mapping[str, str]] = None,
    extra_args: Sequence[str] = (),
) -> List[str]:
    """Build a safe disposable burst GPU `gcloud compute instances create` command.

    Always enforces:
      - `--instance-termination-action=DELETE` (preempted burst VMs self-delete; zero leaked disks)
      - `--boot-disk-auto-delete` (boot disk auto-deletes with the instance)
      - `--labels=civ5-managed=burst` (tag for burst lifecycle auditing/cleanup)
    """
    vm_name = str(name or "").strip()
    vm_zone = str(zone or "").strip()
    if not vm_name or not vm_zone:
        raise ValueError("Burst GPU VM name and zone must both be non-empty.")

    merged_labels: Dict[str, str] = {"civ5-managed": "burst"}
    if labels:
        for k, v in labels.items():
            ks = str(k).strip()
            vs = str(v).strip()
            if ks:
                merged_labels[ks] = vs
    merged_labels["civ5-managed"] = "burst"
    labels_arg = ",".join(f"{k}={merged_labels[k]}" for k in sorted(merged_labels.keys()))

    cmd: List[str] = [
        "gcloud",
        "compute",
        "instances",
        "create",
        vm_name,
        f"--zone={vm_zone}",
        *_gcloud_auth_args(),
        f"--machine-type={machine_type}",
        f"--provisioning-model={provisioning_model}",
        "--instance-termination-action=DELETE",
        "--boot-disk-auto-delete",
        f"--boot-disk-size={max(20, int(boot_disk_size_gb))}GB",
        f"--boot-disk-type={boot_disk_type}",
        f"--labels={labels_arg}",
    ]
    if accelerator:
        cmd.append(f"--accelerator={accelerator}")
        cmd.append("--maintenance-policy=TERMINATE")
    if image_family:
        cmd.append(f"--image-family={image_family}")
    if image_project:
        cmd.append(f"--image-project={image_project}")
    cmd.extend(str(a) for a in extra_args if str(a).strip())
    cmd.append("--quiet")
    return cmd


def create_burst_gpu_vm_claimed(
    name: str,
    zone: str,
    *,
    owner: str,
    claims_dir: Path = DEFAULT_CLAIMS_DIR,
    lease_ttl_sec: float = 1800.0,
    pid: Optional[int] = None,
    note: str = "",
    run_cmd_fn: Optional[Callable[..., subprocess.CompletedProcess]] = None,
    timeout: float = GCLOUD_START_TIMEOUT_SEC,
    **create_kwargs: Any,
) -> Tuple[bool, str]:
    """Claim-before-create burst GPU launcher enforcing atomic lease + auto-delete flags.

    Acquires an `fc_lab_coord` lease BEFORE invoking `gcloud compute instances create`
    and releases the claim immediately if creation fails.
    """
    ok_claim = fc_lab_coord.claim_resource(
        claims_dir,
        name,
        owner=owner,
        ttl_sec=max(120.0, float(lease_ttl_sec)),
        pid=os.getpid() if pid is None else int(pid),
        note=note or f"burst_gpu:{owner}",
    )
    if not ok_claim:
        return False, f"claim_denied({name})"

    cmd = build_burst_gpu_create_cmd(name, zone, **create_kwargs)
    runner = run_cmd_fn or subprocess.run
    try:
        proc = runner(cmd, capture_output=True, text=True, timeout=float(timeout))
        if int(getattr(proc, "returncode", 1)) == 0:
            return True, ""
        err = (getattr(proc, "stderr", "") or getattr(proc, "stdout", "") or "").strip()[:240]
        fc_lab_coord.release_claim(claims_dir, name, owner=owner)
        return False, err or f"rc={getattr(proc, 'returncode', 1)}"
    except Exception as exc:
        fc_lab_coord.release_claim(claims_dir, name, owner=owner)
        return False, f"{type(exc).__name__}: {exc}"


def parse_cpu_vm_spec(
    spec: Union[int, str, Sequence[str]],
    fleet: Sequence[VMNode] = DEFAULT_CPU_FLEET,
) -> Tuple[int, List[VMNode]]:
    """Parse `--cpu-vms` as either a count (`'4'`) or comma-separated VM names."""
    by_name = {vm.name: vm for vm in fleet}
    if isinstance(spec, int):
        count = max(0, min(spec, len(fleet)))
        return count, list(fleet)
    if isinstance(spec, str):
        s = spec.strip()
        if not s:
            return 0, list(fleet)
        if s.isdigit():
            count = max(0, min(int(s), len(fleet)))
            return count, list(fleet)
        names = [p.strip() for p in s.split(",") if p.strip()]
    else:
        names = [str(p).strip() for p in spec if str(p).strip()]

    preferred: List[VMNode] = []
    seen = set()
    for raw in names:
        if ":" in raw:
            nm, zn = raw.split(":", 1)
            node = by_name.get(nm) or VMNode(nm, zn)
        else:
            node = by_name.get(raw) or VMNode(raw, "us-central1-a")
        if node.name not in seen:
            preferred.append(node)
            seen.add(node.name)
    # Explicit VM shard list: do NOT append other fleet nodes so sibling arms NEVER steal each other's VMs!
    return len(preferred), preferred


def parse_gpu_vm_spec(spec: str) -> Optional[VMNode]:
    s = str(spec or "").strip()
    if not s or s.lower() in ("none", "local"):
        return None
    if s.lower() in ("burst_l4", "burst-l4", "l4_burst", "l4-burst"):
        return VMNode(name="burst_l4", zone="auto", vcpus=12, threads_per_core=2, hourly_usd=0.38, kind="gpu", is_burst=True)
    if ":" in s:
        name, zone = s.split(":", 1)
        base = DEFAULT_GPU_VMS.get(name)
        if base is not None:
            return dataclasses.replace(base, zone=zone)
        return VMNode(name=name, zone=zone, vcpus=12, threads_per_core=2, hourly_usd=DEFAULT_GPU_VM_HOURLY_USD, kind="gpu")
    if s in DEFAULT_GPU_VMS:
        return DEFAULT_GPU_VMS[s]
    return VMNode(name=s, zone="us-central1-a", vcpus=12, threads_per_core=2, hourly_usd=DEFAULT_GPU_VM_HOURLY_USD, kind="gpu")


VMStartFn = Callable[[VMNode], Tuple[bool, str, str]]
VMStopFn = Callable[[VMNode], bool]


def _has_other_sibling_claims(
    claims_dir: Path,
    *,
    exclude_owner: str,
    active_claims: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> bool:
    """Return True if any other active sibling `online_rl` / `arch_factorial` claim exists."""
    claims = (
        active_claims
        if active_claims is not None
        else fc_lab_coord.list_active_claims(claims_dir, purge_expired=True)
    )
    for rec in claims.values():
        other_owner = str(rec.get("owner", "") or "")
        other_note = str(rec.get("note", "") or "")
        if not other_owner or other_owner == exclude_owner:
            continue
        low_owner = other_owner.lower()
        low_note = other_note.lower()
        if (
            low_owner.startswith("online_rl:")
            or "arch_factorial" in low_owner
            or "online_rl" in low_owner
            or "arch_factorial" in low_note
            or "online_rl" in low_note
        ):
            return True
    return False


def _probe_running_vm_ip(
    vm: VMNode,
    *,
    run_cmd_fn: Any = subprocess.run,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> Tuple[bool, str]:
    """Return `(True, ip)` iff `vm` is already RUNNING with a live internal VPC IP (or natIP fallback) and sshd."""
    acct_args = _gcloud_auth_args()
    try:
        d = run_cmd_fn(
            [
                "gcloud",
                "compute",
                "instances",
                "describe",
                vm.name,
                f"--zone={vm.zone}",
                *acct_args,
                "--format=value(status,networkInterfaces[0].networkIP,networkInterfaces[0].accessConfigs[0].natIP)",
            ],
            capture_output=True,
            text=True,
            timeout=GCLOUD_DESCRIBE_TIMEOUT_SEC,
        )
    except Exception:
        return False, ""
    if d.returncode != 0:
        return False, ""
    parts = [tok.strip() for tok in (d.stdout or "").strip().split() if tok.strip()]
    if len(parts) < 2 or parts[0].upper() != "RUNNING":
        return False, ""
    ip = parts[1]
    if not ip:
        return False, ""
    ssh_ok, _ = wait_for_ssh_ready(
        ip,
        timeout_sec=15.0,
        run_cmd_fn=run_cmd_fn,
        sleep_fn=sleep_fn,
        clock_fn=clock_fn,
    )
    return (True, ip) if ssh_ok else (False, "")


class SpotFleetManager:
    """Manages atomic `fc_lab_coord` leases, Spot stockout backfill, and unconditional VM teardown."""

    def __init__(
        self,
        *,
        owner: str,
        claims_dir: Path = DEFAULT_CLAIMS_DIR,
        lease_ttl_sec: float = 1800.0,
        pid: Optional[int] = None,
        vm_start_fn: Optional[VMStartFn] = None,
        vm_stop_fn: Optional[VMStopFn] = None,
        burst_l4_create_fn: Optional[Callable[[str], Tuple[bool, Optional[VMNode], str, str]]] = None,
        enable_gpu_fallback: Optional[bool] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        dry_run: bool = False,
    ) -> None:
        self.owner = owner
        self.claims_dir = Path(claims_dir)
        self.lease_ttl_sec = max(120.0, float(lease_ttl_sec))
        self.pid = os.getpid() if pid is None else int(pid)
        self.vm_start_fn: VMStartFn = vm_start_fn or _default_vm_start
        self.vm_stop_fn: VMStopFn = vm_stop_fn or _default_vm_stop
        self.burst_l4_create_fn = burst_l4_create_fn
        self.enable_gpu_fallback: Optional[bool] = enable_gpu_fallback
        self.sleep_fn: Callable[[float], None] = sleep_fn
        self.dry_run = bool(dry_run)

        self._lock = threading.RLock()
        self._heartbeat_stop_event = threading.Event()
        self._heartbeat_thread: Optional[threading.Thread] = None
        self.lease_heartbeat_count: int = 0

        self.active_cpu_vms: Dict[str, Dict[str, Any]] = {}
        self.active_gpu_vm: Optional[Dict[str, Any]] = None
        self.shared_gpu_node: Optional[VMNode] = None
        self.claimed_nodes: Dict[str, VMNode] = {}
        self.started_nodes: Dict[str, VMNode] = {}
        self.burst_nodes: Dict[str, VMNode] = {}
        self.stocked_out: List[str] = []
        self.stopped_vms: List[str] = []
        self.deleted_burst_vms: List[str] = []
        self.released_claims: List[str] = []

    def _stop_failed_boot_vm_if_needed(self, vm: VMNode, err: str) -> bool:
        """Stop a VM immediately before releasing its claim if boot timed out after `instances start`."""
        low = str(err or "").lower()
        is_post_start_boot_failure = any(
            tok in low
            for tok in (
                "describe_ip_timeout",
                "sshd_readiness_timeout",
                "ssh_ready_timeout",
                "ssh_timeout",
                "boot_timeout",
            )
        )
        if not is_post_start_boot_failure:
            return False
        # `_default_vm_start` already invokes `_default_vm_stop`; only call `self.vm_stop_fn`
        # if a custom `vm_start_fn` or custom `vm_stop_fn` is wired.
        if self.vm_start_fn is _default_vm_start and self.vm_stop_fn is _default_vm_stop:
            return True
        try:
            stopped = bool(self.vm_stop_fn(vm))
            if stopped and vm.name not in self.stopped_vms:
                self.stopped_vms.append(vm.name)
            return stopped
        except Exception:
            return False

    def acquire_and_start_cpu_fleet(
        self,
        desired_count: int,
        candidate_pool: Sequence[VMNode],
        *,
        note: str = "",
    ) -> List[Dict[str, Any]]:
        """Claim and boot `desired_count` Spot CPU VMs in parallel waves (auto-backfilling stockouts)."""
        if desired_count <= 0:
            return []

        remaining_candidates = [vm for vm in candidate_pool if vm.name not in self.active_cpu_vms]
        if self.dry_run:
            for vm in remaining_candidates:
                if len(self.active_cpu_vms) >= desired_count:
                    break
                if vm.name in self.active_cpu_vms:
                    continue
                ok_claim = fc_lab_coord.claim_resource(
                    self.claims_dir,
                    vm.name,
                    owner=self.owner,
                    ttl_sec=self.lease_ttl_sec,
                    pid=self.pid,
                    note=note or f"online_rl_cpu:{self.owner}",
                )
                if not ok_claim:
                    continue
                self.claimed_nodes[vm.name] = vm
                info = {
                    "node": vm,
                    "name": vm.name,
                    "zone": vm.zone,
                    "ip": "127.0.0.1",
                    "worker_cap": vm.physical_cores,
                    "started_ts": time.time(),
                }
                self.active_cpu_vms[vm.name] = info
                self.started_nodes[vm.name] = vm
            return list(self.active_cpu_vms.values())

        # Parallel wave boot: start up to `needed` VMs concurrently so 11 VMs boot in ~60s instead of 15+ min.
        # In live GCP mode cap at 2 waves (primary shard + 1 backfill wave) once at least 1 VM is active
        # so timed-out backfill VMs never stall training startup for 20+ minutes.
        is_live_default = self.vm_start_fn is _default_vm_start
        max_waves = 2 if is_live_default else 100
        cursor = 0
        wave = 0
        while len(self.active_cpu_vms) < desired_count and cursor < len(remaining_candidates):
            if wave >= max_waves and len(self.active_cpu_vms) > 0:
                break
            needed = desired_count - len(self.active_cpu_vms)
            wave_vms: List[VMNode] = []
            while cursor < len(remaining_candidates) and len(wave_vms) < needed:
                vm = remaining_candidates[cursor]
                cursor += 1
                if vm.name in self.active_cpu_vms:
                    continue
                ok_claim = fc_lab_coord.claim_resource(
                    self.claims_dir,
                    vm.name,
                    owner=self.owner,
                    ttl_sec=self.lease_ttl_sec,
                    pid=self.pid,
                    note=note or f"online_rl_cpu:{self.owner}",
                )
                if not ok_claim:
                    continue
                with self._lock:
                    self.claimed_nodes[vm.name] = vm
                wave_vms.append(vm)
            if not wave_vms:
                break
            wave += 1

            def _boot_one(vm_node: VMNode) -> Tuple[VMNode, bool, str, str]:
                try:
                    ok_s, ip_s, err_s = self.vm_start_fn(vm_node)
                    return vm_node, bool(ok_s), str(ip_s or ""), str(err_s or "")
                except Exception as exc:
                    return vm_node, False, "", f"{type(exc).__name__}: {exc}"

            if len(wave_vms) == 1:
                results = [_boot_one(wave_vms[0])]
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, len(wave_vms))) as pool:
                    results = list(pool.map(_boot_one, wave_vms))

            for vm, ok_start, ip, err in results:
                if not ok_start:
                    self._stop_failed_boot_vm_if_needed(vm, err)
                    with self._lock:
                        self.stocked_out.append(f"{vm.name}:{err or 'stockout'}")
                    fc_lab_coord.release_claim(self.claims_dir, vm.name, owner=self.owner)
                    with self._lock:
                        self.claimed_nodes.pop(vm.name, None)
                    continue
                info = {
                    "node": vm,
                    "name": vm.name,
                    "zone": vm.zone,
                    "ip": ip,
                    "worker_cap": vm.physical_cores,
                    "started_ts": time.time(),
                }
                with self._lock:
                    self.started_nodes[vm.name] = vm
                    self.active_cpu_vms[vm.name] = info

        return list(self.active_cpu_vms.values())

    def _gpu_fallback_enabled(self) -> bool:
        if self.enable_gpu_fallback is not None:
            return bool(self.enable_gpu_fallback)
        return (self.vm_start_fn is _default_vm_start) or (self.burst_l4_create_fn is not None)

    @staticmethod
    def _is_resource_not_ready_err(err: str) -> bool:
        low = str(err or "").lower()
        return ("resource_not_ready" in low) or ("is not ready" in low)

    def _start_gpu_vm_with_not_ready_retry(
        self,
        gpu_vm: VMNode,
        *,
        max_retries: int = GPU_NOT_READY_MAX_RETRIES,
        backoff_sec: float = GPU_NOT_READY_BACKOFF_SEC,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ) -> Tuple[bool, str, str]:
        """Start a GPU VM, retrying up to `max_retries` times on GCP RESOURCE_NOT_READY (stop->start race)."""
        eff_sleep = sleep_fn or self.sleep_fn
        ok_start, ip, err = self.vm_start_fn(gpu_vm)
        retries = max(0, int(max_retries))
        for retry_idx in range(1, retries + 1):
            if ok_start or not self._is_resource_not_ready_err(err):
                break
            print(
                f"[fc_online_rl] GPU VM {gpu_vm.name} ({gpu_vm.zone}) returned RESOURCE_NOT_READY ({err}); "
                f"retrying ({retry_idx}/{retries}) in {backoff_sec:.0f}s before fallback...",
                flush=True,
            )
            eff_sleep(float(backoff_sec))
            ok_start, ip, err = self.vm_start_fn(gpu_vm)
        return ok_start, ip, err

    def acquire_and_start_gpu(self, gpu_vm: Optional[VMNode], *, note: str = "") -> Optional[Dict[str, Any]]:
        """Claim and boot the lineage's warm GPU learner VM."""
        if gpu_vm is None:
            return None
        burst_create = self.burst_l4_create_fn or _create_l4_burst_vm
        if gpu_vm.name in ("burst_l4", "burst-l4") and not self.dry_run and self._gpu_fallback_enabled():
            short_tag = hashlib.sha256(f"{self.owner}:{self.pid}:{time.time_ns()}".encode("utf-8")).hexdigest()[:6]
            burst_name = f"civ5-rl-l4-burst-{short_tag}"
            print(f"[fc_online_rl] Provisioning dedicated Spot L4 burst VM {burst_name}...", flush=True)
            b_ok, b_node, b_ip, b_err = burst_create(burst_name)
            if not b_ok or b_node is None:
                raise RuntimeError(f"Failed to provision Spot L4 burst VM {burst_name}: {b_err}")
            fc_lab_coord.claim_resource(
                self.claims_dir,
                b_node.name,
                owner=self.owner,
                ttl_sec=self.lease_ttl_sec,
                pid=self.pid,
                note=f"burst_l4:{note or self.owner}",
            )
            self.claimed_nodes[b_node.name] = b_node
            self.burst_nodes[b_node.name] = b_node
            self.started_nodes[b_node.name] = b_node
            self.active_gpu_vm = {
                "node": b_node,
                "name": b_node.name,
                "zone": b_node.zone,
                "ip": b_ip,
                "is_burst": True,
                "started_ts": time.time(),
            }
            self.start_lease_heartbeat()
            return self.active_gpu_vm
        ok_claim = fc_lab_coord.claim_resource(
            self.claims_dir,
            gpu_vm.name,
            owner=self.owner,
            ttl_sec=self.lease_ttl_sec,
            pid=self.pid,
            note=note or f"online_rl_gpu:{self.owner}",
        )
        if not ok_claim:
            raise RuntimeError(f"GPU VM {gpu_vm.name!r} is already claimed by another track.")
        self.claimed_nodes[gpu_vm.name] = gpu_vm

        if self.dry_run:
            self.started_nodes[gpu_vm.name] = gpu_vm
            self.active_gpu_vm = {
                "node": gpu_vm,
                "name": gpu_vm.name,
                "zone": gpu_vm.zone,
                "ip": "127.0.0.1",
                "started_ts": time.time(),
            }
            return self.active_gpu_vm

        ok_start, ip, err = self._start_gpu_vm_with_not_ready_retry(gpu_vm)
        if not ok_start:
            self._stop_failed_boot_vm_if_needed(gpu_vm, err)
            # Automatic GPU Spot stockout fallback covering BOTH A100 learners (`civ5-rl-learner*`)
            # and L4 (`civ5-rl-gpu-v2`): A100 learners first try `civ5-rl-gpu-v2`, then multi-zone `burst_l4`.
            is_a100_learner = gpu_vm.name == "civ5-rl-learner" or gpu_vm.name.startswith("civ5-rl-learner-")
            is_l4_v2 = gpu_vm.name == "civ5-rl-gpu-v2"
            if self._gpu_fallback_enabled() and (is_a100_learner or is_l4_v2):
                self.stocked_out.append(f"{gpu_vm.name}:{err or 'stockout'}")
                if is_a100_learner:
                    v2_node = DEFAULT_GPU_VMS.get("civ5-rl-gpu-v2")
                    if v2_node is not None:
                        print(
                            f"[fc_online_rl] Primary {gpu_vm.name} ({gpu_vm.zone}) unavailable ({err}); "
                            f"trying fallback L4 VM {v2_node.name} ({v2_node.zone})...",
                            flush=True,
                        )
                        ok_v2_claim = fc_lab_coord.claim_resource(
                            self.claims_dir,
                            v2_node.name,
                            owner=self.owner,
                            ttl_sec=self.lease_ttl_sec,
                            pid=self.pid,
                            note=f"l4_fallback_from_{gpu_vm.name}:{note or self.owner}",
                        )
                        if ok_v2_claim:
                            self.claimed_nodes[v2_node.name] = v2_node
                            v2_ok, v2_ip, v2_err = self._start_gpu_vm_with_not_ready_retry(v2_node)
                            if v2_ok:
                                fc_lab_coord.release_claim(self.claims_dir, gpu_vm.name, owner=self.owner)
                                self.claimed_nodes.pop(gpu_vm.name, None)
                                self.started_nodes[v2_node.name] = v2_node
                                self.active_gpu_vm = {
                                    "node": v2_node,
                                    "name": v2_node.name,
                                    "zone": v2_node.zone,
                                    "ip": v2_ip,
                                    "is_burst": bool(v2_node.is_burst),
                                    "fallback_from": gpu_vm.name,
                                    "started_ts": time.time(),
                                }
                                self.start_lease_heartbeat()
                                return self.active_gpu_vm
                            self._stop_failed_boot_vm_if_needed(v2_node, v2_err)
                            self.stocked_out.append(f"{v2_node.name}:{v2_err or 'stockout'}")
                            fc_lab_coord.release_claim(self.claims_dir, v2_node.name, owner=self.owner)
                            self.claimed_nodes.pop(v2_node.name, None)
                            err = f"{err} | l4_v2_fallback_failed: {v2_err}"
                        else:
                            err = f"{err} | l4_v2_fallback_skipped: already_claimed"

                short_tag = hashlib.sha256(f"{self.owner}:{self.pid}:{time.time_ns()}".encode("utf-8")).hexdigest()[:6]
                burst_name = f"civ5-rl-l4-burst-{short_tag}"
                print(
                    f"[fc_online_rl] Primary {gpu_vm.name} ({gpu_vm.zone}) unavailable; "
                    f"falling back to temporary multi-zone L4 burst VM {burst_name}...",
                    flush=True,
                )
                b_ok, b_node, b_ip, b_err = burst_create(burst_name)
                if b_ok and b_node is not None:
                    # Release unused primary GPU claim so sibling tracks are not blocked.
                    fc_lab_coord.release_claim(self.claims_dir, gpu_vm.name, owner=self.owner)
                    self.claimed_nodes.pop(gpu_vm.name, None)
                    fc_lab_coord.claim_resource(
                        self.claims_dir,
                        b_node.name,
                        owner=self.owner,
                        ttl_sec=self.lease_ttl_sec,
                        pid=self.pid,
                        note=f"burst_l4:{note or self.owner}",
                    )
                    self.claimed_nodes[b_node.name] = b_node
                    self.burst_nodes[b_node.name] = b_node
                    self.started_nodes[b_node.name] = b_node
                    self.active_gpu_vm = {
                        "node": b_node,
                        "name": b_node.name,
                        "zone": b_node.zone,
                        "ip": b_ip,
                        "is_burst": True,
                        "fallback_from": gpu_vm.name,
                        "started_ts": time.time(),
                    }
                    self.start_lease_heartbeat()
                    return self.active_gpu_vm
                err = f"{err} | burst_fallback_failed: {b_err}"
            fc_lab_coord.release_claim(self.claims_dir, gpu_vm.name, owner=self.owner)
            self.claimed_nodes.pop(gpu_vm.name, None)
            raise RuntimeError(f"Failed to start GPU VM {gpu_vm.name} ({gpu_vm.zone}): {err}")

        self.started_nodes[gpu_vm.name] = gpu_vm
        self.active_gpu_vm = {
            "node": gpu_vm,
            "name": gpu_vm.name,
            "zone": gpu_vm.zone,
            "ip": ip,
            "is_burst": bool(gpu_vm.is_burst),
            "started_ts": time.time(),
        }
        self.start_lease_heartbeat()
        return self.active_gpu_vm

    def recover_preempted_gpu_vm(
        self,
        *,
        note: str = "",
        prefer_fallback_burst: bool = False,
    ) -> Dict[str, Any]:
        """Restart a preempted Spot GPU VM in-place, or fall back to a Spot L4 burst VM (Bug #42)."""
        cur = self.active_gpu_vm
        if cur is None:
            raise RuntimeError("Cannot recover GPU VM: no active GPU VM claimed.")
        node: VMNode = cur["node"]
        if self.dry_run:
            return cur
        print(
            f"[fc_online_rl] GPU VM {node.name} ({node.zone}) unreachable; attempting Spot preemption recovery"
            f"{' (preferring fallback burst after repeated preemption)' if prefer_fallback_burst else ''}...",
            flush=True,
        )
        err = "repeated_preemption_skipped_inplace_restart"
        if not (prefer_fallback_burst and self._gpu_fallback_enabled()):
            ok_start, ip, err = self._start_gpu_vm_with_not_ready_retry(node)
            if ok_start and ip:
                self.started_nodes[node.name] = node
                self.active_gpu_vm = {
                    "node": node,
                    "name": node.name,
                    "zone": node.zone,
                    "ip": ip,
                    "is_burst": bool(node.is_burst),
                    "started_ts": time.time(),
                }
                return self.active_gpu_vm

        self._stop_failed_boot_vm_if_needed(node, err)
        if self._gpu_fallback_enabled():
            burst_create = self.burst_l4_create_fn or _create_l4_burst_vm
            short_tag = hashlib.sha256(f"{self.owner}:{self.pid}:{time.time_ns()}".encode("utf-8")).hexdigest()[:6]
            burst_name = f"civ5-rl-l4-burst-{short_tag}"
            print(
                f"[fc_online_rl] Primary {node.name} restart failed ({err}); "
                f"falling back to Spot L4 burst VM {burst_name}...",
                flush=True,
            )
            b_ok, b_node, b_ip, b_err = burst_create(burst_name)
            if b_ok and b_node is not None and b_ip:
                fc_lab_coord.release_claim(self.claims_dir, node.name, owner=self.owner)
                self.claimed_nodes.pop(node.name, None)
                self.started_nodes.pop(node.name, None)
                fc_lab_coord.claim_resource(
                    self.claims_dir,
                    b_node.name,
                    owner=self.owner,
                    ttl_sec=self.lease_ttl_sec,
                    pid=self.pid,
                    note=f"burst_l4_recovery:{note or self.owner}",
                )
                self.claimed_nodes[b_node.name] = b_node
                self.burst_nodes[b_node.name] = b_node
                self.started_nodes[b_node.name] = b_node
                self.active_gpu_vm = {
                    "node": b_node,
                    "name": b_node.name,
                    "zone": b_node.zone,
                    "ip": b_ip,
                    "is_burst": True,
                    "started_ts": time.time(),
                }
                return self.active_gpu_vm
            err = f"{err} | burst_fallback_failed: {b_err}"
        raise RuntimeError(f"Failed to recover preempted GPU VM {node.name} ({node.zone}): {err}")

    def acquire_shared_gpu(
        self,
        gpu_vm: VMNode,
        *,
        poll_sec: float = 5.0,
        timeout_sec: float = 1800.0,
        stop_event: Optional[threading.Event] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        note: str = "",
    ) -> Dict[str, Any]:
        """Atomically acquire a shared GPU VM (polling until free), booting only if stopped."""
        eff_poll = max(0.01, float(poll_sec))
        deadline = clock_fn() + max(0.1, float(timeout_sec))
        while True:
            if stop_event is not None and stop_event.is_set():
                raise RuntimeError(f"Stop requested while waiting for shared GPU VM {gpu_vm.name!r}")
            ok_claim = fc_lab_coord.claim_resource(
                self.claims_dir,
                gpu_vm.name,
                owner=self.owner,
                ttl_sec=self.lease_ttl_sec,
                pid=self.pid,
                note=note or f"shared_gpu_queue:{self.owner}",
            )
            if ok_claim is None:
                raise RuntimeError(f"Budget halt lock active while waiting for shared GPU VM {gpu_vm.name!r}")
            if ok_claim:
                break
            if clock_fn() >= deadline:
                raise RuntimeError(
                    f"Timed out after {timeout_sec:.0f}s waiting to acquire shared GPU VM {gpu_vm.name!r}"
                )
            sleep_fn(eff_poll)

        with self._lock:
            self.claimed_nodes[gpu_vm.name] = gpu_vm
            self.shared_gpu_node = gpu_vm

        if self.dry_run:
            info = {
                "node": gpu_vm,
                "name": gpu_vm.name,
                "zone": gpu_vm.zone,
                "ip": "127.0.0.1",
                "is_burst": False,
                "shared_queue": True,
                "started_ts": time.time(),
            }
            with self._lock:
                self.active_gpu_vm = info
            return info

        # Keep VM warm if already RUNNING; boot via vm_start_fn only if stopped/unreachable.
        ok_start = False
        ip = ""
        err = ""
        if self.vm_start_fn is _default_vm_start:
            warm_ok, warm_ip = _probe_running_vm_ip(gpu_vm)
            if warm_ok and warm_ip:
                ok_start, ip = True, warm_ip
        if not ok_start:
            ok_start, ip, err = self._start_gpu_vm_with_not_ready_retry(gpu_vm, sleep_fn=sleep_fn)
        if not ok_start:
            self._stop_failed_boot_vm_if_needed(gpu_vm, err)
            fc_lab_coord.release_claim(self.claims_dir, gpu_vm.name, owner=self.owner)
            with self._lock:
                self.claimed_nodes.pop(gpu_vm.name, None)
            raise RuntimeError(f"Failed to start shared GPU VM {gpu_vm.name} ({gpu_vm.zone}): {err}")

        info = {
            "node": gpu_vm,
            "name": gpu_vm.name,
            "zone": gpu_vm.zone,
            "ip": ip,
            "is_burst": bool(gpu_vm.is_burst),
            "shared_queue": True,
            "started_ts": time.time(),
        }
        with self._lock:
            self.active_gpu_vm = info
        return info

    def release_shared_gpu(self, gpu_vm: Optional[VMNode] = None) -> bool:
        """Immediately release the shared GPU claim after a training step WITHOUT stopping the VM."""
        with self._lock:
            node = gpu_vm or (self.active_gpu_vm["node"] if self.active_gpu_vm else self.shared_gpu_node)
            if node is None:
                return False
            self.active_gpu_vm = None
            self.claimed_nodes.pop(node.name, None)
            self.shared_gpu_node = node
        released = bool(fc_lab_coord.release_claim(self.claims_dir, node.name, owner=self.owner))
        if released:
            with self._lock:
                if node.name not in self.released_claims:
                    self.released_claims.append(node.name)
        return released

    def start_lease_heartbeat(self, interval_sec: Optional[float] = None) -> threading.Thread:
        """Start daemon background thread renewing all active leases every `max(60.0, lease_ttl_sec / 3.0)`s."""
        with self._lock:
            if self._heartbeat_thread is not None and self._heartbeat_thread.is_alive():
                return self._heartbeat_thread
            eff_interval = (
                max(60.0, float(self.lease_ttl_sec) / 3.0)
                if interval_sec is None
                else max(0.01, float(interval_sec))
            )
            self._heartbeat_stop_event.clear()

            def _heartbeat_loop() -> None:
                while not self._heartbeat_stop_event.wait(eff_interval):
                    try:
                        renewed = self.renew_all_leases()
                        if renewed:
                            with self._lock:
                                self.lease_heartbeat_count += 1
                    except Exception:
                        pass

            t = threading.Thread(
                target=_heartbeat_loop,
                name=f"lease-heartbeat-{self.owner}",
                daemon=True,
            )
            self._heartbeat_thread = t
            t.start()
            return t

    def stop_lease_heartbeat(self, timeout_sec: float = 5.0) -> None:
        """Cleanly stop and join the background lease heartbeat thread."""
        with self._lock:
            self._heartbeat_stop_event.set()
            t = self._heartbeat_thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=max(0.1, float(timeout_sec)))
        with self._lock:
            if self._heartbeat_thread is t:
                self._heartbeat_thread = None

    def renew_all_leases(self) -> List[str]:
        """Renew every active CPU & GPU lease owned by this lineage."""
        with self._lock:
            names = list(self.claimed_nodes.keys())
        renewed: List[str] = []
        for name in names:
            ok = fc_lab_coord.renew_claim(
                self.claims_dir,
                name,
                owner=self.owner,
                ttl_sec=self.lease_ttl_sec,
            )
            if ok:
                renewed.append(name)
        return renewed

    def renew_claims(self) -> List[str]:
        """Backwards-compatible alias for renew_all_leases() (Bug #271)."""
        return self.renew_all_leases()

    def hourly_burn_rate_usd(self) -> float:
        with self._lock:
            rate = sum(info["node"].hourly_usd for info in self.active_cpu_vms.values())
            if self.active_gpu_vm is not None:
                rate += self.active_gpu_vm["node"].hourly_usd
            return rate

    def stop_and_release_vm(self, vm_name: str, *, reason: str = "") -> bool:
        """Stop and release a single dead/unhealthy CPU VM immediately so it never sits idle burning Spot spend."""
        del reason
        with self._lock:
            info = self.active_cpu_vms.pop(vm_name, None)
            node = self.started_nodes.pop(vm_name, None)
            was_burst = vm_name in self.burst_nodes
            if was_burst:
                self.burst_nodes.pop(vm_name, None)
            if node is None and isinstance(info, Mapping):
                cand_node = info.get("node")
                if isinstance(cand_node, VMNode):
                    node = cand_node
            if node is None:
                node = self.claimed_nodes.get(vm_name)

        stopped_ok = False
        if node is not None:
            if self.dry_run:
                stopped_ok = True
            else:
                try:
                    if node.is_burst or was_burst:
                        stopped_ok = bool(_default_vm_delete(node))
                    else:
                        stopped_ok = bool(self.vm_stop_fn(node))
                except Exception:
                    stopped_ok = False
            if stopped_ok:
                with self._lock:
                    if node.name not in self.stopped_vms:
                        self.stopped_vms.append(node.name)
                    if (node.is_burst or was_burst) and node.name not in self.deleted_burst_vms:
                        self.deleted_burst_vms.append(node.name)

        released_ok = False
        try:
            released_ok = bool(fc_lab_coord.release_claim(self.claims_dir, vm_name, owner=self.owner))
        except Exception:
            released_ok = False
        finally:
            with self._lock:
                self.claimed_nodes.pop(vm_name, None)
                if released_ok and vm_name not in self.released_claims:
                    self.released_claims.append(vm_name)
        return bool(info is not None or node is not None or released_ok)

    def stop_and_release_all(self) -> Dict[str, Any]:
        """Stop lease heartbeat, unconditionally stop started VMs, DELETE burst VMs, and release all leases.

        For a shared-queue GPU VM (`self.shared_gpu_node`), stops it on final teardown ONLY if no other
        sibling `online_rl` / `arch_factorial` claims remain active and the GPU VM is unclaimed.
        """
        self.stop_lease_heartbeat()
        stop_errors: List[str] = []
        with self._lock:
            nodes_to_stop = list(self.started_nodes.values())
            burst_names = set(self.burst_nodes.keys())
            shared_gpu = self.shared_gpu_node
            self.started_nodes.clear()
            self.burst_nodes.clear()
            self.active_cpu_vms.clear()
            self.active_gpu_vm = None
            self.shared_gpu_node = None

        if nodes_to_stop and not self.dry_run:
            def _teardown_one(vm: VMNode) -> Tuple[bool, bool]:
                if vm.is_burst or vm.name in burst_names:
                    print(
                        f"[fc_online_rl] Unconditionally DELETING temporary burst VM {vm.name} ({vm.zone})...",
                        flush=True,
                    )
                    return _default_vm_delete(vm), True
                return bool(self.vm_stop_fn(vm)), False

            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(GCLOUD_TEARDOWN_MAX_WORKERS, len(nodes_to_stop))
            ) as ex:
                fut_map = {ex.submit(_teardown_one, vm): vm for vm in nodes_to_stop}
                for fut, vm in fut_map.items():
                    try:
                        ok, was_burst = fut.result()
                        if ok:
                            self.stopped_vms.append(vm.name)
                            if was_burst:
                                self.deleted_burst_vms.append(vm.name)
                        else:
                            stop_errors.append(
                                f"{vm.name}:{'delete' if was_burst else 'stop'}_returned_false"
                            )
                    except Exception as exc:
                        stop_errors.append(f"{vm.name}:{type(exc).__name__}:{exc}")
        elif nodes_to_stop and self.dry_run:
            for vm in nodes_to_stop:
                self.stopped_vms.append(vm.name)

        with self._lock:
            claimed_names = list(self.claimed_nodes.keys())
        for name in claimed_names:
            try:
                if fc_lab_coord.release_claim(self.claims_dir, name, owner=self.owner):
                    self.released_claims.append(name)
            except Exception as exc:
                stop_errors.append(f"release:{name}:{exc}")
            finally:
                with self._lock:
                    self.claimed_nodes.pop(name, None)

        # Shared-GPU final teardown: stop shared GPU ONLY when no sibling lineages remain active.
        if shared_gpu is not None and shared_gpu.name not in self.stopped_vms:
            active_after = fc_lab_coord.list_active_claims(self.claims_dir, purge_expired=True)
            siblings_active = _has_other_sibling_claims(
                self.claims_dir,
                exclude_owner=self.owner,
                active_claims=active_after,
            )
            if not siblings_active and shared_gpu.name not in active_after:
                if self.dry_run:
                    self.stopped_vms.append(shared_gpu.name)
                else:
                    try:
                        if bool(self.vm_stop_fn(shared_gpu)):
                            self.stopped_vms.append(shared_gpu.name)
                        else:
                            stop_errors.append(f"{shared_gpu.name}:stop_returned_false")
                    except Exception as exc:
                        stop_errors.append(f"{shared_gpu.name}:{type(exc).__name__}:{exc}")

        return {
            "stopped_vms": list(self.stopped_vms),
            "deleted_burst_vms": list(self.deleted_burst_vms),
            "released_claims": list(self.released_claims),
            "errors": stop_errors,
        }


# ============================================================================
# GPU Learner Command Builder & Lazy Local PyTorch Helper
# ============================================================================

def build_fast_gpu_triage_command(
    *,
    init_cvfc: Path,
    anchor_cvfc: Path,
    rl_batch: str,
    out_dir: Path,
    sub12_kl_mult: float = 4.0,
    preset: str = "fast_8",
    top_k: int = 1,
    preserve_bank: Optional[str] = None,
    space_bank: Optional[str] = None,
    python_exe: str = "python3",
    script_path: str = "/home/guido/civ/scripts/fc_gpu_batch_triage.py",
) -> List[str]:
    """Build warm single-process GPU batch triage command (`--fast-single-process --anchor-mode moving_prev`)."""
    cmd = [
        python_exe,
        script_path,
        "--fast-single-process",
        "--anchor-mode",
        "moving_prev",
        "--init-cvfc",
        str(init_cvfc),
        "--ref-cvfc",
        str(anchor_cvfc),
        "--prev-cvfc",
        str(anchor_cvfc),
        "--rl-batch",
        str(rl_batch),
        "--out-dir",
        str(out_dir),
        "--preset",
        str(preset),
        "--top-k",
        str(int(top_k)),
        "--sub12-kl-mult",
        f"{float(sub12_kl_mult):.6g}",
    ]
    if preserve_bank:
        cmd.extend(["--preserve-bank", str(preserve_bank)])
    if space_bank:
        cmd.extend(["--space-bank", str(space_bank)])
    return cmd


def build_gpu_learner_command(
    *,
    init_cvfc: Path,
    anchor_cvfc: Path,
    rl_batch: str,
    out_cvfc: Path,
    metrics_json: Path,
    anchor_mode: str = DEFAULT_ONLINE_ANCHOR_MODE,
    frozen_ref_cvfc: Optional[Path] = None,
    dual_anchor_sub12_coef: float = DEFAULT_DUAL_ANCHOR_SUB12_COEF,
    dual_anchor_sub1_peace_coef: float = DEFAULT_DUAL_ANCHOR_SUB1_PEACE_COEF,
    target_kl: float = 0.025,
    sub12_kl_mult: float = 4.0,
    gamma: float = 0.9985,
    gae_lambda: float = 0.99,
    lr: float = 1.2e-5,
    ent_coef: Optional[float] = None,
    vf_coef: Optional[float] = None,
    crn_grpo_weight: Optional[float] = None,
    epochs: int = 3,
    loss: str = "ppo",
    vtrace_rho_bar: float = 1.2,
    clip_eps: float = 0.16,
    clip_eps_high: Optional[float] = None,
    dr_grpo: bool = False,
    dynamic_sampling_min_std: float = 0.0,
    pbrs_critic_pt: Optional[str] = None,
    pbrs_critic_base: Optional[str] = None,
    pbrs_coef: float = 0.0,
    pbrs_clip: float = 0.08,
    pbrs_cap50_lambda: float = 0.80,
    pbrs_cap20_lambda: float = 0.40,
    kl_min: float = 0.04,
    kl_max: float = 2.0,
    minibatch_size: int = 1024,
    mode: str = "curriculum_ladder",
    plan_pg_coef: Optional[float] = None,
    plan_pg_ent_coef: float = 0.01,
    plan_commit_interval: int = 10,
    plan_aux_coef: float = 0.08,
    cap_risk_aux_coef: float = DEFAULT_CAP_RISK_AUX_COEF,
    threat_kl_peace_mult: float = 1.0,
    max_sub_kl_stop: float = 0.10,
    ema_kl_coef: float = 0.25,
    val_frac: float = 0.15,
    preserve_bank: Optional[str] = None,
    space_bank: Optional[str] = None,
    space_coef: float = 0.04,
    init_critic_sidecar: Optional[Union[str, Path]] = None,
    save_critic_sidecar: Optional[Union[str, Path]] = None,
    v_win_min: float = DEFAULT_RL_V_WIN_MIN,
    v_win_max: float = DEFAULT_RL_V_WIN_MAX,
    bptt_len: int = 1,
    bptt_burn_in: int = 0,
    python_exe: str = sys.executable,
    script_path: Optional[str] = None,
) -> List[str]:
    """Build moving-anchor or dual-anchor online RL update command."""
    # Current FCT1 actors record PLAN mixtures, never categorical draws.
    if plan_pg_coef is None:
        plan_pg_coef = 0.0
    eff_bptt_len = int(bptt_len)
    eff_bptt_burn_in = int(bptt_burn_in)
    if eff_bptt_len < 1:
        raise ValueError(f"Invalid bptt_len {bptt_len!r}; expected >= 1")
    if eff_bptt_burn_in < 0:
        raise ValueError(f"Invalid bptt_burn_in {bptt_burn_in!r}; expected >= 0")
    eff_anchor_mode = str(anchor_mode or DEFAULT_ONLINE_ANCHOR_MODE).strip().lower()
    if eff_anchor_mode not in VALID_ONLINE_ANCHOR_MODES:
        raise ValueError(
            f"Invalid anchor_mode {anchor_mode!r}; expected one of {VALID_ONLINE_ANCHOR_MODES}"
        )
    eff_loss = str(loss or "ppo").strip().lower()
    if eff_loss not in ("ppo", "cispo", "awr"):
        raise ValueError(f"Invalid loss {loss!r}; expected one of ('ppo', 'cispo', 'awr')")
    ref_arg = frozen_ref_cvfc if (eff_anchor_mode == "dual_anchor" and frozen_ref_cvfc is not None) else anchor_cvfc
    eff_ent_coef = float(ent_coef) if ent_coef is not None else (0.008 if mode == "bold_escape" else 0.005)
    eff_kl_min = min(float(kl_min), float(ema_kl_coef)) if float(ema_kl_coef) > 0.0 else float(kl_min)
    eff_vtrace_rho_bar = (
        max(float(vtrace_rho_bar), 1.0 + float(clip_eps_high))
        if clip_eps_high is not None
        else float(vtrace_rho_bar)
    )
    cmd = [
        python_exe,
        script_path or str(SCRIPTS_DIR / "fc_real_bnw_rl.py"),
        "train",
        "--anchor-mode",
        eff_anchor_mode,
        "--init-cvfc",
        str(init_cvfc),
        "--ref-cvfc",
        str(ref_arg),
        "--prev-cvfc",
        str(anchor_cvfc),
        "--rl-batch",
        str(rl_batch),
        "--loss",
        eff_loss,
        "--crn-grpo",
        "--require-replay-parity",
        "--plan-pg-smdp",
        "--plan-pg-coef",
        f"{float(plan_pg_coef):.6g}",
        *(["--plan-pg-ent-coef", f"{float(plan_pg_ent_coef):.6g}"] if abs(float(plan_pg_ent_coef) - 0.01) > 1e-9 else []),
        *(["--plan-commit-interval", str(max(1, int(plan_commit_interval)))] if int(plan_commit_interval) != 10 else []),
        "--plan-aux-coef",
        f"{float(plan_aux_coef):.6g}",
        "--cap-risk-aux-coef",
        f"{max(0.0, float(cap_risk_aux_coef)):.6g}",
        "--adaptive-kl",
        "--kl-min",
        f"{eff_kl_min:.6g}",
        "--kl-max",
        f"{float(kl_max):.6g}",
        "--target-kl",
        f"{float(target_kl):.6g}",
        "--sub12-kl-mult",
        f"{float(sub12_kl_mult):.6g}",
        "--threat-kl-peace-mult",
        f"{float(threat_kl_peace_mult):.6g}",
        "--sub-kl-balance",
        "--sub-balance-alpha",
        "0.5",
        "--max-sub-kl-stop",
        f"{float(max_sub_kl_stop):.6g}",
        "--gamma-turn",
        f"{float(gamma):.6g}",
        "--gae-lambda",
        f"{float(gae_lambda):.6g}",
        "--ema-kl-coef",
        f"{float(ema_kl_coef):.6g}",
        "--use-behavior-logp",
        "--vtrace-rho-bar",
        f"{eff_vtrace_rho_bar:.6g}",
        "--clip-eps",
        f"{float(clip_eps):.6g}",
        *(["--clip-eps-high", f"{float(clip_eps_high):.6g}"] if clip_eps_high is not None else []),
        *(["--dr-grpo"] if dr_grpo else []),
        *(["--dynamic-sampling-min-std", f"{float(dynamic_sampling_min_std):.6g}"] if float(dynamic_sampling_min_std) > 0.0 else []),
        "--minibatch-size",
        str(int(minibatch_size)),
        "--val-frac",
        f"{float(val_frac):.6g}",
        "--epochs",
        str(int(epochs)),
        "--lr",
        f"{float(lr):.6g}",
        "--ent-coef",
        f"{eff_ent_coef:.6g}",
        *(["--vf-coef", f"{float(vf_coef):.6g}"] if vf_coef is not None else []),
        *(["--crn-grpo-weight", f"{float(crn_grpo_weight):.6g}"] if crn_grpo_weight is not None else []),
        "--v-win-min",
        f"{float(v_win_min):.6g}",
        "--v-win-max",
        f"{float(v_win_max):.6g}",
        "--bptt-len",
        str(eff_bptt_len),
        "--bptt-burn-in",
        str(eff_bptt_burn_in),
        "--out-cvfc",
        str(out_cvfc),
        "--metrics-json",
        str(metrics_json),
    ]
    if eff_anchor_mode == "dual_anchor":
        cmd.extend(
            [
                "--dual-anchor-sub12-coef",
                f"{float(dual_anchor_sub12_coef):.6g}",
                "--dual-anchor-sub1-peace-coef",
                f"{float(dual_anchor_sub1_peace_coef):.6g}",
            ]
        )
    if preserve_bank:
        cmd.extend(["--preserve-bank", str(preserve_bank)])
    if space_bank:
        cmd.extend(["--space-bank", str(space_bank), "--space-coef", f"{float(space_coef):.6g}"])
    if init_critic_sidecar:
        cmd.extend(["--init-critic-sidecar", str(init_critic_sidecar)])
    if save_critic_sidecar:
        cmd.extend(["--save-critic-sidecar", str(save_critic_sidecar)])
    if pbrs_critic_pt and float(pbrs_coef) > 0.0:
        cmd.extend(
            [
                "--pbrs-critic-pt",
                str(pbrs_critic_pt),
                "--pbrs-coef",
                f"{float(pbrs_coef):.6g}",
                "--pbrs-clip",
                f"{float(pbrs_clip):.6g}",
                "--pbrs-cap50-lambda",
                f"{float(pbrs_cap50_lambda):.6g}",
                "--pbrs-cap20-lambda",
                f"{float(pbrs_cap20_lambda):.6g}",
            ]
        )
        if pbrs_critic_base:
            cmd.extend(["--pbrs-critic-base", str(pbrs_critic_base)])
    return cmd


def _coerce_finite_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def parse_real_bnw_rl_metrics(
    metrics_data: Mapping[str, Any],
    *,
    fallback_stdout: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Extract normalized online-RL metrics & `out_cvfc` from `fc_real_bnw_rl.py --metrics-json`."""
    from fc_referee_audit import ppo_step0_check

    fb = fallback_stdout or {}
    offline_val = metrics_data.get("offline_val") if isinstance(metrics_data.get("offline_val"), Mapping) else {}
    last_ep = metrics_data.get("last_epoch") if isinstance(metrics_data.get("last_epoch"), Mapping) else {}

    out_cvfc = str(metrics_data.get("out_cvfc") or fb.get("out_cvfc") or "").strip()

    val_max_sub_kl = _coerce_finite_float(offline_val.get("val_max_sub_kl"))
    if val_max_sub_kl is None:
        val_max_sub_kl = _coerce_finite_float(metrics_data.get("val_max_sub_kl"))
    if val_max_sub_kl is None:
        drift_map = last_ep.get("policy_drift_by_subsystem")
        if isinstance(drift_map, Mapping):
            finite_vals = [
                fv for v in drift_map.values() if (fv := _coerce_finite_float(v)) is not None
            ]
            if finite_vals:
                val_max_sub_kl = max(finite_vals)
    if val_max_sub_kl is None:
        val_max_sub_kl = (
            _coerce_finite_float(last_ep.get("ema_kl"))
            or _coerce_finite_float(last_ep.get("approx_kl"))
            or _coerce_finite_float(fb.get("val_max_sub_kl"))
        )

    policy_entropy = (
        _coerce_finite_float(metrics_data.get("policy_entropy"))
        if metrics_data.get("policy_entropy") is not None
        else _coerce_finite_float(last_ep.get("entropy"))
    )
    if policy_entropy is None:
        policy_entropy = _coerce_finite_float(fb.get("policy_entropy"))

    val_loss = _coerce_finite_float(metrics_data.get("val_loss"))
    if val_loss is None:
        val_loss = (
            _coerce_finite_float(offline_val.get("val_cf_rank_loss"))
            or _coerce_finite_float(offline_val.get("val_space_ce"))
            or _coerce_finite_float(last_ep.get("v_loss"))
            or _coerce_finite_float(fb.get("val_loss"))
        )

    rolled_back_to_epoch_raw = last_ep.get("rolled_back_to_epoch")
    rolled_back_to_epoch: Optional[int] = None
    if rolled_back_to_epoch_raw is not None:
        try:
            rolled_back_to_epoch = int(rolled_back_to_epoch_raw)
        except (TypeError, ValueError):
            rolled_back_to_epoch = None

    out: Dict[str, Any] = {
        "out_cvfc": out_cvfc,
        "val_max_sub_kl": val_max_sub_kl,
        "val_mean_sub_kl": _coerce_finite_float(
            offline_val.get("val_mean_sub_kl", metrics_data.get("val_mean_sub_kl"))
        ),
        "policy_entropy": policy_entropy,
        "val_loss": val_loss,
        "val_v_loss": _coerce_finite_float(
            offline_val.get("val_v_loss", metrics_data.get("val_v_loss"))
        ),
        "val_explained_variance": _coerce_finite_float(
            offline_val.get("val_explained_variance", metrics_data.get("val_explained_variance"))
        ),
        "val_win_brier": _coerce_finite_float(
            offline_val.get("val_win_brier", metrics_data.get("val_win_brier"))
        ),
        "val_cap_risk_auroc": _coerce_finite_float(
            offline_val.get(
                "val_cap_risk_auroc",
                offline_val.get("val_cap_risk_20t_auroc", metrics_data.get("val_cap_risk_auroc")),
            )
        ),
        **ppo_step0_check(metrics_data),
        "replay_quarantined": bool(metrics_data.get("replay_quarantined")),
        "plan_pg_active": metrics_data.get("plan_pg_active"),
        "plan_pg_disabled_reason": metrics_data.get("plan_pg_disabled_reason"),
        "out_critic_sidecar": str(metrics_data.get("out_critic_sidecar") or "").strip(),
        "rolled_back_to_epoch": rolled_back_to_epoch,
        "val_armd_sub_kl_1": _coerce_finite_float(
            offline_val.get("val_armd_sub_kl_1", metrics_data.get("val_armd_sub_kl_1"))
        ),
        "val_armd_sub_kl_12": _coerce_finite_float(
            offline_val.get("val_armd_sub_kl_12", metrics_data.get("val_armd_sub_kl_12"))
        ),
        "val_armd_mean_sub_kl": _coerce_finite_float(
            offline_val.get("val_armd_mean_sub_kl", metrics_data.get("val_armd_mean_sub_kl"))
        ),
        "cum_kl_from_pi0": _coerce_finite_float(
            metrics_data.get("cum_kl_from_pi0", fb.get("cum_kl_from_pi0"))
        ),
        "prince_wr_drop_pp": _coerce_finite_float(
            metrics_data.get("prince_wr_drop_pp", fb.get("prince_wr_drop_pp"))
        ),
        "archipelago_wr_ratio": _coerce_finite_float(
            metrics_data.get("archipelago_wr_ratio", fb.get("archipelago_wr_ratio"))
        ),
    }
    return {k: v for k, v in out.items() if v is not None and v != ""}


def parse_fast_triage_metrics(
    leaderboard_data: Mapping[str, Any],
    *,
    stdout_data: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Extract top exported survivor path + exact val KL / entropy / loss from `triage_leaderboard.json`."""
    from fc_referee_audit import ppo_step0_check

    fb = stdout_data or {}
    survivors = leaderboard_data.get("exported_survivors")
    if not isinstance(survivors, list):
        survivors = fb.get("exported_survivors") if isinstance(fb.get("exported_survivors"), list) else []

    top_surv: Mapping[str, Any] = survivors[0] if (survivors and isinstance(survivors[0], Mapping)) else {}
    out_cvfc = str(
        top_surv.get("path")
        or fb.get("out_cvfc")
        or fb.get("top_cvfc")
        or ""
    ).strip()
    winner_name = str(top_surv.get("name") or "").strip()

    lb_entries = leaderboard_data.get("leaderboard")
    matched_entry: Mapping[str, Any] = {}
    if isinstance(lb_entries, list) and lb_entries:
        if winner_name:
            for item in lb_entries:
                if isinstance(item, Mapping):
                    v_dict = item.get("variant") if isinstance(item.get("variant"), Mapping) else {}
                    if str(v_dict.get("name", "")) == winner_name:
                        matched_entry = item
                        break
        if not matched_entry and isinstance(lb_entries[0], Mapping):
            matched_entry = lb_entries[0]

    val_m = matched_entry.get("val_metrics") if isinstance(matched_entry.get("val_metrics"), Mapping) else {}
    surv_val_m = top_surv.get("val_metrics") if isinstance(top_surv.get("val_metrics"), Mapping) else {}
    tr_stats = matched_entry.get("train_stats") if isinstance(matched_entry.get("train_stats"), Mapping) else {}
    last_ep = tr_stats.get("last_epoch") if isinstance(tr_stats.get("last_epoch"), Mapping) else {}

    val_max_sub_kl = _coerce_finite_float(val_m.get("sub_drift_max_kl"))
    if val_max_sub_kl is None:
        val_max_sub_kl = _coerce_finite_float(val_m.get("val_max_sub_kl"))
    if val_max_sub_kl is None:
        drift_map = val_m.get("policy_drift_by_subsystem")
        if isinstance(drift_map, Mapping):
            finite_vals = [
                fv for v in drift_map.values() if (fv := _coerce_finite_float(v)) is not None
            ]
            if finite_vals:
                val_max_sub_kl = max(finite_vals)
    if val_max_sub_kl is None:
        val_max_sub_kl = (
            _coerce_finite_float(val_m.get("peaceful_preserve_kl"))
            or _coerce_finite_float(surv_val_m.get("peaceful_preserve_kl"))
            or _coerce_finite_float(fb.get("val_max_sub_kl"))
        )

    policy_entropy = (
        _coerce_finite_float(last_ep.get("entropy"))
        if last_ep.get("entropy") is not None
        else _coerce_finite_float(val_m.get("policy_entropy"))
    )
    if policy_entropy is None:
        policy_entropy = _coerce_finite_float(fb.get("policy_entropy"))

    val_loss = (
        _coerce_finite_float(last_ep.get("total_loss"))
        if last_ep.get("total_loss") is not None
        else _coerce_finite_float(last_ep.get("v_loss"))
    )
    if val_loss is None:
        val_loss = _coerce_finite_float(fb.get("val_loss"))

    out: Dict[str, Any] = {
        "out_cvfc": out_cvfc,
        **ppo_step0_check(tr_stats),
        "winner_name": winner_name,
        "n_exported": len(survivors),
        "val_max_sub_kl": val_max_sub_kl,
        "policy_entropy": policy_entropy,
        "val_loss": val_loss,
        "cum_kl_from_pi0": _coerce_finite_float(
            leaderboard_data.get("cum_kl_from_pi0", fb.get("cum_kl_from_pi0"))
        ),
        "prince_wr_drop_pp": _coerce_finite_float(
            leaderboard_data.get("prince_wr_drop_pp", fb.get("prince_wr_drop_pp"))
        ),
        "archipelago_wr_ratio": _coerce_finite_float(
            leaderboard_data.get("archipelago_wr_ratio", fb.get("archipelago_wr_ratio"))
        ),
    }
    return {k: v for k, v in out.items() if v is not None and v != ""}


def build_learner_env(
    *,
    sub12_kl_mult: float = 4.0,
    gamma: float = 0.9985,
    target_kl: float = 0.025,
    lineage_id: str = "",
    iteration: int = 0,
) -> Dict[str, str]:
    """Environment contract carrying moving-anchor & SUB-12 KL lock hyperparams."""
    return {
        "CIV5_SUB12_KL_MULT": f"{float(sub12_kl_mult):.6g}",
        "CIV5_GAMMA_TURN": f"{float(gamma):.6g}",
        "CIV5_TARGET_KL": f"{float(target_kl):.6g}",
        "CIV5_ONLINE_LINEAGE_ID": str(lineage_id),
        "CIV5_ONLINE_ITERATION": str(int(iteration)),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "CIV5_REQUIRE_CUDA": "1",
    }


def build_remote_actor_daemon_command(
    *,
    binary: str,
    hot_reload_dir: str,
    out_dir: str,
    worker_cap: int,
    mode: str,
    lineage_id: str,
    engine_profile: str = "",
    db_path: str = DEFAULT_DB,
    lua_path: str = DEFAULT_LUA,
    mix_spec_json: Optional[str] = None,
) -> str:
    """Build shell command launching persistent physical-core-capped hot-reload actor loop on a Spot VM."""
    eff_binary = validate_remote_binary_path(binary)
    prof = resolve_engine_profile(engine_profile, binary=eff_binary)
    eng_env = build_engine_actor_env(prof, db_path=db_path, lua_path=lua_path)
    eng_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in eng_env.items())
    mix_env = f"CIV5_MIX_SPEC_JSON={shlex.quote(mix_spec_json)} " if mix_spec_json else ""
    return (
        f"mkdir -p {shlex.quote(hot_reload_dir)} {shlex.quote(out_dir)} && "
        f"{mimalloc_shell_prefix()} && "
        f"{eng_prefix} "
        f"CIV5_FC_BINARY={shlex.quote(eff_binary)} "
        f"CIV5_ACTOR_WORKERS={int(worker_cap)} "
        f"CIV5_HOT_RELOAD_DIR={shlex.quote(hot_reload_dir)} "
        f"CIV5_ONLINE_MODE={shlex.quote(mode)} "
        f"CIV5_ONLINE_LINEAGE={shlex.quote(lineage_id)} "
        f"{mix_env}"
        f"python3 -u /home/guido/civ/scripts/run_fc_rl_production.py --mode actor "
        f"--workers {int(worker_cap)} --binary {shlex.quote(eff_binary)}"
    )


def build_remote_collect_batch_command(
    *,
    worker_script: str,
    binary: str,
    checkpoint: str,
    out_dir: str,
    worker_cap: int,
    mix_spec_json: str,
    lineage_id: str,
    iteration: int,
    vm_index: int = 0,
    games: int = 32,
    group_k: int = 4,
    seed_base: int = DEFAULT_ONLINE_SEED_BASE,
    gamma_turn: float = 0.9985,
    unit_keep_prob: Optional[float] = None,
    micro_keep_prob: Optional[float] = None,
    engine_profile: str = DEFAULT_ENGINE_PROFILE,
    db_path: str = DEFAULT_DB,
    lua_path: str = DEFAULT_LUA,
    macro_eps: float = 0.0,
    save_sample_fct1: bool = False,
) -> str:
    """Build remote SSH shell command invoking `fc_online_actor_worker.py --mode collect-batch`."""
    eff_binary = validate_remote_binary_path(binary)
    prof = resolve_engine_profile(engine_profile, binary=eff_binary)
    eff_u_keep, eff_m_keep = resolve_keep_probs(prof, unit_keep_prob, micro_keep_prob)
    eng_env = build_engine_actor_env(prof, db_path=db_path, lua_path=lua_path)
    eng_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in eng_env.items())
    sample_flag = " --save-sample-fct1" if save_sample_fct1 else ""
    eff_macro_eps = max(0.0, min(0.25, float(macro_eps or 0.0)))
    macro_eps_flag = f" --macro-eps {eff_macro_eps:.4g}" if eff_macro_eps > 0.0 else ""
    return (
        f"mkdir -p {shlex.quote(out_dir)} && "
        f"{mimalloc_shell_prefix()} && "
        f"{eng_prefix} "
        f"CIV5_FC_BINARY={shlex.quote(eff_binary)} "
        f"CIV5_ACTOR_WORKERS={int(worker_cap)} "
        f"CIV5_MIX_SPEC_JSON={shlex.quote(mix_spec_json)} "
        f"CIV5_CUR_CVFC={shlex.quote(checkpoint)} "
        f"CIV5_ONLINE_LINEAGE={shlex.quote(lineage_id)} "
        f"CIV5_ONLINE_ITER={int(iteration)} "
        f"python3 -u {shlex.quote(worker_script)} "
        f"--mode collect-batch "
        f"--workers {int(worker_cap)} "
        f"--binary {shlex.quote(eff_binary)} "
        f"--checkpoint {shlex.quote(checkpoint)} "
        f"--db {shlex.quote(db_path)} "
        f"--lua {shlex.quote(lua_path)} "
        f"--out-dir {shlex.quote(out_dir)} "
        f"--mix-spec-json {shlex.quote(mix_spec_json)} "
        f"--engine-profile {shlex.quote(prof)} "
        f"--games {int(games)} "
        f"--group-k {int(group_k)} "
        f"--seed-base {int(seed_base)} "
        f"--gamma-turn {float(gamma_turn):.6g} "
        f"--unit-keep-prob {float(eff_u_keep):.6g} "
        f"--micro-keep-prob {float(eff_m_keep):.6g} "
        f"--iteration {int(iteration)} "
        f"--vm-index {int(vm_index)}"
        f"{macro_eps_flag}"
        f"{sample_flag}"
    )


def build_remote_stream_actor_command(
    *,
    worker_script: str,
    binary: str,
    checkpoint: str,
    hot_reload_dir: str,
    out_dir: str,
    stop_file: str,
    worker_cap: int,
    mix_spec_json: str,
    lineage_id: str,
    iteration: int,
    vm_index: int = 0,
    group_k: int = 4,
    seed_base: int = DEFAULT_ONLINE_SEED_BASE,
    gamma_turn: float = 0.9985,
    unit_keep_prob: Optional[float] = None,
    micro_keep_prob: Optional[float] = None,
    engine_profile: str = DEFAULT_ENGINE_PROFILE,
    db_path: str = DEFAULT_DB,
    lua_path: str = DEFAULT_LUA,
    flush_games: int = DEFAULT_STREAM_FLUSH_GAMES,
    flush_decisions: int = DEFAULT_STREAM_FLUSH_DECISIONS,
    flush_sec: float = DEFAULT_STREAM_FLUSH_SEC,
    max_policy_lag: int = DEFAULT_MAX_POLICY_LAG,
    scenario_bank_dir: str = "",
    scenario_share: float = 0.0,
    macro_eps: float = 0.0,
    hold_complete_crn_groups: bool = False,
    save_sample_fct1: bool = False,
) -> str:
    """Build detached `nohup` SSH command launching persistent `fc_online_actor_worker.py --mode stream`."""
    eff_binary = validate_remote_binary_path(binary)
    prof = resolve_engine_profile(engine_profile, binary=eff_binary)
    eff_u_keep, eff_m_keep = resolve_keep_probs(prof, unit_keep_prob, micro_keep_prob)
    eng_env = build_engine_actor_env(prof, db_path=db_path, lua_path=lua_path)
    eng_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in eng_env.items())
    sample_flag = " --save-sample-fct1" if save_sample_fct1 else ""
    hold_crn_flag = " --hold-complete-crn-groups" if (hold_complete_crn_groups and int(group_k) >= 2) else ""
    eff_macro_eps = max(0.0, min(0.25, float(macro_eps or 0.0)))
    macro_eps_flag = f" --macro-eps {eff_macro_eps:.4g}" if eff_macro_eps > 0.0 else ""
    scen_flag = (
        f" --scenario-bank-dir {shlex.quote(str(scenario_bank_dir))} --scenario-share {float(scenario_share):.4g}"
        if (str(scenario_bank_dir or "").strip() and float(scenario_share or 0.0) > 0.0)
        else ""
    )
    log_path = f"{out_dir}/actor.log"
    pid_path = f"{out_dir}/actor.pid"
    return (
        f"mkdir -p {shlex.quote(hot_reload_dir)} {shlex.quote(out_dir)}/chunks && "
        f"rm -f {shlex.quote(stop_file)} || exit 1; "
        f"nohup env {eng_prefix} "
        f"CIV5_FC_BINARY={shlex.quote(eff_binary)} "
        f"CIV5_ACTOR_WORKERS={int(worker_cap)} "
        f"CIV5_HOT_RELOAD_DIR={shlex.quote(hot_reload_dir)} "
        f"CIV5_MIX_SPEC_JSON={shlex.quote(mix_spec_json)} "
        f"CIV5_CUR_CVFC={shlex.quote(checkpoint)} "
        f"CIV5_ONLINE_LINEAGE={shlex.quote(lineage_id)} "
        f"CIV5_ONLINE_ITER={int(iteration)} "
        f"python3 -u {shlex.quote(worker_script)} "
        f"--mode stream "
        f"--workers {int(worker_cap)} "
        f"--binary {shlex.quote(eff_binary)} "
        f"--checkpoint {shlex.quote(checkpoint)} "
        f"--hot-reload-dir {shlex.quote(hot_reload_dir)} "
        f"--stop-file {shlex.quote(stop_file)} "
        f"--db {shlex.quote(db_path)} "
        f"--lua {shlex.quote(lua_path)} "
        f"--out-dir {shlex.quote(out_dir)} "
        f"--mix-spec-json {shlex.quote(mix_spec_json)} "
        f"--engine-profile {shlex.quote(prof)} "
        f"--group-k {int(group_k)} "
        f"--seed-base {int(seed_base)} "
        f"--gamma-turn {float(gamma_turn):.6g} "
        f"--unit-keep-prob {float(eff_u_keep):.6g} "
        f"--micro-keep-prob {float(eff_m_keep):.6g} "
        f"--iteration {int(iteration)} "
        f"--vm-index {int(vm_index)} "
        f"--flush-games {int(flush_games)} "
        f"--flush-decisions {int(flush_decisions)} "
        f"--flush-sec {float(flush_sec):.6g} "
        f"--max-policy-lag {int(max_policy_lag)}"
        f"{scen_flag}"
        f"{macro_eps_flag}"
        f"{hold_crn_flag}"
        f"{sample_flag} "
        f"</dev/null >>{shlex.quote(log_path)} 2>&1 & "
        f'pid=$!; echo "$pid" > {shlex.quote(pid_path)}; sleep 0.3; kill -0 "$pid" && echo "$pid"'
    )


def run_local_gpu_learner_step(
    *,
    init_cvfc: Path,
    anchor_cvfc: Path,
    out_cvfc: Path,
    target_kl: float = 0.025,
    sub12_kl_mult: float = 4.0,
    gamma: float = 0.9985,
) -> Dict[str, Any]:
    """Lazily import PyTorch ONLY when running an in-process local GPU learner step."""
    import torch  # noqa: PLC0415  (intentional lazy import; zero-torch at module import!)

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    return {
        "device": dev,
        "torch_version": getattr(torch, "__version__", "unknown"),
        "init_cvfc": str(init_cvfc),
        "anchor_cvfc": str(anchor_cvfc),
        "out_cvfc": str(out_cvfc),
        "target_kl": float(target_kl),
        "sub12_kl_mult": float(sub12_kl_mult),
        "gamma": float(gamma),
    }


# ============================================================================
# Continuous Async Online RL Engine (`OnlineRLLineage`)
# ============================================================================

def validate_actor_plan_pg(coef: Optional[float]) -> None:
    """Reject incompatible online objectives before acquiring any workers."""
    if coef is not None and coef != 0.0:
        raise ValueError(
            "--plan-pg-coef must be zero for online FCT1 actors. They log mixtures "
            "without sampled_plan_idx and plan_behavior_logp."
        )


@dataclasses.dataclass
class OnlineRLConfig:
    lineage_id: str = "lineage_01"
    mode: str = "curriculum_ladder"
    cpu_vms: str = DEFAULT_FULL_CPU_VMS
    gpu_vm: str = "civ5-rl-learner"
    engine_profile: str = ""
    binary: str = DEFAULT_BINARY
    init_cvfc: str = ""
    anchor_mode: str = DEFAULT_ONLINE_ANCHOR_MODE
    frozen_ref_cvfc: str = ""
    dual_anchor_sub12_coef: float = DEFAULT_DUAL_ANCHOR_SUB12_COEF
    dual_anchor_sub1_peace_coef: float = DEFAULT_DUAL_ANCHOR_SUB1_PEACE_COEF
    plan_pg_coef: Optional[float] = None
    plan_pg_ent_coef: float = 0.01
    plan_commit_interval: int = 10
    plan_aux_coef: float = 0.08
    cap_risk_aux_coef: float = DEFAULT_CAP_RISK_AUX_COEF
    preserve_bank: str = ""
    space_bank: str = ""
    space_coef: float = 0.04
    loss: str = "ppo"
    lr: float = 1.2e-5
    ent_coef: Optional[float] = None
    vf_coef: Optional[float] = None
    crn_grpo_weight: Optional[float] = None
    clip_eps: float = 0.16
    clip_eps_high: Optional[float] = None
    dr_grpo: bool = False
    dynamic_sampling_min_std: float = 0.0
    ref_reset_every: int = 0
    pbrs_critic_pt: str = ""
    pbrs_critic_base: str = ""
    pbrs_coef: float = 0.0
    pbrs_clip: float = 0.08
    pbrs_cap50_lambda: float = 0.80
    pbrs_cap20_lambda: float = 0.40
    epochs: int = 3
    max_sub_kl_stop: float = 0.10
    curriculum_stage: str = "prince_king"
    baseline_id: str = DEFAULT_BASELINE_ID
    update_interval_sec: float = 360.0
    min_decisions_per_update: int = 250_000
    max_decisions_per_update: int = 0
    shared_gpu_queue: bool = False
    shared_gpu_poll_sec: float = 5.0
    shared_gpu_wait_timeout_sec: float = 1800.0
    games_per_vm: int = DEFAULT_GAMES_PER_VM
    group_k: int = 4
    seed_base: int = DEFAULT_ONLINE_SEED_BASE
    outer_gate_every: int = 15
    vgs_every: int = 10
    target_kl: float = 0.025
    sub12_kl_mult: float = 4.0
    threat_kl_peace_mult: float = 1.0
    ema_kl_coef: float = 0.25
    val_frac: float = 0.15
    gamma: float = 0.9985
    gae_lambda: float = 0.99
    total_budget_usd: float = DEFAULT_TOTAL_BUDGET_USD
    budget_reserve_usd: float = DEFAULT_BUDGET_RESERVE_USD
    lease_ttl_sec: float = 1800.0
    claims_dir: Path = DEFAULT_CLAIMS_DIR
    queue_path: Path = DEFAULT_QUEUE_PATH
    ledger_path: Path = DEFAULT_LEDGER_PATH
    budget_state_path: Optional[Path] = None
    halt_lock_path: Optional[Path] = None
    work_dir: Optional[Path] = None
    max_iterations: int = 0
    resume: bool = False
    dry_run: bool = False
    sci_jump_threshold: float = 35.0
    wr_jump_pp_threshold: float = 10.0
    max_consecutive_rollbacks: int = DEFAULT_MAX_CONSECUTIVE_ROLLBACKS
    min_t100_cities: float = 3.5
    max_dow_rate: float = 0.10
    trainer_backend: str = "real_bnw_rl"  # "real_bnw_rl" | "fast_single_process"
    remote_work_root: str = "/home/guido/civ5-work/online_rl"
    remote_repo_dir: str = "/home/guido/civ"
    keep_last_batches: int = 0
    v_win_min: float = DEFAULT_RL_V_WIN_MIN
    v_win_max: float = DEFAULT_RL_V_WIN_MAX
    bptt_len: int = 1
    bptt_burn_in: int = 0
    minibatch_size: int = 1024
    actor_mode: str = "batch"
    max_policy_lag: int = DEFAULT_MAX_POLICY_LAG
    stream_flush_games: int = DEFAULT_STREAM_FLUSH_GAMES
    stream_flush_decisions: int = DEFAULT_STREAM_FLUSH_DECISIONS
    stream_flush_sec: float = DEFAULT_STREAM_FLUSH_SEC
    stream_poll_sec: float = DEFAULT_STREAM_POLL_SEC
    stream_collect_timeout_sec: float = DEFAULT_STREAM_COLLECT_TIMEOUT_SEC
    stream_vm_stall_timeout_sec: float = DEFAULT_STREAM_VM_STALL_TIMEOUT_SEC
    stream_fleet_stall_timeout_sec: float = DEFAULT_STREAM_FLEET_STALL_TIMEOUT_SEC
    max_staging_bytes: int = DEFAULT_MAX_STAGING_BYTES
    min_controller_free_bytes: int = DEFAULT_MIN_CONTROLLER_FREE_BYTES
    unit_keep_prob: Optional[float] = None
    micro_keep_prob: Optional[float] = None
    scenario_bank_dir: str = ""
    scenario_share: float = 0.0
    macro_eps: float = 0.0
    hold_complete_crn_groups: Optional[bool] = None

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(f"Invalid mode {self.mode!r}; expected one of {VALID_MODES}")
        self.actor_mode = str(self.actor_mode or "batch").strip().lower()
        if self.actor_mode not in VALID_ACTOR_MODES:
            raise ValueError(f"Invalid actor_mode {self.actor_mode!r}; expected one of {VALID_ACTOR_MODES}")
        self.max_policy_lag = max(0, int(self.max_policy_lag))
        self.stream_flush_games = max(1, int(self.stream_flush_games))
        self.stream_flush_decisions = max(1, int(self.stream_flush_decisions))
        self.stream_flush_sec = max(0.05, float(self.stream_flush_sec))
        self.stream_poll_sec = max(0.01, float(self.stream_poll_sec))
        self.stream_collect_timeout_sec = max(1.0, float(self.stream_collect_timeout_sec))
        self.stream_vm_stall_timeout_sec = max(1.0, float(self.stream_vm_stall_timeout_sec))
        self.stream_fleet_stall_timeout_sec = max(1.0, float(self.stream_fleet_stall_timeout_sec))
        self.max_staging_bytes = max(0, int(self.max_staging_bytes))
        self.min_controller_free_bytes = max(0, int(self.min_controller_free_bytes))
        if self.trainer_backend not in VALID_TRAINER_BACKENDS:
            raise ValueError(
                f"Invalid trainer_backend {self.trainer_backend!r}; expected one of {VALID_TRAINER_BACKENDS}"
            )
        self.anchor_mode = str(self.anchor_mode or DEFAULT_ONLINE_ANCHOR_MODE).strip().lower()
        if self.anchor_mode not in VALID_ONLINE_ANCHOR_MODES:
            raise ValueError(
                f"Invalid anchor_mode {self.anchor_mode!r}; expected one of {VALID_ONLINE_ANCHOR_MODES}"
            )
        if self.anchor_mode == "dual_anchor" and self.trainer_backend == "fast_single_process":
            raise ValueError("anchor_mode='dual_anchor' requires trainer_backend='real_bnw_rl'")
        self.frozen_ref_cvfc = str(self.frozen_ref_cvfc or "").strip()
        if self.anchor_mode == "dual_anchor" and not self.frozen_ref_cvfc:
            if str(self.init_cvfc or "").strip():
                self.frozen_ref_cvfc = str(self.init_cvfc).strip()
            else:
                arm_d_candidate = REPO_ROOT / DEFAULT_ARM_D_CVFC_REL
                if arm_d_candidate.is_file():
                    self.frozen_ref_cvfc = str(arm_d_candidate)
        self.dual_anchor_sub12_coef = max(0.0, float(self.dual_anchor_sub12_coef))
        self.dual_anchor_sub1_peace_coef = max(0.0, float(self.dual_anchor_sub1_peace_coef))
        self.plan_aux_coef = max(0.0, float(self.plan_aux_coef))
        self.cap_risk_aux_coef = max(0.0, float(self.cap_risk_aux_coef))
        explicit_profile = str(self.engine_profile or "").strip().lower()
        self.engine_profile = resolve_engine_profile(explicit_profile or None, binary=self.binary)
        if explicit_profile in VALID_ENGINE_PROFILES and self.binary == DEFAULT_BINARY:
            self.binary = ENGINE_PROFILES[self.engine_profile]["remote_binary"]
        self.binary = validate_remote_binary_path(self.binary)
        self.unit_keep_prob, self.micro_keep_prob = resolve_keep_probs(
            self.engine_profile, self.unit_keep_prob, self.micro_keep_prob
        )
        self.games_per_vm = max(1, int(self.games_per_vm))
        self.group_k = max(1, int(self.group_k))
        if self.hold_complete_crn_groups is None:
            self.hold_complete_crn_groups = bool(self.group_k >= 2 and float(self.crn_grpo_weight or 0.0) > 0.0)
        else:
            self.hold_complete_crn_groups = bool(self.hold_complete_crn_groups) and self.group_k >= 2
        self.seed_base = int(self.seed_base)
        self.claims_dir = Path(self.claims_dir)
        self.queue_path = Path(self.queue_path)
        self.ledger_path = Path(self.ledger_path)
        if self.budget_state_path is not None:
            self.budget_state_path = Path(self.budget_state_path)
        if self.halt_lock_path is not None:
            self.halt_lock_path = Path(self.halt_lock_path)
        if self.work_dir is None:
            self.work_dir = DEFAULT_WORK_ROOT / self.lineage_id
        else:
            self.work_dir = Path(self.work_dir)
        if self.dry_run:
            if self.claims_dir == DEFAULT_CLAIMS_DIR:
                self.claims_dir = self.work_dir / "dry_run_claims"
            if self.queue_path == DEFAULT_QUEUE_PATH:
                self.queue_path = self.work_dir / "dry_run_candidates.jsonl"
        self.max_consecutive_rollbacks = max(1, int(self.max_consecutive_rollbacks))
        self.max_decisions_per_update = max(0, int(self.max_decisions_per_update or 0))
        self.shared_gpu_queue = bool(self.shared_gpu_queue)
        self.shared_gpu_poll_sec = max(0.01, float(self.shared_gpu_poll_sec))
        self.shared_gpu_wait_timeout_sec = max(1.0, float(self.shared_gpu_wait_timeout_sec))
        self.keep_last_batches = max(0, int(self.keep_last_batches))
        self.v_win_min = float(self.v_win_min)
        self.v_win_max = float(self.v_win_max)
        if not (math.isfinite(self.v_win_min) and math.isfinite(self.v_win_max) and self.v_win_max > self.v_win_min):
            raise ValueError(f"Invalid v_win range: [{self.v_win_min}, {self.v_win_max}]")
        self.bptt_len = int(self.bptt_len)
        self.bptt_burn_in = int(self.bptt_burn_in)
        self.minibatch_size = int(self.minibatch_size)
        if self.bptt_len < 1:
            raise ValueError(f"Invalid bptt_len: {self.bptt_len}; expected >= 1")
        if self.bptt_burn_in < 0:
            raise ValueError(f"Invalid bptt_burn_in: {self.bptt_burn_in}; expected >= 0")
        if self.minibatch_size < 64:
            raise ValueError(f"Invalid minibatch_size: {self.minibatch_size}; expected >= 64")
        self.ema_kl_coef = max(0.0, float(self.ema_kl_coef))
        self.threat_kl_peace_mult = max(0.0, float(self.threat_kl_peace_mult))
        self.val_frac = float(self.val_frac)
        if not (math.isfinite(self.val_frac) and 0.0 <= self.val_frac < 1.0):
            raise ValueError(f"Invalid val_frac: {self.val_frac!r}; expected finite value in [0.0, 1.0)")


# Injectable hooks for clean production wiring AND deterministic unit testing
CollectBatchFn = Callable[[int, Path, CurriculumMix], OnlineTelemetry]
TrainStepFn = Callable[[int, Path, Path, Path, OnlineTelemetry, OnlineRLConfig], Tuple[Path, OnlineTelemetry]]
FrontierVGSFn = Callable[[int, Path, OnlineRLConfig], Dict[str, Any]]
RunCmdFn = Callable[..., subprocess.CompletedProcess]


def _parse_last_json_object(text: str) -> Dict[str, Any]:
    """Extract the last valid JSON dict from stdout (handles log lines before JSON payload)."""
    s = (text or "").strip()
    if not s:
        return {}
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    for line in reversed(s.splitlines()):
        cand = line.strip()
        if not cand.startswith("{"):
            continue
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return {}


_WORKER_BUNDLE_TARBALL_LOCK = threading.Lock()
_WORKER_BUNDLE_TARBALL_PATH: Optional[Path] = None


def _cleanup_worker_bundle_tarball() -> None:
    global _WORKER_BUNDLE_TARBALL_PATH
    p = _WORKER_BUNDLE_TARBALL_PATH
    _WORKER_BUNDLE_TARBALL_PATH = None
    if p is not None:
        try:
            if p.exists():
                p.unlink()
        except OSError:
            pass


atexit.register(_cleanup_worker_bundle_tarball)


def _get_cached_worker_bundle_tarball() -> Path:
    """Build and cache a single `.tar.gz` containing `WORKER_BUNDLE_FILES` + package `__init__.py` once per process."""
    global _WORKER_BUNDLE_TARBALL_PATH
    with _WORKER_BUNDLE_TARBALL_LOCK:
        if _WORKER_BUNDLE_TARBALL_PATH is not None and _WORKER_BUNDLE_TARBALL_PATH.is_file():
            return _WORKER_BUNDLE_TARBALL_PATH
        tmp_dir = Path(tempfile.gettempdir())
        dst = tmp_dir / f"civ5_worker_bundle_{os.getpid()}.tar.gz"
        tmp_dst = tmp_dir / f".civ5_worker_bundle_{os.getpid()}.{threading.get_ident()}.tmp.tar.gz"
        try:
            with tarfile.open(str(tmp_dst), "w:gz") as tf:
                for local_rel, remote_rel in WORKER_BUNDLE_FILES:
                    src = REPO_ROOT / local_rel
                    if src.is_file():
                        tf.add(str(src), arcname=remote_rel)
                for init_rel in (
                    "src/civ_ai/__init__.py",
                    "src/civ_ai/civ5/__init__.py",
                    "src/civ_ai/civ5/eval/__init__.py",
                    "src/civ_ai/civ5/training/__init__.py",
                ):
                    info = tarfile.TarInfo(name=init_rel)
                    info.size = 0
                    info.mode = 0o644
                    tf.addfile(info, io.BytesIO(b""))
            os.replace(str(tmp_dst), str(dst))
        except Exception:
            try:
                if tmp_dst.exists():
                    tmp_dst.unlink()
            except OSError:
                pass
            raise
        _WORKER_BUNDLE_TARBALL_PATH = dst
        return dst


class OnlineRLLineage:
    """Orchestrates one continuous async online RL lineage with moving anchor & hard safety."""

    def __init__(
        self,
        config: OnlineRLConfig,
        *,
        fleet: Optional[SpotFleetManager] = None,
        curriculum: Optional[CurriculumScheduler] = None,
        thresholds: Optional[KillSwitchThresholds] = None,
        collect_batch_fn: Optional[CollectBatchFn] = None,
        train_step_fn: Optional[TrainStepFn] = None,
        vgs_fn: Optional[FrontierVGSFn] = None,
        run_cmd_fn: Optional[RunCmdFn] = None,
        transfer_cmd_fn: Optional[RunCmdFn] = None,
        enable_remote_staging: Optional[bool] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self.work_dir = Path(config.work_dir)  # type: ignore[arg-type]
        self.checkpoints_dir = self.work_dir / "checkpoints"
        self.manifest_path = self.work_dir / "manifest.json"
        self.iterations_log_path = self.work_dir / "iterations.jsonl"
        self.telemetry_log_path = self.work_dir / "telemetry.jsonl"
        self.alerts_log_path = self.work_dir / "alerts.jsonl"
        self.thresholds = thresholds or KillSwitchThresholds(
            min_t100_cities=float(config.min_t100_cities),
            max_dow_rate=float(config.max_dow_rate),
        )

        self.owner = f"online_rl:{config.lineage_id}"
        self.fleet = fleet or SpotFleetManager(
            owner=self.owner,
            claims_dir=config.claims_dir,
            lease_ttl_sec=config.lease_ttl_sec,
            dry_run=config.dry_run,
        )
        self.curriculum = curriculum or CurriculumScheduler(initial_stage=config.curriculum_stage)
        self.collect_batch_fn = collect_batch_fn
        self.train_step_fn = train_step_fn
        self.vgs_fn = vgs_fn
        self.run_cmd_fn: RunCmdFn = run_cmd_fn or subprocess.run
        self.transfer_cmd_fn: RunCmdFn = transfer_cmd_fn or self.run_cmd_fn
        if enable_remote_staging is None:
            self._enable_remote_staging = (not config.dry_run) and (
                run_cmd_fn is None or transfer_cmd_fn is not None
            )
        else:
            self._enable_remote_staging = bool(enable_remote_staging) and (not config.dry_run)
        self.sleep_fn = sleep_fn
        self.clock_fn = clock_fn

        self.stop_event = threading.Event()
        self._shared_gpu_node: Optional[VMNode] = (
            parse_gpu_vm_spec(config.gpu_vm) if config.shared_gpu_queue else None
        )
        self._stage_lock = threading.RLock()
        self._staged_cpu_vms: set[str] = set()
        self._cpu_vm_cvfc_sha: Dict[str, str] = {}
        self._vm_pushed_policy: Dict[str, Tuple[int, str]] = {}
        self._vm_engine_sha256: Dict[str, str] = {}
        self._staged_gpu_banks: Dict[str, str] = {}
        self._gpu_python_exe: Dict[str, str] = {}
        self._streaming_actors: Dict[str, Dict[str, Any]] = {}
        self._streaming_vm_index_map: Dict[str, int] = {}
        self._next_streaming_vm_index: int = 0
        self._vm_last_usable_chunk_ts: Dict[str, float] = {}
        self._vm_stall_restarts: Dict[str, int] = {}
        self._evicted_cpu_vms: set[str] = set()
        self._fleet_last_usable_decision_ts: Optional[float] = None
        self._in_backfill: bool = False
        self._last_backfill_attempt_ts: Optional[float] = None
        self._target_cpu_vm_count, self._cpu_vm_pool = parse_cpu_vm_spec(config.cpu_vms)
        self._spend_segments: List[Tuple[float, float, float]] = []
        self._terminal_experiment_recorded: bool = False
        self._stale_chunks_dropped_total: int = 0
        self._foreign_chunks_dropped_total: int = 0
        self._vm_health: Dict[str, Dict[str, Any]] = {}
        self._last_push_errors: Dict[str, str] = {}
        self._known_policy_shas: set[str] = set()
        self._batch_accum: Dict[int, Dict[str, Any]] = {}
        self._short_stream_merge: Optional[Tuple[int, int]] = None
        self.consumed_chunks_path: Path = self.work_dir / "consumed_chunks.json"
        self._consumed_chunks: Dict[str, Dict[str, Any]] = self._load_consumed_chunks()

        # Core moving-anchor / dual-anchor lineage state
        init_path = Path(config.init_cvfc) if config.init_cvfc else (self.checkpoints_dir / "pi_0000.cvfc")
        self.init_cvfc: Path = init_path
        self.current_cvfc: Path = init_path
        self.anchor_cvfc: Path = init_path  # Moving anchor pi_{k-1} for next update
        self.frozen_ref_cvfc: Optional[Path] = (
            Path(config.frozen_ref_cvfc)
            if config.frozen_ref_cvfc
            else (init_path if config.anchor_mode == "dual_anchor" else None)
        )
        self.prev_cvfc: Optional[Path] = None
        self.prev_ref_state: Optional[Dict[str, Any]] = None

        self.iteration: int = 0
        self.accepted_steps: int = 0
        self.ref_resets_count: int = 0
        self.last_ref_reset_step: int = 0
        self.rollbacks: int = 0
        self.consecutive_rollbacks: int = 0
        self.last_rollback_info: Optional[Dict[str, Any]] = None
        self.last_vgs_iteration: int = 0
        self.last_gate_iteration: int = 0
        self.baseline_t200_sci: Optional[float] = None
        self.baseline_wr: Optional[float] = None
        self.baseline_bankrupt_turns: Optional[float] = None
        self.baseline_t100_cities: Optional[float] = None
        self.baseline_prince_wr: Optional[float] = None
        self.baseline_prince_games: Optional[int] = None
        self.baseline_archipelago_wr: Optional[float] = None
        self.baseline_archipelago_games: Optional[int] = None

        self.session_spend_usd: float = 0.0
        self._last_spend_clock: Optional[float] = None
        self.status: str = "initialized"
        self.halt_reason: str = ""
        self.signal_health_quarantine: Optional[Dict[str, Any]] = None
        local_bin = resolve_local_binary_path(
            config.binary,
            config.engine_profile,
            required=False,
        )
        self.engine_sha256: str = (
            sha256_file_full(local_bin) if local_bin is not None else f"{config.engine_profile}_unverified"
        )
        self.history: List[Dict[str, Any]] = []
        self.vgs_runs: List[Dict[str, Any]] = []
        self.outer_gates_enqueued: List[Dict[str, Any]] = []
        self.outer_gate_results: List[Dict[str, Any]] = []
        self.val_losses: List[float] = []
        self.escalation_alerts: List[Dict[str, Any]] = []
        self.league_pool: List[str] = [str(init_path)]
        self._register_known_policy_sha(self.init_cvfc)
        if config.resume and self.manifest_path.is_file():
            self._load_resume_state()
        for ckpt_p in (self.init_cvfc, self.current_cvfc, self.anchor_cvfc, self.prev_cvfc):
            self._register_known_policy_sha(ckpt_p)

    def _register_known_policy_sha(self, path_or_sha: Optional[Union[str, Path]]) -> str:
        """Record a valid policy checkpoint SHA-256 belonging to this lineage."""
        if path_or_sha is None:
            return ""
        raw = str(path_or_sha).strip()
        if not raw:
            return ""
        sha = ""
        if len(raw) == 64 and all(c in "0123456789abcdefABCDEF" for c in raw):
            sha = raw.lower()
        else:
            p = Path(raw)
            if p.is_file():
                sha = sha256_file_full(p)
        if sha:
            with self._stage_lock:
                self._known_policy_shas.add(sha)
        return sha

    def _ensure_vm_health(self, vm_name: str) -> Dict[str, Any]:
        with self._stage_lock:
            rec = self._vm_health.get(vm_name)
            if rec is None:
                rec = {
                    "stage_status": "pending",
                    "last_error": "",
                    "actor_pid": 0,
                    "chunks_pulled": 0,
                    "last_usable_chunk_ts": None,
                    "consecutive_failures": 0,
                    "consecutive_ssh_failures": 0,
                    "stocked_out": False,
                }
                self._vm_health[vm_name] = rec
            return rec

    def _snapshot_vm_health(self) -> Dict[str, Dict[str, Any]]:
        """Build a manifest-safe snapshot of per-VM staging, actor, pull, and stockout health."""
        snap: Dict[str, Dict[str, Any]] = {}
        with self._stage_lock:
            for vn, rec in self._vm_health.items():
                snap[vn] = {
                    "stage_status": str(rec.get("stage_status", "pending")),
                    "last_error": str(rec.get("last_error", "")),
                    "actor_pid": int(rec.get("actor_pid", 0) or 0),
                    "chunks_pulled": int(rec.get("chunks_pulled", 0) or 0),
                    "last_usable_chunk_ts": rec.get("last_usable_chunk_ts"),
                    "consecutive_failures": int(rec.get("consecutive_failures", 0) or 0),
                    "stocked_out": bool(rec.get("stocked_out", False)),
                }
        for vn in self.fleet.active_cpu_vms:
            if vn not in snap:
                actor_rec = self._streaming_actors.get(vn)
                snap[vn] = {
                    "stage_status": "ready" if actor_rec else "pending",
                    "last_error": "",
                    "actor_pid": int(actor_rec.get("pid", 0) or 0) if actor_rec else 0,
                    "chunks_pulled": 0,
                    "last_usable_chunk_ts": None,
                    "consecutive_failures": 0,
                    "stocked_out": False,
                }
        for entry in list(getattr(self.fleet, "stocked_out", []) or []):
            tok = str(entry or "")
            if ":" in tok:
                vn, err = tok.split(":", 1)
            else:
                vn, err = tok, "stockout"
            vn = vn.strip()
            if not vn:
                continue
            if vn not in snap:
                snap[vn] = {
                    "stage_status": "stocked_out",
                    "last_error": err.strip(),
                    "actor_pid": 0,
                    "chunks_pulled": 0,
                    "last_usable_chunk_ts": None,
                    "consecutive_failures": 0,
                    "stocked_out": True,
                }
            else:
                snap[vn]["stocked_out"] = True
                if not snap[vn]["last_error"]:
                    snap[vn]["last_error"] = err.strip()
        return snap

    def _load_resume_state(self) -> None:
        """Restore lineage state from existing `manifest.json` when `--resume` is set."""
        data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.iteration = int(data.get("iteration", 0) or 0)
        self.accepted_steps = int(data.get("accepted_steps", 0) or 0)
        self.rollbacks = int(data.get("rollbacks", 0) or 0)
        self.consecutive_rollbacks = int(data.get("consecutive_rollbacks", 0) or 0)
        if isinstance(data.get("last_rollback_info"), Mapping):
            self.last_rollback_info = dict(data["last_rollback_info"])
        else:
            self.last_rollback_info = None
        if data.get("current_cvfc"):
            self.current_cvfc = Path(str(data["current_cvfc"]))
        if data.get("anchor_cvfc"):
            self.anchor_cvfc = Path(str(data["anchor_cvfc"]))
        if data.get("frozen_ref_cvfc"):
            self.frozen_ref_cvfc = Path(str(data["frozen_ref_cvfc"]))
        if data.get("prev_cvfc"):
            self.prev_cvfc = Path(str(data["prev_cvfc"]))
        self.prev_ref_state = data.get("prev_ref_state")
        self.ref_resets_count = int(data.get("ref_resets_count", 0) or 0)
        self.last_ref_reset_step = int(data.get("last_ref_reset_step", 0) or 0)
        if isinstance(data.get("curriculum_state"), Mapping):
            self.curriculum = CurriculumScheduler.from_state_dict(data["curriculum_state"])
        self.last_vgs_iteration = int(data.get("last_vgs_iteration", 0) or 0)
        self.last_gate_iteration = int(data.get("last_gate_iteration", 0) or 0)
        for attr in (
            "baseline_t200_sci",
            "baseline_wr",
            "baseline_bankrupt_turns",
            "baseline_t100_cities",
            "baseline_prince_wr",
            "baseline_archipelago_wr",
        ):
            if data.get(attr) is not None:
                setattr(self, attr, float(data[attr]))
        for int_attr in ("baseline_prince_games", "baseline_archipelago_games"):
            if data.get(int_attr) is not None:
                iv = _coerce_positive_int(data.get(int_attr))
                if iv is not None:
                    setattr(self, int_attr, iv)
        if isinstance(data.get("val_losses"), list):
            self.val_losses = [float(x) for x in data["val_losses"] if _coerce_finite_float(x) is not None]
        if isinstance(data.get("history"), list):
            self.history = list(data["history"])
        # Backfill any missing baseline_* fields from earliest historical telemetry (e.g. legacy manifest resume)
        if self.history:
            _baseline_backfill = (
                ("baseline_bankrupt_turns", "bankrupt_turns"),
                ("baseline_t100_cities", "t100_cities"),
                ("baseline_prince_wr", "prince_wr"),
                ("baseline_archipelago_wr", "archipelago_wr"),
                ("baseline_t200_sci", "rolling_t200_sci"),
                ("baseline_wr", "rolling_wr"),
            )
            ordered_hist = [h for h in self.history if isinstance(h, Mapping) and not h.get("rolled_back")] + [
                h for h in self.history if isinstance(h, Mapping) and h.get("rolled_back")
            ]
            for base_attr, tel_key in _baseline_backfill:
                if getattr(self, base_attr) is not None:
                    continue
                for h_rec in ordered_hist:
                    tel_m = h_rec.get("telemetry")
                    if isinstance(tel_m, Mapping):
                        fv = _coerce_finite_float(tel_m.get(tel_key))
                        if fv is not None:
                            setattr(self, base_attr, fv)
                            break
            for base_int_attr, tel_key in (
                ("baseline_prince_games", "prince_games"),
                ("baseline_archipelago_games", "archipelago_games"),
            ):
                if getattr(self, base_int_attr) is not None:
                    continue
                for h_rec in ordered_hist:
                    tel_m = h_rec.get("telemetry")
                    if isinstance(tel_m, Mapping):
                        iv = _coerce_positive_int(tel_m.get(tel_key))
                        if iv is not None:
                            setattr(self, base_int_attr, iv)
                            break
        if isinstance(data.get("league_pool"), list) and data["league_pool"]:
            self.league_pool = list(data["league_pool"])
            for lp in self.league_pool:
                self._register_known_policy_sha(lp)
        if isinstance(data.get("known_policy_shas"), list):
            for s in data["known_policy_shas"]:
                self._register_known_policy_sha(str(s))
        if isinstance(data.get("streaming_vm_index_map"), Mapping):
            self._streaming_vm_index_map = {
                str(k): int(v) for k, v in data["streaming_vm_index_map"].items()
            }
            max_idx = max(self._streaming_vm_index_map.values(), default=-1)
            saved_next = int(data.get("next_streaming_vm_index", max_idx + 1) or (max_idx + 1))
            self._next_streaming_vm_index = max(saved_next, max_idx + 1)
        if data.get("session_spend_usd") is not None:
            self.session_spend_usd = float(data["session_spend_usd"])
        print(
            f"[fc_online_rl:{self.config.lineage_id}] Resumed from iter={self.iteration}, "
            f"accepted={self.accepted_steps}, current={self.current_cvfc.name}, anchor={self.anchor_cvfc.name}",
            flush=True,
        )

    def _accrue_session_spend(self) -> float:
        now = float(self.clock_fn())
        if self._last_spend_clock is not None:
            t0 = float(self._last_spend_clock)
            if now > t0:
                dt_hr = (now - t0) / 3600.0
                delta = dt_hr * self.fleet.hourly_burn_rate_usd()
                if delta > 0.0:
                    self.session_spend_usd += delta
                    self._spend_segments.append((t0, now, delta))
        self._last_spend_clock = now
        return self.session_spend_usd

    def _uncovered_session_spend_since(self, since_ts: float) -> float:
        """Compute local session burn accrued strictly after `since_ts` (avoiding double-count with `budget_state.json`)."""
        cutoff = float(since_ts)
        uncovered = 0.0
        for t0, t1, delta in self._spend_segments:
            if t1 <= cutoff:
                continue
            if t0 >= cutoff:
                uncovered += delta
            else:
                span = t1 - t0
                if span > 0.0:
                    uncovered += delta * ((t1 - cutoff) / span)
        return uncovered

    def _log_escalation_alert(self, kind: str, message: str, details: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        alert = {
            "ts": utc_now_iso(),
            "lineage_id": self.config.lineage_id,
            "iteration": self.iteration,
            "kind": kind,
            "message": message,
            "details": dict(details or {}),
        }
        self.escalation_alerts.append(alert)
        append_jsonl(self.alerts_log_path, alert)
        print(f"[ESCALATION:{self.config.lineage_id}] {kind}: {message}", flush=True)
        return alert

    def build_manifest(self) -> Dict[str, Any]:
        val_loss_slope = _compute_linear_slope(self.val_losses[-10:]) if len(self.val_losses) >= 2 else None
        return {
            "lineage_id": self.config.lineage_id,
            "mode": self.config.mode,
            "status": self.status,
            "halt_reason": self.halt_reason,
            "iteration": self.iteration,
            "accepted_steps": self.accepted_steps,
            "accepted_updates": self.accepted_steps,
            "rollbacks": self.rollbacks,
            "consecutive_rollbacks": self.consecutive_rollbacks,
            "max_consecutive_rollbacks": self.config.max_consecutive_rollbacks,
            "last_rollback_info": dict(self.last_rollback_info) if isinstance(self.last_rollback_info, Mapping) else None,
            "init_cvfc": str(self.init_cvfc),
            "current_cvfc": str(self.current_cvfc),
            "current_sha256": sha256_file_short(self.current_cvfc),
            "anchor_mode": self.config.anchor_mode,
            "anchor_cvfc": str(self.anchor_cvfc),
            "anchor_sha256": sha256_file_short(self.anchor_cvfc),
            "frozen_ref_cvfc": str(self.frozen_ref_cvfc) if self.frozen_ref_cvfc is not None else None,
            "ref_resets_count": self.ref_resets_count,
            "last_ref_reset_step": self.last_ref_reset_step,
            "prev_ref_state": self.prev_ref_state,
            "prev_cvfc": str(self.prev_cvfc) if self.prev_cvfc is not None else None,
            "engine_profile": self.config.engine_profile,
            "engine_binary": self.config.binary,
            "engine_sha256": self.engine_sha256,
            "engine_env": build_engine_actor_env(self.config.engine_profile),
            "baseline_id": self.config.baseline_id,
            "queue_path": str(self.config.queue_path),
            "hyperparams": {
                "anchor_mode": self.config.anchor_mode,
                "loss": self.config.loss,
                "lr": self.config.lr,
                "epochs": self.config.epochs,
                "target_kl": self.config.target_kl,
                "max_sub_kl_stop": self.config.max_sub_kl_stop,
                "sub12_kl_mult": self.config.sub12_kl_mult,
                "threat_kl_peace_mult": self.config.threat_kl_peace_mult,
                "ema_kl_coef": self.config.ema_kl_coef,
                "val_frac": self.config.val_frac,
                "dual_anchor_sub12_coef": self.config.dual_anchor_sub12_coef,
                "dual_anchor_sub1_peace_coef": self.config.dual_anchor_sub1_peace_coef,
                "clip_eps": self.config.clip_eps,
                "clip_eps_high": self.config.clip_eps_high,
                "dr_grpo": self.config.dr_grpo,
                "dynamic_sampling_min_std": self.config.dynamic_sampling_min_std,
                "ref_reset_every": self.config.ref_reset_every,
                "pbrs_critic_pt": self.config.pbrs_critic_pt,
                "pbrs_coef": self.config.pbrs_coef,
                "pbrs_clip": self.config.pbrs_clip,
                "plan_aux_coef": self.config.plan_aux_coef,
                "macro_eps": self.config.macro_eps,
                "cap_risk_aux_coef": self.config.cap_risk_aux_coef,
                "preserve_bank": self.config.preserve_bank,
                "space_bank": self.config.space_bank,
                "space_coef": self.config.space_coef,
                "gamma": self.config.gamma,
                "update_interval_sec": self.config.update_interval_sec,
                "min_decisions_per_update": self.config.min_decisions_per_update,
                "max_decisions_per_update": self.config.max_decisions_per_update,
                "shared_gpu_queue": self.config.shared_gpu_queue,
                "outer_gate_every": self.config.outer_gate_every,
                "vgs_every": self.config.vgs_every,
                "trainer_backend": self.config.trainer_backend,
                "keep_last_batches": self.config.keep_last_batches,
                "v_win_min": self.config.v_win_min,
                "v_win_max": self.config.v_win_max,
                "bptt_len": self.config.bptt_len,
                "bptt_burn_in": self.config.bptt_burn_in,
                "actor_mode": self.config.actor_mode,
                "max_policy_lag": self.config.max_policy_lag,
                "stream_flush_games": self.config.stream_flush_games,
                "stream_flush_decisions": self.config.stream_flush_decisions,
                "stream_flush_sec": self.config.stream_flush_sec,
            },
            "actor_mode": self.config.actor_mode,
            "stale_chunks_dropped_total": int(self._stale_chunks_dropped_total),
            "foreign_chunks_dropped_total": int(self._foreign_chunks_dropped_total),
            "streaming_vm_index_map": {str(k): int(v) for k, v in self._streaming_vm_index_map.items()},
            "next_streaming_vm_index": int(self._next_streaming_vm_index),
            "known_policy_shas": sorted(self._known_policy_shas),
            "vm_health": self._snapshot_vm_health(),
            "curriculum": self.curriculum.current_mix().to_dict(),
            "curriculum_mix_spec_json": self.curriculum.to_mix_spec_json(),
            "curriculum_state": self.curriculum.to_state_dict(),
            "last_vgs_iteration": self.last_vgs_iteration,
            "last_gate_iteration": self.last_gate_iteration,
            "baseline_t200_sci": self.baseline_t200_sci,
            "baseline_wr": self.baseline_wr,
            "baseline_bankrupt_turns": self.baseline_bankrupt_turns,
            "baseline_t100_cities": self.baseline_t100_cities,
            "baseline_prince_wr": self.baseline_prince_wr,
            "baseline_prince_games": self.baseline_prince_games,
            "baseline_archipelago_wr": self.baseline_archipelago_wr,
            "baseline_archipelago_games": self.baseline_archipelago_games,
            "val_losses": list(self.val_losses[-20:]),
            "val_loss_slope": val_loss_slope,
            "session_spend_usd": round(self.session_spend_usd, 4),
            "active_cpu_vms": [
                {"name": v["name"], "zone": v["zone"], "worker_cap": v["worker_cap"]}
                for v in self.fleet.active_cpu_vms.values()
            ],
            "active_gpu_vm": (
                {"name": self.fleet.active_gpu_vm["name"], "zone": self.fleet.active_gpu_vm["zone"]}
                if self.fleet.active_gpu_vm
                else None
            ),
            "outer_gates_enqueued": len(self.outer_gates_enqueued),
            "outer_gate_results": list(self.outer_gate_results[-20:]),
            "vgs_runs": len(self.vgs_runs),
            "escalation_alerts": list(self.escalation_alerts[-20:]),
            "signal_health_quarantine": self.signal_health_quarantine,
            "league_pool": list(self.league_pool[-16:]),
            "history": self.history[-50:],
            "updated_at": utc_now_iso(),
        }

    def save_manifest_atomic(self) -> Dict[str, Any]:
        payload = self.build_manifest()
        write_json_atomic(self.manifest_path, payload)
        return payload

    def _publish_hot_reload(self) -> HotReloadState:
        return publish_hot_reload_pointer(
            self.work_dir,
            source_cvfc=self.current_cvfc,
            version=self.accepted_steps,
            curriculum_mix=self.curriculum.current_mix().to_dict(),
        )

    def _stage_binary_on_vm(self, ip: str, vm_name: str) -> str:
        """Fail-closed verify or upload the pinned local v24/v25/v25_2 binary to persistent `/home/guido/civ5-work/bin/...`."""
        remote_bin = validate_remote_binary_path(self.config.binary)
        local_bin = resolve_local_binary_path(remote_bin, self.config.engine_profile, required=True)
        assert local_bin is not None
        expected_sha = sha256_file_full(local_bin)
        if not expected_sha:
            raise RuntimeError(
                f"Failed computing sha256 for local binary {local_bin} (profile={self.config.engine_profile})"
            )
        chk_cmd = (
            f"if [ -x {shlex.quote(remote_bin)} ]; then "
            f"sha256sum {shlex.quote(remote_bin)} | awk '{{print $1}}'; "
            f"else echo NEED_BIN; fi"
        )
        proc = self.transfer_cmd_fn(
            [*_ssh_base(ip), chk_cmd],
            capture_output=True,
            text=True,
            timeout=SSH_TIMEOUT_SEC,
        )
        rem_sha = (proc.stdout or "").strip() if proc.returncode == 0 else "NEED_BIN"
        if proc.returncode == 0 and rem_sha and rem_sha != "NEED_BIN" and rem_sha == expected_sha:
            with self._stage_lock:
                self._vm_engine_sha256[vm_name] = rem_sha
                self.engine_sha256 = expected_sha
            return rem_sha

        remote_parent = str(Path(remote_bin).parent)
        remote_tmp = f"{remote_bin}.tmp.{os.getpid()}"
        mk = self.transfer_cmd_fn(
            [*_ssh_base(ip), f"mkdir -p {shlex.quote(remote_parent)}"],
            capture_output=True,
            text=True,
            timeout=SSH_TIMEOUT_SEC,
        )
        if mk.returncode != 0:
            raise RuntimeError(f"Failed creating {remote_parent} on {vm_name}: {(mk.stderr or mk.stdout)[:200]}")
        _scp_to_vm(local_bin, ip, remote_tmp, run_cmd_fn=self.transfer_cmd_fn, timeout=SCP_TIMEOUT_SEC)
        fin = self.transfer_cmd_fn(
            [
                *_ssh_base(ip),
                f"mv -f {shlex.quote(remote_tmp)} {shlex.quote(remote_bin)} && "
                f"chmod +x {shlex.quote(remote_bin)} && "
                f"sha256sum {shlex.quote(remote_bin)} | awk '{{print $1}}'",
            ],
            capture_output=True,
            text=True,
            timeout=SSH_TIMEOUT_SEC,
        )
        if fin.returncode != 0:
            raise RuntimeError(f"Failed finalizing binary on {vm_name}: {(fin.stderr or fin.stdout)[:200]}")
        verified_sha = (fin.stdout or "").strip()
        if not verified_sha or verified_sha != expected_sha:
            raise RuntimeError(
                f"Uploaded binary SHA mismatch on {vm_name}: got {verified_sha[:16]!r} != expected {expected_sha[:16]!r}"
            )
        with self._stage_lock:
            self._vm_engine_sha256[vm_name] = verified_sha
            self.engine_sha256 = expected_sha
        return verified_sha

    def _sync_worker_bundle_to_vm(self, ip: str, vm_name: str) -> str:
        """Sync `fc_online_actor_worker.py` and its zero-torch helpers via one cached `.tar.gz` archive."""
        worker_root = f"{self.config.remote_work_root}/_worker"
        bundle_tgz = _get_cached_worker_bundle_tarball()
        remote_tgz = f"{worker_root}/._worker_bundle_{os.getpid()}_{threading.get_ident()}.tar.gz"
        mk = self.transfer_cmd_fn(
            [*_ssh_base(ip), f"mkdir -p {shlex.quote(worker_root)}"],
            capture_output=True,
            text=True,
            timeout=SSH_TIMEOUT_SEC,
        )
        if mk.returncode != 0:
            raise RuntimeError(f"Failed preparing worker dir on {vm_name}: {(mk.stderr or mk.stdout)[:200]}")
        _scp_to_vm(
            bundle_tgz,
            ip,
            remote_tgz,
            run_cmd_fn=self.transfer_cmd_fn,
            timeout=SCP_TIMEOUT_SEC,
        )
        run_ns = self._stream_run_namespace()
        unp_cmd = (
            f"rm -rf /tmp/fc_fleet_work_* /tmp/fc_eval_* /tmp/fc_v2* /tmp/v26_* 2>/dev/null || true; "
            f"find {shlex.quote(self.config.remote_work_root)} -maxdepth 1 -mindepth 1 "
            f"! -name _worker ! -name {shlex.quote(run_ns)} -mmin +90 -exec rm -rf {{}} + 2>/dev/null || true; "
            f"tar -xzf {shlex.quote(remote_tgz)} -C {shlex.quote(worker_root)} && "
            f"rm -f {shlex.quote(remote_tgz)} && "
            f"test -f {shlex.quote(worker_root)}/scripts/fc_online_actor_worker.py"
        )
        r = self.transfer_cmd_fn(
            [*_ssh_base(ip), unp_cmd],
            capture_output=True,
            text=True,
            timeout=SSH_TIMEOUT_SEC,
        )
        if r.returncode != 0:
            raise RuntimeError(f"Failed extracting worker bundle on {vm_name}: {(r.stderr or r.stdout)[:200]}")
        return f"{worker_root}/scripts/fc_online_actor_worker.py"

    def _stage_checkpoint_on_cpu_vm(self, ip: str, vm_name: str, current_cvfc: Path) -> str:
        """Atomically stage `current_cvfc` to `<remote_work_root>/<run_ns>/hot_reload/latest.cvfc`."""
        remote_hot_dir = f"{self.config.remote_work_root}/{self._stream_run_namespace()}/hot_reload"
        remote_cvfc = f"{remote_hot_dir}/latest.cvfc"
        local_sha = sha256_file_short(current_cvfc) or str(current_cvfc)
        with self._stage_lock:
            if self._cpu_vm_cvfc_sha.get(vm_name) == local_sha:
                return remote_cvfc

        mk = self.transfer_cmd_fn(
            [*_ssh_base(ip), f"mkdir -p {shlex.quote(remote_hot_dir)}"],
            capture_output=True,
            text=True,
            timeout=SSH_TIMEOUT_SEC,
        )
        if mk.returncode != 0:
            raise RuntimeError(f"Failed creating hot_reload dir on {vm_name}: {(mk.stderr or mk.stdout)[:200]}")
        remote_tmp = f"{remote_cvfc}.tmp.{os.getpid()}"
        _scp_to_vm(current_cvfc, ip, remote_tmp, run_cmd_fn=self.transfer_cmd_fn, timeout=SCP_TIMEOUT_SEC)
        mv = self.transfer_cmd_fn(
            [*_ssh_base(ip), f"mv -f {shlex.quote(remote_tmp)} {shlex.quote(remote_cvfc)}"],
            capture_output=True,
            text=True,
            timeout=SSH_TIMEOUT_SEC,
        )
        if mv.returncode != 0:
            raise RuntimeError(f"Failed atomic checkpoint swap on {vm_name}: {(mv.stderr or mv.stdout)[:200]}")
        with self._stage_lock:
            self._cpu_vm_cvfc_sha[vm_name] = local_sha
        return remote_cvfc

    def _stage_scenario_bank_on_cpu_vm(self, ip: str, vm_name: str) -> str:
        """Stage causal scenario bank (`bank.tar.gz`) once per CPU VM and return remote bank dir."""
        loc_str = str(self.config.scenario_bank_dir or "").strip()
        if not loc_str or float(self.config.scenario_share or 0.0) <= 0.0:
            return ""
        loc_dir = Path(loc_str)
        if not (loc_dir / "manifest.json").is_file():
            raise FileNotFoundError(f"Scenario bank manifest not found: {loc_dir / 'manifest.json'}")
        rem_bank_dir = f"{self.config.remote_work_root}/{self._stream_run_namespace()}/scenario_bank"
        if not self._enable_remote_staging:
            return loc_str
        tgz = loc_dir / "bank.tar.gz"
        if not tgz.is_file():
            tmp_tgz = loc_dir / f".bank_{os.getpid()}.tar.gz"
            subprocess.run(
                ["tar", "-czf", str(tmp_tgz), "-C", str(loc_dir), "manifest.json", "saves"],
                check=True,
                capture_output=True,
                timeout=120.0,
            )
            os.replace(str(tmp_tgz), str(tgz))
        mk = self.transfer_cmd_fn(
            [*_ssh_base(ip), f"mkdir -p {shlex.quote(rem_bank_dir)}"],
            capture_output=True,
            text=True,
            timeout=SSH_TIMEOUT_SEC,
        )
        if mk.returncode != 0:
            raise RuntimeError(f"Failed preparing scenario_bank dir on {vm_name}: {(mk.stderr or mk.stdout)[:200]}")
        rem_tgz = f"{rem_bank_dir}/._bank_{os.getpid()}.tar.gz"
        _scp_to_vm(tgz, ip, rem_tgz, run_cmd_fn=self.transfer_cmd_fn, timeout=SCP_TIMEOUT_SEC)
        unp = self.transfer_cmd_fn(
            [
                *_ssh_base(ip),
                f"tar -xzf {shlex.quote(rem_tgz)} -C {shlex.quote(rem_bank_dir)} && rm -f {shlex.quote(rem_tgz)} && test -f {shlex.quote(rem_bank_dir)}/manifest.json",
            ],
            capture_output=True,
            text=True,
            timeout=SSH_TIMEOUT_SEC,
        )
        if unp.returncode != 0:
            raise RuntimeError(f"Failed extracting scenario_bank on {vm_name}: {(unp.stderr or unp.stdout)[:200]}")
        return rem_bank_dir

    def _ensure_cpu_vm_staged(
        self,
        ip: str,
        vm_name: str,
        current_cvfc: Path,
        *,
        skip_checkpoint: bool = False,
    ) -> Tuple[str, str]:
        """Ensure binary, worker bundle, optional scenario bank, and (in batch mode) `current_cvfc` are staged on a CPU VM."""
        worker_script = f"{self.config.remote_work_root}/_worker/scripts/fc_online_actor_worker.py"
        with self._stage_lock:
            already_bootstrapped = vm_name in self._staged_cpu_vms
        if not already_bootstrapped:
            self._stage_binary_on_vm(ip, vm_name)
            worker_script = self._sync_worker_bundle_to_vm(ip, vm_name)
            if str(self.config.scenario_bank_dir or "").strip() and float(self.config.scenario_share or 0.0) > 0.0:
                self._stage_scenario_bank_on_cpu_vm(ip, vm_name)
            with self._stage_lock:
                self._staged_cpu_vms.add(vm_name)
        if skip_checkpoint or self.config.actor_mode == "stream":
            return worker_script, self._stream_vm_paths(vm_name)["latest_cvfc"]
        remote_cvfc = self._stage_checkpoint_on_cpu_vm(ip, vm_name, current_cvfc)
        return worker_script, remote_cvfc

    def _sync_gpu_code_once(self, gpu_ip: str, gpu_name: str) -> None:
        """Sync patched learner & methodology modules to `remote_repo_dir` on the GPU VM once."""
        cache_key = f"{gpu_ip}:__gpu_code__"
        with self._stage_lock:
            if cache_key in self._staged_gpu_banks:
                return
        rr = self.config.remote_repo_dir.rstrip("/")
        if self.transfer_cmd_fn is subprocess.run:
            # Live GCP path: snapshot complete src/ + scripts/ ONCE per lineage run (reused across
            # mid-wave Spot GPU replacements so a replaced GPU never pulls newer repo commits mid-wave!)
            mk = self.transfer_cmd_fn(
                [*_ssh_base(gpu_ip), f"mkdir -p {shlex.quote(rr)}"],
                capture_output=True,
                text=True,
                timeout=SSH_TIMEOUT_SEC,
            )
            if mk.returncode != 0:
                raise RuntimeError(f"Failed preparing GPU code dir on {gpu_name}: {(mk.stderr or mk.stdout)[:200]}")
            snap_tgz = self.work_dir / "gpu_code_snapshot.tar.gz"
            with self._stage_lock:
                if not snap_tgz.is_file():
                    tmp_snap = self.work_dir / f"._gpu_code_sync_{os.getpid()}.tar.gz"
                    try:
                        tar_p = subprocess.run(
                            [
                                "tar",
                                "--exclude=__pycache__",
                                "--exclude=*.pyc",
                                "-czf",
                                str(tmp_snap),
                                "-C",
                                str(REPO_ROOT),
                                "src",
                                "scripts",
                            ],
                            capture_output=True,
                            text=True,
                            timeout=120.0,
                        )
                        if tar_p.returncode != 0:
                            raise RuntimeError(f"Failed creating GPU code tarball: {(tar_p.stderr or tar_p.stdout)[:200]}")
                        os.replace(str(tmp_snap), str(snap_tgz))
                    finally:
                        try:
                            if tmp_snap.exists():
                                tmp_snap.unlink()
                        except OSError:
                            pass
            remote_tgz = f"{rr}/._gpu_code_sync_{os.getpid()}.tar.gz"
            _scp_to_vm(snap_tgz, gpu_ip, remote_tgz, run_cmd_fn=self.transfer_cmd_fn, timeout=SCP_TIMEOUT_SEC)
            unp = self.transfer_cmd_fn(
                [
                    *_ssh_base(gpu_ip),
                    f"tar -xzf {shlex.quote(remote_tgz)} -C {shlex.quote(rr)} && rm -f {shlex.quote(remote_tgz)}",
                ],
                capture_output=True,
                text=True,
                timeout=SSH_TIMEOUT_SEC,
            )
            if unp.returncode != 0:
                raise RuntimeError(f"Failed extracting GPU code tarball on {gpu_name}: {(unp.stderr or unp.stdout)[:200]}")
        else:
            mk = self.transfer_cmd_fn(
                [
                    *_ssh_base(gpu_ip),
                    f"mkdir -p {shlex.quote(rr)}/scripts "
                    f"{shlex.quote(rr)}/src/civ_ai/civ5/training "
                    f"{shlex.quote(rr)}/src/civ_ai/civ5/models "
                    f"{shlex.quote(rr)}/src/civ_ai/civ5/eval",
                ],
                capture_output=True,
                text=True,
                timeout=SSH_TIMEOUT_SEC,
            )
            if mk.returncode != 0:
                raise RuntimeError(f"Failed preparing GPU code dir on {gpu_name}: {(mk.stderr or mk.stdout)[:200]}")
            for rel in GPU_CODE_SYNC_FILES:
                src = REPO_ROOT / rel
                if src.is_file():
                    _scp_to_vm(
                        src,
                        gpu_ip,
                        f"{rr}/{rel}",
                        run_cmd_fn=self.transfer_cmd_fn,
                        timeout=SCP_TIMEOUT_SEC,
                    )
        with self._stage_lock:
            self._staged_gpu_banks[cache_key] = rr

    def _resolve_gpu_python_once(self, gpu_ip: str, gpu_name: str, *, force_probe: bool = False) -> str:
        """Locate the CUDA-capable `python3` executable on the GPU VM once per session.

        Fails closed (raises RuntimeError) if no CUDA-capable Python is available on the
        GPU VM, preventing silent CPU fallback and host-RAM OOM (Bug #158).
        """
        with self._stage_lock:
            cached = self._gpu_python_exe.get(gpu_ip)
            if cached:
                return cached
        py_bin = "python3"
        if self.transfer_cmd_fn is subprocess.run or force_probe:
            probe_cmd = (
                'for p in /opt/conda/bin/python3 /usr/bin/python3 "$(command -v python3 2>/dev/null)"; do '
                'if [ -n "$p" ] && [ -x "$p" ] && "$p" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then '
                'echo "$p"; break; fi; done'
            )
            r = self.transfer_cmd_fn(
                [*_ssh_base(gpu_ip), probe_cmd],
                capture_output=True,
                text=True,
                timeout=SSH_TIMEOUT_SEC,
            )
            cand = (r.stdout or "").strip().splitlines()[0].strip() if (r.returncode == 0 and (r.stdout or "").strip()) else ""
            if not cand:
                err_tail = (r.stderr or "").strip()[-300:]
                raise RuntimeError(
                    f"[fc_online_rl] No CUDA-capable Python found on GPU learner {gpu_name} ({gpu_ip}) "
                    f"(rc={r.returncode}, stderr={err_tail!r}); refusing silent CPU fallback "
                    "(check nvidia-smi / NVIDIA kernel module for running kernel)"
                )
            py_bin = cand
            print(f"[fc_online_rl] Resolved CUDA python on {gpu_name}: {py_bin}", flush=True)
        with self._stage_lock:
            self._gpu_python_exe[gpu_ip] = py_bin
        return py_bin

    def _stage_gpu_bank_once(self, gpu_ip: str, bank_kind: str, local_bank: str) -> Optional[str]:
        """Upload optional `--preserve-bank` or `--space-bank` once per GPU VM session."""
        raw = str(local_bank or "").strip()
        if not raw:
            return None
        cache_key = f"{gpu_ip}:{bank_kind}:{raw}"
        if cache_key in self._staged_gpu_banks:
            return self._staged_gpu_banks[cache_key]
        src = Path(raw)
        if not src.is_file():
            # Already a remote GPU path; pass through verbatim
            self._staged_gpu_banks[cache_key] = raw
            return raw
        remote_banks_dir = f"{self.config.remote_work_root}/{self.config.lineage_id}/banks"
        remote_bank = f"{remote_banks_dir}/{bank_kind}_{src.name}"
        mk = self.transfer_cmd_fn(
            [*_ssh_base(gpu_ip), f"mkdir -p {shlex.quote(remote_banks_dir)}"],
            capture_output=True,
            text=True,
            timeout=SSH_TIMEOUT_SEC,
        )
        if mk.returncode != 0:
            raise RuntimeError(f"Failed creating GPU banks dir: {(mk.stderr or mk.stdout)[:200]}")
        _scp_to_vm(src, gpu_ip, remote_bank, run_cmd_fn=self.transfer_cmd_fn, timeout=SCP_TIMEOUT_SEC)
        self._staged_gpu_banks[cache_key] = remote_bank
        return remote_bank

    def _stage_gpu_frozen_ref_once(self, gpu_ip: str, frozen_ref_cvfc: Union[str, Path]) -> Path:
        """Upload frozen Arm D anchor (`--frozen-ref-cvfc`) once per GPU VM session for `dual_anchor`."""
        raw = str(frozen_ref_cvfc or "").strip()
        if not raw:
            raise ValueError("dual_anchor requires a non-empty frozen_ref_cvfc")
        cache_key = f"{gpu_ip}:frozen_ref:{raw}"
        if cache_key in self._staged_gpu_banks:
            return Path(self._staged_gpu_banks[cache_key])
        src = Path(raw)
        if not src.is_file():
            # Already a remote GPU path; pass through verbatim
            self._staged_gpu_banks[cache_key] = raw
            return Path(raw)
        remote_anchors_dir = f"{self.config.remote_work_root}/{self.config.lineage_id}/anchors"
        remote_frozen = f"{remote_anchors_dir}/frozen_ref_{src.name}"
        mk = self.transfer_cmd_fn(
            [*_ssh_base(gpu_ip), f"mkdir -p {shlex.quote(remote_anchors_dir)}"],
            capture_output=True,
            text=True,
            timeout=SSH_TIMEOUT_SEC,
        )
        if mk.returncode != 0:
            raise RuntimeError(f"Failed creating GPU anchors dir: {(mk.stderr or mk.stdout)[:200]}")
        _scp_to_vm(src, gpu_ip, remote_frozen, run_cmd_fn=self.transfer_cmd_fn, timeout=SCP_TIMEOUT_SEC)
        self._staged_gpu_banks[cache_key] = remote_frozen
        return Path(remote_frozen)

    def _load_consumed_chunks(self) -> Dict[str, Dict[str, Any]]:
        """Load persisted consumed chunk IDs from `<work_dir>/consumed_chunks.json`."""
        p = self.consumed_chunks_path
        if not p.is_file():
            return {}
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if isinstance(raw, dict):
            chunks_map = raw.get("consumed", raw)
            if isinstance(chunks_map, dict):
                return {
                    str(k): (dict(v) if isinstance(v, Mapping) else {"status": str(v)})
                    for k, v in chunks_map.items()
                }
            if isinstance(chunks_map, list):
                return {str(k): {"status": "consumed"} for k in chunks_map}
        elif isinstance(raw, list):
            return {str(k): {"status": "consumed"} for k in raw}
        return {}

    def _save_consumed_chunks(self) -> None:
        """Atomically persist consumed chunk IDs to `<work_dir>/consumed_chunks.json`."""
        with self._stage_lock:
            payload = {
                "lineage_id": self.config.lineage_id,
                "updated_at": utc_now_iso(),
                "count": len(self._consumed_chunks),
                "consumed": dict(self._consumed_chunks),
            }
        write_json_atomic(self.consumed_chunks_path, payload)

    def _mark_chunks_consumed(
        self,
        chunk_ids: Sequence[str],
        *,
        iteration: int,
        reason: str = "merged",
    ) -> None:
        if not chunk_ids:
            return
        now_iso = utc_now_iso()
        changed = False
        with self._stage_lock:
            for cid in chunk_ids:
                key = str(cid or "").strip()
                if not key:
                    continue
                if key not in self._consumed_chunks:
                    self._consumed_chunks[key] = {
                        "iteration": int(iteration),
                        "reason": str(reason),
                        "consumed_at": now_iso,
                    }
                    changed = True
        if changed:
            self._save_consumed_chunks()

    def _raise_fatal_cp_leak(
        self,
        *,
        cp_leak: int,
        source: str,
        iteration: int,
        chunk_meta: Optional[Mapping[str, Any]] = None,
        chunk_path: Optional[Union[str, Path]] = None,
        vm_name: str = "",
    ) -> None:
        """Persist Fog-of-War leak evidence and raise a fatal `RuntimeError` immediately."""
        evidence_path = self.work_dir / "cp_leak_evidence.json"
        eff_vm = str(
            vm_name
            or (chunk_meta.get("vm_name", "") if isinstance(chunk_meta, Mapping) else "")
        )
        evidence = {
            "detected_at": utc_now_iso(),
            "lineage_id": self.config.lineage_id,
            "iteration": int(iteration),
            "cp_leak": int(cp_leak),
            "source": str(source),
            "vm_name": eff_vm,
            "chunk_path": str(chunk_path or ""),
            "policy_iter": (
                int(chunk_meta["policy_iter"])
                if isinstance(chunk_meta, Mapping) and chunk_meta.get("policy_iter") is not None
                else None
            ),
            "chunk_meta": dict(chunk_meta) if isinstance(chunk_meta, Mapping) else {},
        }
        write_json_atomic(evidence_path, evidence)
        raise RuntimeError(
            f"FATAL_CP_LEAK_DETECTED: cp_leak={int(cp_leak)} source={source} "
            f"vm={eff_vm or 'local'} iter={int(iteration)} evidence={evidence_path}"
        )

    def _stream_run_namespace(self) -> str:
        """Derive a run-specific remote directory namespace isolating experiments, init checkpoints & engine binaries."""
        eng_sha = str(getattr(self, "engine_sha256", "") or "").strip()
        eng_sha8 = eng_sha[:8] if (eng_sha and not eng_sha.endswith("_unverified")) else ""
        for anc in (self.work_dir.parent, self.work_dir.parent.parent):
            anc_clean = re.sub(r"[^A-Za-z0-9._-]+", "_", str(anc.name or "").strip()).strip("_")
            if anc_clean.startswith("arch_factorial"):
                return (
                    f"{anc_clean}/{self.config.lineage_id}_{eng_sha8}"
                    if eng_sha8
                    else f"{anc_clean}/{self.config.lineage_id}"
                )
        init_sha8 = sha256_file_full(self.init_cvfc)[:8] if self.init_cvfc.is_file() else ""
        parts = [self.config.lineage_id]
        if init_sha8:
            parts.append(init_sha8)
        if eng_sha8:
            parts.append(eng_sha8)
        return "_".join(parts)

    def _stream_vm_paths(self, vm_name: str) -> Dict[str, str]:
        """Canonical remote paths for a persistent streaming actor on `vm_name`."""
        base = f"{self.config.remote_work_root}/{self._stream_run_namespace()}"
        hot_dir = f"{base}/hot_reload"
        stream_dir = f"{base}/stream/{vm_name}"
        return {
            "hot_reload_dir": hot_dir,
            "latest_cvfc": f"{hot_dir}/latest.cvfc",
            "latest_json": f"{hot_dir}/latest.json",
            "stream_dir": stream_dir,
            "chunks_dir": f"{stream_dir}/chunks",
            "stop_file": f"{stream_dir}/STOP",
            "pid_file": f"{stream_dir}/actor.pid",
            "lock_file": f"{stream_dir}/actor.lock",
            "cursor_file": f"{stream_dir}/cursor.json",
            "log_file": f"{stream_dir}/actor.log",
        }

    def _evict_dead_cpu_vm(self, vm_name: str, *, reason: str) -> None:
        """Stop & release a persistently failing/unreachable CPU VM and clear its cached staging state."""
        print(
            f"[fc_online_rl:{self.config.lineage_id}] WARN: evicting dead CPU VM {vm_name} ({reason}); "
            f"stopping VM and releasing Spot lease.",
            flush=True,
        )
        self.fleet.stop_and_release_vm(vm_name, reason=reason)
        with self._stage_lock:
            self._evicted_cpu_vms.add(vm_name)
            self._last_backfill_attempt_ts = None
            self._streaming_actors.pop(vm_name, None)
            self._vm_last_usable_chunk_ts.pop(vm_name, None)
            self._vm_stall_restarts.pop(vm_name, None)
            self._staged_cpu_vms.discard(vm_name)
            self._cpu_vm_cvfc_sha.pop(vm_name, None)
            self._vm_pushed_policy.pop(vm_name, None)
            self._vm_engine_sha256.pop(vm_name, None)
            h = self._vm_health.get(vm_name)
            if h is None:
                h = {
                    "stage_status": "evicted",
                    "last_error": str(reason),
                    "actor_pid": 0,
                    "chunks_pulled": 0,
                    "last_usable_chunk_ts": None,
                    "consecutive_failures": 0,
                    "consecutive_ssh_failures": 0,
                    "stocked_out": False,
                }
                self._vm_health[vm_name] = h
            else:
                h["stage_status"] = "evicted"
                h["actor_pid"] = 0
                h["last_error"] = str(reason)

    def _allocate_streaming_vm_index(self, vm_name: str) -> int:
        with self._stage_lock:
            if vm_name not in self._streaming_vm_index_map:
                self._streaming_vm_index_map[vm_name] = self._next_streaming_vm_index
                self._next_streaming_vm_index += 1
            return self._streaming_vm_index_map[vm_name]

    def _push_hot_reload_to_actors(
        self,
        cvfc_path: Path,
        policy_iter: int,
        mix: Optional[CurriculumMix] = None,
        *,
        vm_names: Optional[Sequence[str]] = None,
        errors_out: Optional[Dict[str, str]] = None,
    ) -> Dict[str, bool]:
        """Atomically publish immutable `ckpt_<sha12>.cvfc` + `latest.cvfc` symlink + `latest.json` across CPU VMs."""
        if self.config.dry_run or not self.fleet.active_cpu_vms:
            return {}
        src_cvfc = Path(cvfc_path)
        full_sha = sha256_file_full(src_cvfc) if src_cvfc.is_file() else ""
        if full_sha:
            self._register_known_policy_sha(full_sha)
        short_sha = full_sha[:16] if full_sha else str(src_cvfc)
        sha12 = full_sha[:12] if full_sha else f"iter{int(policy_iter):04d}"
        ckpt_name = f"ckpt_{sha12}.cvfc"
        eff_mix = mix or self.curriculum.current_mix()
        mix_spec_obj = json.loads(eff_mix.to_mix_spec_json())
        mix_dict_obj = eff_mix.to_dict()
        updated_iso = utc_now_iso()

        target_set = set(vm_names) if vm_names is not None else None
        targets = [
            (vn, info)
            for vn, info in self.fleet.active_cpu_vms.items()
            if (target_set is None or vn in target_set) and str(info.get("ip", "")).strip()
        ]
        results: Dict[str, bool] = {}
        tmp_meta_dir = self.work_dir / "hot_reload"
        tmp_meta_dir.mkdir(parents=True, exist_ok=True)

        def _push_one(vm_name: str, info: Mapping[str, Any]) -> Tuple[str, bool, str]:
            ip = str(info.get("ip", "")).strip()
            paths = self._stream_vm_paths(vm_name)
            hot_dir = paths["hot_reload_dir"]
            tmp_tag = f"{os.getpid()}.{threading.get_ident()}"
            rem_immutable = f"{hot_dir}/{ckpt_name}"
            rem_immutable_tmp = f"{rem_immutable}.tmp.{tmp_tag}"
            rem_cvfc = paths["latest_cvfc"]
            rem_cvfc_tmp = f"{rem_cvfc}.tmp.{tmp_tag}"
            rem_json = paths["latest_json"]
            rem_json_tmp = f"{rem_json}.tmp.{tmp_tag}"
            meta_payload = {
                "policy_iter": int(policy_iter),
                "version": int(policy_iter),
                "sha256": full_sha,
                "ckpt_path": rem_immutable,
                "cvfc_path": rem_immutable,
                "checkpoint": ckpt_name,
                "lineage_id": self.config.lineage_id,
                "curriculum_mix": mix_dict_obj,
                "mix_spec": mix_spec_obj,
                "updated_at": updated_iso,
            }
            local_meta = tmp_meta_dir / f".latest_{vm_name}_{int(policy_iter)}_{os.getpid()}_{threading.get_ident()}.json"
            try:
                write_json_atomic(local_meta, meta_payload)
                mk = self.transfer_cmd_fn(
                    [*_ssh_base(ip), f"mkdir -p {shlex.quote(hot_dir)}"],
                    capture_output=True,
                    text=True,
                    timeout=SSH_TIMEOUT_SEC,
                )
                if mk.returncode != 0:
                    err = (mk.stderr or mk.stdout or f"rc={mk.returncode}").strip()[:240]
                    return vm_name, False, f"mkdir_hot_reload_failed(rc={mk.returncode}):{err}"
                _scp_to_vm(src_cvfc, ip, rem_immutable_tmp, run_cmd_fn=self.transfer_cmd_fn, timeout=SCP_TIMEOUT_SEC)
                _scp_to_vm(local_meta, ip, rem_json_tmp, run_cmd_fn=self.transfer_cmd_fn, timeout=SCP_TIMEOUT_SEC)
                # Publish immutable ckpt_<sha12>.cvfc + legacy latest.cvfc symlink BEFORE atomically swapping latest.json
                mv = self.transfer_cmd_fn(
                    [
                        *_ssh_base(ip),
                        f"mv -f {shlex.quote(rem_immutable_tmp)} {shlex.quote(rem_immutable)} && "
                        f"ln -sfn {shlex.quote(ckpt_name)} {shlex.quote(rem_cvfc_tmp)} && "
                        f"mv -f {shlex.quote(rem_cvfc_tmp)} {shlex.quote(rem_cvfc)} && "
                        f"mv -f {shlex.quote(rem_json_tmp)} {shlex.quote(rem_json)}",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=SSH_TIMEOUT_SEC,
                )
                if mv.returncode != 0:
                    err = (mv.stderr or mv.stdout or f"rc={mv.returncode}").strip()[:240]
                    return vm_name, False, f"atomic_swap_failed(rc={mv.returncode}):{err}"
                with self._stage_lock:
                    self._cpu_vm_cvfc_sha[vm_name] = short_sha
                    self._vm_pushed_policy[vm_name] = (int(policy_iter), str(full_sha))
                    self._last_push_errors.pop(vm_name, None)
                return vm_name, True, ""
            except Exception as exc:
                return vm_name, False, f"{type(exc).__name__}:{exc}"
            finally:
                try:
                    if local_meta.exists():
                        local_meta.unlink()
                except OSError:
                    pass

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(targets))) as ex:
            for vn, ok, err_str in ex.map(lambda item: _push_one(item[0], item[1]), targets):
                results[vn] = ok
                if not ok:
                    eff_err = err_str or "hot_reload_push_failed"
                    with self._stage_lock:
                        self._last_push_errors[vn] = eff_err
                        h = self._ensure_vm_health(vn)
                        h["last_error"] = eff_err
                    if errors_out is not None:
                        errors_out[vn] = eff_err
                    print(
                        f"[fc_online_rl:{self.config.lineage_id}] WARN: hot-reload push failed on {vn}: {eff_err}",
                        flush=True,
                    )
        return results

    def _start_streaming_actors(
        self,
        *,
        current_cvfc: Optional[Path] = None,
        mix: Optional[CurriculumMix] = None,
        policy_iter: Optional[int] = None,
        check_liveness: bool = True,
    ) -> Dict[str, Dict[str, Any]]:
        """Launch persistent background `fc_online_actor_worker.py --mode stream` on every active CPU VM.

        Idempotent: only starts VMs that aren't already running (or auto-restarts dead/backfilled VMs).
        Retries transient SSH/SCP staging up to 2 times with short backoff, logs every failure loudly,
        records per-VM health in `manifest.json`, and evicts VMs failing across 2 consecutive checks.
        """
        if self.config.dry_run or not self.fleet.active_cpu_vms:
            return {}
        eff_cvfc = Path(current_cvfc or self.current_cvfc)
        self._register_known_policy_sha(eff_cvfc)
        eff_mix = mix or self.curriculum.current_mix()
        eff_iter = int(self.accepted_steps if policy_iter is None else policy_iter)
        mix_spec_json = eff_mix.to_mix_spec_json()
        want_vgs_sample = bool(self.config.vgs_every > 0)

        vm_items = list(self.fleet.active_cpu_vms.items())
        errors: List[str] = []
        failed_vms: List[Tuple[str, str]] = []

        def _ensure_one(vm_name: str, info: Mapping[str, Any]) -> Tuple[str, Optional[Dict[str, Any]], Optional[str]]:
            ip = str(info.get("ip", "")).strip()
            worker_cap = int(info.get("worker_cap", 48))
            if not ip:
                return vm_name, None, f"{vm_name}:missing_ip"

            existing = self._streaming_actors.get(vm_name)
            if existing is not None and existing.get("ip") == ip:
                if not check_liveness:
                    return vm_name, existing, None
                pid_val = int(existing.get("pid", 0) or 0)
                if pid_val > 0:
                    try:
                        chk = self.run_cmd_fn(
                            [*_ssh_base(ip), f"kill -0 {pid_val} 2>/dev/null && echo ALIVE || echo DEAD"],
                            capture_output=True,
                            text=True,
                            timeout=SSH_CLEANUP_TIMEOUT_SEC,
                        )
                        if chk.returncode == 0 and "ALIVE" in (chk.stdout or ""):
                            return vm_name, existing, None
                    except Exception:
                        pass

            vm_idx = self._allocate_streaming_vm_index(vm_name)
            paths = self._stream_vm_paths(vm_name)
            max_attempts = 3  # initial + up to 2 transient retries
            last_err = ""
            for attempt in range(max_attempts):
                if attempt > 0:
                    self.sleep_fn(min(3.0, 1.0 * attempt))
                try:
                    if self._enable_remote_staging:
                        worker_script, _ = self._ensure_cpu_vm_staged(
                            ip, vm_name, eff_cvfc, skip_checkpoint=True
                        )
                        push_errs: Dict[str, str] = {}
                        pushed = self._push_hot_reload_to_actors(
                            eff_cvfc,
                            eff_iter,
                            mix=eff_mix,
                            vm_names=[vm_name],
                            errors_out=push_errs,
                        )
                        if not pushed.get(vm_name, False):
                            detail = push_errs.get(vm_name) or self._last_push_errors.get(vm_name) or "unknown"
                            last_err = f"{vm_name}:hot_reload_push_failed:{detail}"
                            continue
                        remote_ckpt = paths["latest_cvfc"]
                    else:
                        worker_script = f"{self.config.remote_repo_dir}/scripts/fc_online_actor_worker.py"
                        remote_ckpt = str(eff_cvfc)
                except (FileNotFoundError, ValueError) as exc:
                    # Non-transient local misconfiguration (e.g. missing local binary or mismatched profile)
                    return vm_name, None, f"{vm_name}:stage_error:{type(exc).__name__}:{exc}"
                except Exception as exc:
                    last_err = f"{vm_name}:stage_error:{type(exc).__name__}:{exc}"
                    continue

                rem_scen_dir = (
                    (f"{self.config.remote_work_root}/{self._stream_run_namespace()}/scenario_bank"
                     if self._enable_remote_staging
                     else str(self.config.scenario_bank_dir or "").strip())
                    if (str(self.config.scenario_bank_dir or "").strip() and float(self.config.scenario_share or 0.0) > 0.0)
                    else ""
                )
                remote_cmd = build_remote_stream_actor_command(
                    worker_script=worker_script,
                    binary=self.config.binary,
                    checkpoint=remote_ckpt,
                    hot_reload_dir=paths["hot_reload_dir"],
                    out_dir=paths["stream_dir"],
                    stop_file=paths["stop_file"],
                    scenario_bank_dir=rem_scen_dir,
                    scenario_share=float(self.config.scenario_share or 0.0),
                    macro_eps=float(self.config.macro_eps or 0.0),
                    worker_cap=worker_cap,
                    mix_spec_json=mix_spec_json,
                    lineage_id=self.config.lineage_id,
                    iteration=max(1, self.iteration + 1),
                    vm_index=vm_idx,
                    group_k=self.config.group_k,
                    seed_base=self.config.seed_base,
                    gamma_turn=self.config.gamma,
                    unit_keep_prob=self.config.unit_keep_prob,
                    micro_keep_prob=self.config.micro_keep_prob,
                    engine_profile=self.config.engine_profile,
                    flush_games=self.config.stream_flush_games,
                    flush_decisions=self.config.stream_flush_decisions,
                    flush_sec=self.config.stream_flush_sec,
                    max_policy_lag=self.config.max_policy_lag,
                    hold_complete_crn_groups=bool(self.config.hold_complete_crn_groups),
                    save_sample_fct1=bool(want_vgs_sample and vm_idx == 0),
                )
                try:
                    proc = self.run_cmd_fn(
                        [*_ssh_base(ip), remote_cmd],
                        capture_output=True,
                        text=True,
                        timeout=SSH_TIMEOUT_SEC,
                    )
                except Exception as exc:
                    last_err = f"{vm_name}:start_stream_error:{type(exc).__name__}:{exc}"
                    continue
                if proc.returncode != 0:
                    tail = (proc.stderr or proc.stdout or "").strip()[:200]
                    last_err = f"{vm_name}:start_stream_rc={proc.returncode}:{tail}"
                    continue

                pid_val = 0
                for line in reversed((proc.stdout or "").strip().splitlines()):
                    tok = line.strip()
                    if tok.isdigit():
                        pid_val = int(tok)
                        break
                if pid_val <= 0:
                    tail = (proc.stderr or proc.stdout or "").strip()[:200]
                    last_err = f"{vm_name}:start_stream_missing_pid:{tail}"
                    continue
                rec = {
                    "vm_name": vm_name,
                    "ip": ip,
                    "vm_index": vm_idx,
                    "worker_cap": worker_cap,
                    "pid": pid_val,
                    **paths,
                }
                return vm_name, rec, None

            return vm_name, None, (last_err or f"{vm_name}:start_stream_failed")

        started: Dict[str, Dict[str, Any]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(vm_items))) as ex:
            futs = [ex.submit(_ensure_one, vn, info) for vn, info in vm_items]
            for fut in concurrent.futures.as_completed(futs):
                vn, rec, err = fut.result()
                if err:
                    errors.append(err)
                    failed_vms.append((vn, err))
                    with self._stage_lock:
                        h = self._ensure_vm_health(vn)
                        h["stage_status"] = "failed"
                        h["last_error"] = str(err)
                        h["actor_pid"] = 0
                        h["consecutive_failures"] = int(h.get("consecutive_failures", 0) or 0) + 1
                        cf = h["consecutive_failures"]
                    print(
                        f"[fc_online_rl:{self.config.lineage_id}] WARN: actor stage/start failed on {vn} "
                        f"(consecutive_failures={cf}): {err}",
                        flush=True,
                    )
                if rec is not None:
                    was_existing = self._streaming_actors.get(vn) is rec
                    self._streaming_actors[vn] = rec
                    started[vn] = rec
                    now_ts = float(self.clock_fn())
                    with self._stage_lock:
                        h = self._ensure_vm_health(vn)
                        h["stage_status"] = "ready"
                        h["last_error"] = ""
                        h["actor_pid"] = int(rec.get("pid", 0) or 0)
                        h["consecutive_failures"] = 0
                        h["consecutive_ssh_failures"] = 0
                        if not was_existing or vn not in self._vm_last_usable_chunk_ts:
                            self._vm_last_usable_chunk_ts[vn] = now_ts
                            h["last_usable_chunk_ts"] = now_ts

        evicted_any = False
        for vn, err in failed_vms:
            with self._stage_lock:
                cf = int(self._ensure_vm_health(vn).get("consecutive_failures", 0) or 0)
            if cf >= 2:
                self._evict_dead_cpu_vm(vn, reason=f"consecutive_stage_failures={cf}:{err}")
                evicted_any = True

        if evicted_any:
            self._maybe_backfill_cpu_fleet(
                reason="stage_eviction",
                current_cvfc=eff_cvfc,
                mix=eff_mix,
                policy_iter=eff_iter,
            )

        if failed_vms or started:
            try:
                self.save_manifest_atomic()
            except Exception:
                pass

        if not started and errors:
            raise RuntimeError(
                f"Failed to start streaming actors across all CPU VMs ({len(errors)} errors): {'; '.join(errors[:4])}"
            )
        return started

    def _stop_single_streaming_actor(self, vm_name: str) -> bool:
        """Stop a single VM's persistent streaming actor process cleanly (used before stalled-worker restart)."""
        if self.config.dry_run:
            self._streaming_actors.pop(vm_name, None)
            return True
        rec = self._streaming_actors.get(vm_name)
        info = self.fleet.active_cpu_vms.get(vm_name) or {}
        ip = str((rec or {}).get("ip") or info.get("ip") or "").strip()
        self._streaming_actors.pop(vm_name, None)
        if not ip:
            return False
        paths = self._stream_vm_paths(vm_name)
        stop_file = str((rec or {}).get("stop_file") or paths["stop_file"])
        pid_file = str((rec or {}).get("pid_file") or paths["pid_file"])
        stream_dir = str((rec or {}).get("stream_dir") or paths["stream_dir"])
        cmd = (
            f"mkdir -p {shlex.quote(stream_dir)} && "
            f"touch {shlex.quote(stop_file)} && "
            f"pid=''; if [ -f {shlex.quote(pid_file)} ]; then pid=$(cat {shlex.quote(pid_file)} 2>/dev/null || true); fi; "
            f"if [ -n \"$pid\" ]; then kill -TERM \"$pid\" 2>/dev/null || true; fi; "
            f"pkill -TERM -f {shlex.quote(stream_dir)} 2>/dev/null || true; "
            f"for _i in 1 2 3 4 5 6 7 8 9 10; do "
            f"  if ([ -z \"$pid\" ] || ! kill -0 \"$pid\" 2>/dev/null) && ! pgrep -f {shlex.quote(stream_dir)} >/dev/null 2>&1; then break; fi; "
            f"  sleep 0.5; "
            f"done; "
            f"if [ -n \"$pid\" ] && kill -0 \"$pid\" 2>/dev/null; then kill -KILL \"$pid\" 2>/dev/null || true; fi; "
            f"pkill -KILL -f {shlex.quote(stream_dir)} 2>/dev/null || true; "
            f"for _i in 1 2 3 4; do "
            f"  if ([ -z \"$pid\" ] || ! kill -0 \"$pid\" 2>/dev/null) && ! pgrep -f {shlex.quote(stream_dir)} >/dev/null 2>&1; then break; fi; "
            f"  sleep 0.5; "
            f"done; "
            f"rm -f {shlex.quote(stop_file)}"
        )
        try:
            proc = self.run_cmd_fn(
                [*_ssh_base(ip), cmd],
                capture_output=True,
                text=True,
                timeout=SSH_CLEANUP_TIMEOUT_SEC,
            )
            return int(getattr(proc, "returncode", 1)) == 0
        except Exception:
            return False

    def _maybe_backfill_cpu_fleet(
        self,
        *,
        reason: str = "eviction",
        current_cvfc: Optional[Path] = None,
        mix: Optional[CurriculumMix] = None,
        policy_iter: Optional[int] = None,
    ) -> List[str]:
        """Idempotently backfill CPU VMs if active count drops below `max(4, target_vms // 2)` after evictions."""
        target_vms = int(self._target_cpu_vm_count or 0)
        if target_vms <= 0 or not self._cpu_vm_pool or self._in_backfill:
            return []
        backfill_floor = max(4, target_vms // 2)
        active_now = len(self.fleet.active_cpu_vms)
        if active_now >= backfill_floor or active_now >= target_vms:
            return []
        now_ts = float(self.clock_fn())
        if self._last_backfill_attempt_ts is not None and (now_ts - self._last_backfill_attempt_ts) < 60.0:
            return []
        candidate_pool = [
            vm
            for vm in self._cpu_vm_pool
            if vm.name not in self.fleet.active_cpu_vms and vm.name not in self._evicted_cpu_vms
        ]
        if not candidate_pool:
            return []
        before = set(self.fleet.active_cpu_vms.keys())
        self._in_backfill = True
        self._last_backfill_attempt_ts = now_ts
        try:
            print(
                f"[fc_online_rl:{self.config.lineage_id}] Backfilling CPU fleet ({reason}): "
                f"active={active_now} < floor={backfill_floor} (target={target_vms}); "
                f"trying {len(candidate_pool)} candidate(s).",
                flush=True,
            )
            self.fleet.acquire_and_start_cpu_fleet(
                target_vms,
                candidate_pool,
                note=f"{self.config.lineage_id}:{self.config.mode}:backfill",
            )
            added = sorted(set(self.fleet.active_cpu_vms.keys()) - before)
            if added:
                self._last_backfill_attempt_ts = None
                if self.config.actor_mode == "stream" and not self.config.dry_run:
                    try:
                        self._start_streaming_actors(
                            current_cvfc=current_cvfc or self.current_cvfc,
                            mix=mix or self.curriculum.current_mix(),
                            policy_iter=self.accepted_steps if policy_iter is None else policy_iter,
                            check_liveness=False,
                        )
                    except Exception as exc:
                        print(
                            f"[fc_online_rl:{self.config.lineage_id}] WARN: backfill streaming actor start error: {exc}",
                            flush=True,
                        )
            return added
        finally:
            self._in_backfill = False

    def _stop_streaming_actors(self) -> Dict[str, bool]:
        """Touch remote `<stop_file>` and cleanly terminate persistent streaming actors on all VMs."""
        if self.config.dry_run:
            self._streaming_actors.clear()
            return {}
        targets: Dict[str, Dict[str, Any]] = dict(self._streaming_actors)
        for vn, info in self.fleet.active_cpu_vms.items():
            if vn not in targets and str(info.get("ip", "")).strip():
                targets[vn] = {"vm_name": vn, "ip": str(info["ip"]).strip(), "pid": 0, **self._stream_vm_paths(vn)}
        if not targets:
            return {}

        def _stop_one(vn: str, rec: Mapping[str, Any]) -> Tuple[str, bool]:
            ip = str(rec.get("ip", "")).strip()
            if not ip:
                return vn, False
            stop_file = str(rec.get("stop_file") or self._stream_vm_paths(vn)["stop_file"])
            pid_file = str(rec.get("pid_file") or self._stream_vm_paths(vn)["pid_file"])
            stream_dir = str(rec.get("stream_dir") or self._stream_vm_paths(vn)["stream_dir"])
            cmd = (
                f"mkdir -p {shlex.quote(stream_dir)} && "
                f"touch {shlex.quote(stop_file)} && "
                f"(if [ -f {shlex.quote(pid_file)} ]; then kill -TERM $(cat {shlex.quote(pid_file)}) 2>/dev/null || true; fi; "
                f"pkill -TERM -f {shlex.quote(stream_dir)} 2>/dev/null || true)"
            )
            try:
                proc = self.run_cmd_fn(
                    [*_ssh_base(ip), cmd],
                    capture_output=True,
                    text=True,
                    timeout=SSH_CLEANUP_TIMEOUT_SEC,
                )
                return vn, int(getattr(proc, "returncode", 1)) == 0
            except Exception:
                return vn, False

        stopped: Dict[str, bool] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(targets))) as ex:
            for vn, ok in ex.map(lambda kv: _stop_one(kv[0], kv[1]), targets.items()):
                stopped[vn] = ok
        self._streaming_actors.clear()
        return stopped

    def _collect_streaming_iteration_batch(
        self,
        iteration: int,
        mix: CurriculumMix,
        current_cvfc: Path,
        *,
        current_policy_iter: Optional[int] = None,
    ) -> OnlineTelemetry:
        """Harvest ready `.npz`+`.json` chunks across active streaming CPU VMs with ZERO straggler barrier.

        Accumulates chunks persistently across polls until `accumulated_decisions >= min_decisions_per_update`,
        filters `policy_iter < current_policy_iter - max_policy_lag`, merges variable-L chunks (`v26_varlen`)
        with deterministic `--max-decisions-per-update` slicing, and leaves CPU VMs running undisturbed!
        """
        if self.config.dry_run:
            return OnlineTelemetry(
                decisions=self.config.min_decisions_per_update,
                games_completed=64,
                cp_leak=0,
                dow_rate=0.02,
                bankrupt_turns_delta=None,
                t100_cities=4.2,
                val_max_sub_kl=0.03,
                cum_kl_from_pi0=min(0.15, 0.005 * iteration),
                policy_entropy=0.85,
                prince_wr_drop_pp=0.0,
                archipelago_wr_ratio=1.0,
                rolling_t200_sci=85.0 + iteration * 2.0,
                rolling_wr=min(0.95, 0.50 + iteration * 0.01),
                prince_wr=min(0.95, 0.55 + iteration * 0.03),
                king_wr=min(0.90, 0.10 + iteration * 0.02),
                emperor_wr=min(0.80, 0.05 + iteration * 0.01),
                extra={"actor_mode": "stream", "stale_chunks_dropped": 0},
            )

        if not self.fleet.active_cpu_vms:
            raise RuntimeError("No active CPU actor VMs available for live streaming collection.")

        ref_policy_iter = int(self.accepted_steps if current_policy_iter is None else current_policy_iter)
        min_allowed_policy_iter = max(0, ref_policy_iter - int(self.config.max_policy_lag))
        poll_target_decisions = max(1, int(self.config.min_decisions_per_update))
        max_decisions_cap = max(0, int(self.config.max_decisions_per_update or 0))
        select_target_decisions = max_decisions_cap if max_decisions_cap > 0 else poll_target_decisions
        expected_cvfc_sha = sha256_file_full(Path(current_cvfc)) if Path(current_cvfc).is_file() else ""
        if expected_cvfc_sha:
            self._register_known_policy_sha(expected_cvfc_sha)

        # Ensure persistent streaming actors are running on every active VM (idempotent)
        self._start_streaming_actors(
            current_cvfc=current_cvfc,
            mix=mix,
            policy_iter=ref_policy_iter,
            check_liveness=True,
        )

        local_iter_dir = self.work_dir / f"iter_{iteration:04d}"
        local_iter_dir.mkdir(parents=True, exist_ok=True)
        legacy_iter_chunks_dir = local_iter_dir / "chunks"
        staging_chunks_dir = self.work_dir / "stream_staging" / "chunks"
        staging_chunks_dir.mkdir(parents=True, exist_ok=True)
        local_vgs_traj = self.work_dir / "vgs" / f"frontier_iter_{iteration:04d}.fct1.gz"
        want_vgs_sample = should_trigger_frontier_vgs(
            iteration,
            vgs_every=self.config.vgs_every,
            last_vgs_iteration=self.last_vgs_iteration,
            rolled_back=False,
        )

        staged_entries: List[Dict[str, Any]] = []
        seen_local_json: set[str] = set()
        accumulated_decisions = 0
        stale_chunks_dropped = 0
        stale_dropped_by_turn: Dict[str, int] = {"t_lt_150": 0, "t_150_249": 0, "t_ge_250": 0}
        full_stale_dropped_by_turn: Dict[str, int] = {"t_lt_150": 0, "t_150_249": 0, "t_ge_250": 0}
        foreign_chunks_dropped = 0
        duplicate_chunks_skipped = 0
        policy_push_retries = 0
        errors: List[str] = []
        vgs_pull_lock = threading.Lock()
        vgs_pulled = {"path": str(local_vgs_traj) if local_vgs_traj.is_file() else ""}

        def _remote_rm_files(ip: str, rem_paths: Sequence[str]) -> Tuple[bool, str]:
            quoted = [shlex.quote(str(p)) for p in rem_paths if str(p or "").strip()]
            if not quoted:
                return True, ""
            try:
                proc = self.transfer_cmd_fn(
                    [*_ssh_base(ip), f"rm -f -- {' '.join(quoted)}"],
                    capture_output=True,
                    text=True,
                    timeout=SSH_CLEANUP_TIMEOUT_SEC,
                )
                rc = int(getattr(proc, "returncode", 1))
                if rc == 0:
                    return True, ""
                tail = (getattr(proc, "stderr", "") or getattr(proc, "stdout", "") or "").strip()[:160]
                return False, f"rm_rc={rc}:{tail}"
            except Exception as exc:
                return False, f"rm_exc:{type(exc).__name__}:{exc}"

        def _retry_stale_vm_policy_pushes() -> int:
            behind_vms: List[str] = []
            with self._stage_lock:
                for vn in self.fleet.active_cpu_vms:
                    acked = self._vm_pushed_policy.get(vn)
                    if acked is None:
                        behind_vms.append(vn)
                    else:
                        acked_iter, acked_sha = acked
                        if acked_iter != ref_policy_iter or (expected_cvfc_sha and acked_sha != expected_cvfc_sha):
                            behind_vms.append(vn)
            if not behind_vms:
                return 0
            push_res = self._push_hot_reload_to_actors(
                current_cvfc,
                ref_policy_iter,
                mix=mix,
                vm_names=behind_vms,
            )
            return sum(1 for ok in push_res.values() if ok)

        # 1. Load any queued/carried-over local chunks from staging buffer (and legacy per-iter dir)
        scan_dirs: List[Path] = [staging_chunks_dir]
        if legacy_iter_chunks_dir.is_dir():
            scan_dirs.append(legacy_iter_chunks_dir)
        dropped_stale_ids: List[str] = []
        dropped_foreign_ids: List[str] = []
        for sdir in scan_dirs:
            for lp_json in sorted(sdir.glob("*.json")):
                if lp_json.name in seen_local_json:
                    continue
                try:
                    cmeta = json.loads(lp_json.read_text(encoding="utf-8"))
                    if not isinstance(cmeta, dict):
                        continue
                except Exception:
                    continue
                # P0 #4: Fatal cp_leak invariant checked IMMEDIATELY BEFORE lag filter, policy_sha, dedup, or deletion
                c_leak = int(cmeta.get("cp_leak", 0) or 0)
                if c_leak > 0:
                    self._raise_fatal_cp_leak(
                        cp_leak=c_leak,
                        source="local_chunk_marker",
                        iteration=iteration,
                        chunk_meta=cmeta,
                        chunk_path=lp_json,
                        vm_name=str(cmeta.get("vm_name", "")),
                    )
                lp_npz = lp_json.with_suffix(".npz")
                if lp_json.name in self._consumed_chunks:
                    duplicate_chunks_skipped += 1
                    for dead_p in (lp_json, lp_npz):
                        try:
                            if dead_p.exists():
                                dead_p.unlink()
                        except OSError:
                            pass
                    continue
                c_sha = str(cmeta.get("ckpt_sha256") or "").strip().lower()
                with self._stage_lock:
                    known_shas_snapshot = set(self._known_policy_shas)
                if c_sha and known_shas_snapshot and c_sha not in known_shas_snapshot:
                    foreign_chunks_dropped += 1
                    self._foreign_chunks_dropped_total += 1
                    dropped_foreign_ids.append(lp_json.name)
                    print(
                        f"[fc_online_rl:{self.config.lineage_id}] WARN: dropping foreign local chunk {lp_json.name} "
                        f"(ckpt_sha256={c_sha[:12]} not in known lineage policy SHAs)",
                        flush=True,
                    )
                    for dead_p in (lp_json, lp_npz):
                        try:
                            if dead_p.exists():
                                dead_p.unlink()
                        except OSError:
                            pass
                    continue
                p_iter = int(cmeta.get("policy_iter", ref_policy_iter) or 0)
                if p_iter < min_allowed_policy_iter or p_iter > ref_policy_iter:
                    stale_chunks_dropped += 1
                    self._stale_chunks_dropped_total += 1
                    _accumulate_stale_by_turn(stale_dropped_by_turn, cmeta)
                    _accumulate_stale_by_turn(full_stale_dropped_by_turn, cmeta, full_only=True)
                    dropped_stale_ids.append(lp_json.name)
                    for dead_p in (lp_json, lp_npz):
                        try:
                            if dead_p.exists():
                                dead_p.unlink()
                        except OSError:
                            pass
                    continue
                c_dec = int(cmeta.get("decisions", 0) or 0)
                if c_dec <= 0 or not is_valid_npz_file(lp_npz):
                    continue
                seen_local_json.add(lp_json.name)
                staged_entries.append(
                    {
                        "chunk_id": lp_json.name,
                        "meta": cmeta,
                        "json_path": lp_json,
                        "npz_path": lp_npz,
                        "decisions": c_dec,
                    }
                )
                accumulated_decisions += c_dec

        if dropped_stale_ids:
            self._mark_chunks_consumed(dropped_stale_ids, iteration=iteration, reason="stale_local")
        if dropped_foreign_ids:
            self._mark_chunks_consumed(dropped_foreign_ids, iteration=iteration, reason="foreign_policy_sha_local")

        def _estimate_chunk_bytes(cmeta: Mapping[str, Any], decisions: int, npz_path: Optional[Path] = None) -> int:
            actual_sz = 0
            if npz_path is not None:
                try:
                    if npz_path.is_file():
                        actual_sz = int(npz_path.stat().st_size)
                except OSError:
                    actual_sz = 0
            meta_sz = 0
            for k_b in ("npz_bytes", "batch_size_bytes"):
                if cmeta.get(k_b) is not None:
                    try:
                        v = int(float(cmeta[k_b]))
                        if v > 0:
                            meta_sz = v
                            break
                    except (TypeError, ValueError):
                        pass
            if meta_sz <= 0 and cmeta.get("batch_size_mb") is not None:
                try:
                    v_mb = float(cmeta["batch_size_mb"])
                    if math.isfinite(v_mb) and v_mb > 0.0:
                        meta_sz = int(round(v_mb * (1024**2)))
                except (TypeError, ValueError):
                    pass
            if actual_sz > 0 or meta_sz > 0:
                return max(actual_sz, meta_sz)
            return max(1, int(decisions)) * 4096

        initial_staged_bytes = sum(
            _estimate_chunk_bytes(e["meta"], int(e["decisions"]), Path(e["npz_path"]))
            for e in staged_entries
        )

        # Bug #18: Difficulty-balanced streaming quota — under King/Emperor/Deity mixes (`target_prince < 0.50`),
        # Prince Archipelago games finish ~2x faster and have ~2.3x more decisions/ep than King/Emperor games,
        # flooding batches with 66-83% Prince PPO rows unless we cap Prince row share causally by Turn-0 diff_id.
        target_prince_share = float((mix.difficulty_weights or {}).get("prince", 0.25) or 0.0)
        max_prince_row_share: Optional[float] = (
            min(0.45, max(0.05, target_prince_share + 0.08))
            if 0.0 < target_prince_share < 0.50
            else None
        )
        eff_scenario_share = (
            max(0.0, min(0.95, float(self.config.scenario_share or 0.0)))
            if str(self.config.scenario_bank_dir or "").strip()
            else 0.0
        )
        max_scenario_row_share: Optional[float] = (
            min(0.55, max(0.15, eff_scenario_share + 0.10))
            if eff_scenario_share > 0.0
            else None
        )

        def _entry_scenario_decisions(entry: Mapping[str, Any]) -> Tuple[int, int]:
            """Return `(scenario_dec, full_dec)` for a staged chunk (exact if reported, else full)."""
            dec = max(0, int(entry.get("decisions", 0) or 0))
            cm = entry.get("meta") or {}
            if cm.get("scenario_decisions") is not None and cm.get("full_decisions") is not None:
                return max(0, int(cm["scenario_decisions"] or 0)), max(0, int(cm["full_decisions"] or 0))
            return 0, dec

        def _entry_diff_decisions(entry: Mapping[str, Any]) -> Tuple[int, int]:
            """Return `(prince_dec, non_prince_dec)` for a staged chunk (exact if reported, else conservative est)."""
            dec = max(0, int(entry.get("decisions", 0) or 0))
            cm = entry.get("meta") or {}
            if cm.get("prince_decisions") is not None and cm.get("non_prince_decisions") is not None:
                p_d = max(0, int(cm["prince_decisions"] or 0))
                np_d = max(0, int(cm["non_prince_decisions"] or 0))
                return p_d, np_d
            p_n = cm.get("prince_n")
            g_n = cm.get("games_completed", cm.get("games"))
            if p_n is None or g_n is None or int(g_n or 0) <= 0:
                return 0, dec  # unknown legacy chunk metadata -> do not block
            p_games = max(0, int(p_n or 0))
            np_games = max(0, int(g_n or 0) - p_games)
            # Prince episodes average ~2.2x more decisions than King/Emperor episodes
            w_p = 2.2 * float(p_games)
            w_np = float(np_games)
            if (w_p + w_np) <= 0.0:
                return 0, dec
            p_est = int(round(dec * (w_p / (w_p + w_np))))
            return p_est, max(0, dec - p_est)

        # Disk backpressure caps: never let 24-44 Spot CPU VMs dump 100+ GB of excess chunks onto
        # civ5-controller in a single poll pass. Enforce separate full/scenario decision budgets
        # (Bug #37: fast 40T scenarios must never starve Turn-0 full-game pulls!), hard staging byte cap
        # (`max_staging_bytes`), and free-disk reservation floor (`min_controller_free_bytes`).
        poll_dec_budget_cap, poll_full_dec_budget_cap, poll_scen_dec_budget_cap = compute_stream_pull_budget_caps(
            poll_target_decisions,
            max_prince_row_share=max_prince_row_share,
            max_scenario_row_share=max_scenario_row_share,
        )
        poll_prince_dec_budget_cap, poll_non_prince_dec_budget_cap = compute_stream_prince_pull_budget_caps(
            poll_target_decisions,
            max_prince_row_share=max_prince_row_share,
        )
        init_scen_claimed = 0
        init_scen_claimed_fresh = 0
        init_full_claimed = 0
        init_prince_claimed = 0
        init_prince_claimed_fresh = 0
        init_non_prince_claimed = 0
        for _se in staged_entries:
            _sd, _fd = _entry_scenario_decisions(_se)
            _pd, _npd = _entry_diff_decisions(_se)
            init_scen_claimed += int(_sd)
            init_full_claimed += int(_fd)
            init_prince_claimed += int(_pd)
            init_non_prince_claimed += int(_npd)
            _se_pit = int((_se.get("meta") or {}).get("policy_iter", 0) or 0)
            if _se_pit >= ref_policy_iter:
                init_scen_claimed_fresh += int(_sd)
                init_prince_claimed_fresh += int(_pd)
        poll_dec_claimed = [int(accumulated_decisions)]
        poll_full_dec_claimed = [int(init_full_claimed)]
        poll_scen_dec_claimed = [int(init_scen_claimed)]
        poll_scen_dec_claimed_fresh = [int(init_scen_claimed_fresh)]
        poll_prince_dec_claimed = [int(init_prince_claimed)]
        poll_prince_dec_claimed_fresh = [int(init_prince_claimed_fresh)]
        poll_non_prince_dec_claimed = [int(init_non_prince_claimed)]
        max_staging_bytes = max(0, int(self.config.max_staging_bytes))
        min_controller_free_bytes = max(0, int(self.config.min_controller_free_bytes))
        staged_bytes = [int(initial_staged_bytes)]
        inflight_bytes = [0]
        backpressure_state: Dict[str, Any] = {
            "staging_byte_cap_hits": 0,
            "free_disk_floor_hits": 0,
            "free_disk_warned": False,
            "peak_staged_plus_inflight_bytes": int(initial_staged_bytes),
            "min_observed_free_bytes": None,
            "excess_scenario_purged": 0,
            "excess_prince_purged": 0,
        }

        def _poll_one_vm(vm_name: str, info: Mapping[str, Any]) -> Dict[str, Any]:
            ip = str(info.get("ip", "")).strip()
            out: Dict[str, Any] = {
                "vm_name": vm_name,
                "entries": [],
                "decisions": 0,
                "stale_dropped": 0,
                "stale_dropped_by_turn": {"t_lt_150": 0, "t_150_249": 0, "t_ge_250": 0},
                "full_stale_dropped_by_turn": {"t_lt_150": 0, "t_150_249": 0, "t_ge_250": 0},
                "stale_chunk_ids": [],
                "foreign_dropped": 0,
                "foreign_chunk_ids": [],
                "excess_scenario_dropped": 0,
                "excess_scenario_chunk_ids": [],
                "excess_prince_dropped": 0,
                "excess_prince_chunk_ids": [],
                "duplicate_skipped": 0,
                "backpressured": False,
                "ssh_unreachable": False,
                "error": "",
            }
            if not ip:
                out["ssh_unreachable"] = True
                out["error"] = f"{vm_name}:missing_ip"
                return out
            paths = self._stream_vm_paths(vm_name)
            rem_chunks_dir = paths["chunks_dir"]
            # Bug #28: list newest chunk sequences first (`sort -r`) so fresh `cur_policy_iter`
            # chunks are pulled BEFORE older lag-1 chunks under `poll_dec_budget_cap`.
            try:
                ls_proc = self.run_cmd_fn(
                    [*_ssh_base(ip), f"ls -1 {shlex.quote(rem_chunks_dir)}/chunk_*.json 2>/dev/null | sort -r || true"],
                    capture_output=True,
                    text=True,
                    timeout=SSH_TIMEOUT_SEC,
                )
            except subprocess.TimeoutExpired as exc:
                out["ssh_unreachable"] = True
                out["error"] = f"{vm_name}:list_chunks_timeout:{exc}"
                return out
            except Exception as exc:
                out["ssh_unreachable"] = True
                out["error"] = f"{vm_name}:list_chunks_error:{type(exc).__name__}:{exc}"
                return out
            if ls_proc.returncode != 0:
                if int(ls_proc.returncode) == 255:
                    tail = (ls_proc.stderr or ls_proc.stdout or "").strip()[:160]
                    out["ssh_unreachable"] = True
                    out["error"] = f"{vm_name}:ssh_unreachable_rc255:{tail}"
                return out

            rem_jsons = [ln.strip() for ln in (ls_proc.stdout or "").splitlines() if ln.strip().endswith(".json")]
            skip_pull_fresh = False
            for rem_json in rem_jsons:
                j_base = Path(rem_json).name
                local_j_name = f"{vm_name}__{j_base}"
                default_rem_npz = f"{rem_json[:-5]}.npz" if rem_json.endswith(".json") else ""

                # Rediscovery of an already-consumed or already-staged chunk (e.g. prior remote `rm` failed):
                # retry remote `rm` and NEVER re-ingest duplicate training data!
                with self._stage_lock:
                    already_consumed = local_j_name in self._consumed_chunks
                if already_consumed or local_j_name in seen_local_json:
                    out["duplicate_skipped"] += 1
                    rm_ok, rm_err = _remote_rm_files(ip, [rem_json, default_rem_npz])
                    if not rm_ok and rm_err:
                        out["error"] = f"{vm_name}:retry_rm_consumed:{j_base}:{rm_err}"
                    continue

                local_j_path = staging_chunks_dir / local_j_name
                try:
                    _scp_from_vm(
                        ip,
                        rem_json,
                        local_j_path,
                        run_cmd_fn=self.transfer_cmd_fn,
                        timeout=SCP_TIMEOUT_SEC,
                    )
                    cmeta = json.loads(local_j_path.read_text(encoding="utf-8"))
                    if not isinstance(cmeta, dict):
                        continue
                except Exception as exc:
                    out["error"] = f"{vm_name}:pull_chunk_json_error:{type(exc).__name__}:{exc}"
                    continue

                cmeta.setdefault("vm_name", vm_name)

                # P0 #4: Fatal cp_leak invariant checked IMMEDIATELY BEFORE policy_sha, lag filter, deletion, or decision count!
                c_leak = int(cmeta.get("cp_leak", 0) or 0)
                if c_leak > 0:
                    self._raise_fatal_cp_leak(
                        cp_leak=c_leak,
                        source="remote_chunk_marker",
                        iteration=iteration,
                        chunk_meta=cmeta,
                        chunk_path=rem_json,
                        vm_name=vm_name,
                    )

                p_iter = int(cmeta.get("policy_iter", ref_policy_iter) or 0)
                rem_npz = str(cmeta.get("npz_path") or cmeta.get("rl_batch") or "").strip()
                if not rem_npz and default_rem_npz:
                    rem_npz = default_rem_npz

                # P0 #5: Cross-run foreign policy SHA guard — reject & purge any chunk not from this lineage's known policies
                c_sha = str(cmeta.get("ckpt_sha256") or "").strip().lower()
                with self._stage_lock:
                    known_shas_snapshot = set(self._known_policy_shas)
                if c_sha and known_shas_snapshot and c_sha not in known_shas_snapshot:
                    out["foreign_dropped"] += 1
                    out["foreign_chunk_ids"].append(local_j_name)
                    print(
                        f"[fc_online_rl:{self.config.lineage_id}] WARN: purging foreign-policy remote chunk "
                        f"{vm_name}:{j_base} (ckpt_sha256={c_sha[:12]} not in known lineage policy SHAs)",
                        flush=True,
                    )
                    try:
                        if local_j_path.exists():
                            local_j_path.unlink()
                    except OSError:
                        pass
                    rm_ok, rm_err = _remote_rm_files(ip, [rem_json, rem_npz])
                    if not rm_ok and rm_err:
                        out["error"] = f"{vm_name}:rm_foreign_failed:{j_base}:{rm_err}"
                    continue

                # IMPALA/PPO policy-lag staleness filter: drop & purge remote stale or rolled-back future chunks cleanly
                if p_iter < min_allowed_policy_iter or p_iter > ref_policy_iter:
                    out["stale_dropped"] += 1
                    _accumulate_stale_by_turn(out["stale_dropped_by_turn"], cmeta)
                    _accumulate_stale_by_turn(out["full_stale_dropped_by_turn"], cmeta, full_only=True)
                    out["stale_chunk_ids"].append(local_j_name)
                    try:
                        if local_j_path.exists():
                            local_j_path.unlink()
                    except OSError:
                        pass
                    rm_ok, rm_err = _remote_rm_files(ip, [rem_json, rem_npz])
                    if not rm_ok and rm_err:
                        out["error"] = f"{vm_name}:rm_stale_failed:{j_base}:{rm_err}"
                    continue

                c_dec = int(cmeta.get("decisions", 0) or 0)
                c_scen_dec, c_full_dec = _entry_scenario_decisions({"decisions": c_dec, "meta": cmeta})
                c_prince_dec, c_non_prince_dec = _entry_diff_decisions({"decisions": c_dec, "meta": cmeta})
                c_is_fresh_scen = int(p_iter) >= int(ref_policy_iter)
                est_chunk_bytes = _estimate_chunk_bytes(cmeta, c_dec)
                local_npz_path = local_j_path.with_suffix(".npz")
                pulled_ok = False
                if c_dec > 0 and rem_npz:
                    if skip_pull_fresh:
                        try:
                            if local_j_path.exists():
                                local_j_path.unlink()
                        except OSError:
                            pass
                        continue
                    stop_reason = ""
                    pull_action = "pull"
                    with self._stage_lock:
                        pull_action, budget_reason = decide_stream_chunk_pull_action(
                            c_scen_dec=c_scen_dec,
                            c_full_dec=c_full_dec,
                            c_policy_iter=p_iter,
                            ref_policy_iter=ref_policy_iter,
                            max_scenario_row_share=max_scenario_row_share,
                            poll_dec_claimed=poll_dec_claimed[0],
                            poll_dec_budget_cap=poll_dec_budget_cap,
                            poll_full_dec_claimed=poll_full_dec_claimed[0],
                            poll_full_dec_budget_cap=poll_full_dec_budget_cap,
                            poll_scen_dec_claimed=poll_scen_dec_claimed[0],
                            poll_scen_dec_claimed_fresh=poll_scen_dec_claimed_fresh[0],
                            poll_scen_dec_budget_cap=poll_scen_dec_budget_cap,
                            c_prince_dec=c_prince_dec,
                            c_non_prince_dec=c_non_prince_dec,
                            max_prince_row_share=max_prince_row_share,
                            poll_prince_dec_claimed=poll_prince_dec_claimed[0],
                            poll_prince_dec_claimed_fresh=poll_prince_dec_claimed_fresh[0],
                            poll_prince_dec_budget_cap=poll_prince_dec_budget_cap,
                            poll_non_prince_dec_claimed=poll_non_prince_dec_claimed[0],
                            poll_non_prince_dec_budget_cap=poll_non_prince_dec_budget_cap,
                        )
                        if pull_action != "pull":
                            stop_reason = budget_reason
                            if pull_action == "purge_remote":
                                if budget_reason == "excess_prince_cap":
                                    backpressure_state["excess_prince_purged"] += 1
                                else:
                                    backpressure_state["excess_scenario_purged"] += 1
                        if not stop_reason and min_controller_free_bytes > 0:
                            try:
                                du_free = int(shutil.disk_usage(staging_chunks_dir).free)
                            except OSError:
                                du_free = min_controller_free_bytes
                            prev_min = backpressure_state["min_observed_free_bytes"]
                            if prev_min is None or du_free < prev_min:
                                backpressure_state["min_observed_free_bytes"] = du_free
                            eff_free = du_free - inflight_bytes[0]
                            eff_free_after = eff_free - est_chunk_bytes
                            if du_free < min_controller_free_bytes or eff_free_after < min_controller_free_bytes:
                                backpressure_state["free_disk_floor_hits"] += 1
                                pull_action = "stop_vm"
                                stop_reason = "free_disk_floor"
                                if not backpressure_state["free_disk_warned"]:
                                    backpressure_state["free_disk_warned"] = True
                                    print(
                                        f"[fc_online_rl:{self.config.lineage_id}] WARN: controller free disk "
                                        f"{du_free / (1024**3):.2f} GiB (projected {eff_free_after / (1024**3):.2f} GiB after in-flight+chunk) "
                                        f"< reservation floor {min_controller_free_bytes / (1024**3):.2f} GiB; "
                                        f"pausing chunk .npz pulls until current batch merges and frees space",
                                        flush=True,
                                    )
                        if not stop_reason and max_staging_bytes > 0:
                            cur_staged_plus_inflight = staged_bytes[0] + inflight_bytes[0]
                            projected_bytes = cur_staged_plus_inflight + est_chunk_bytes
                            can_bypass_first = (accumulated_decisions == 0 and poll_dec_claimed[0] == 0)
                            if (not can_bypass_first) and (
                                cur_staged_plus_inflight >= max_staging_bytes
                                or projected_bytes > max_staging_bytes
                            ):
                                backpressure_state["staging_byte_cap_hits"] += 1
                                pull_action = "stop_vm"
                                stop_reason = "staging_byte_cap"
                        if stop_reason:
                            try:
                                if local_j_path.exists():
                                    local_j_path.unlink()
                            except OSError:
                                pass
                            if pull_action == "stop_vm":
                                out["backpressured"] = True
                                # Do NOT break out of rem_jsons: keep scanning to purge remote stale/foreign/duplicate chunks!
                                skip_pull_fresh = True
                            elif pull_action == "purge_remote":
                                if stop_reason == "excess_prince_cap":
                                    out["excess_prince_dropped"] += 1
                                    out["excess_prince_chunk_ids"].append(local_j_name)
                                else:
                                    out["excess_scenario_dropped"] += 1
                                    out["excess_scenario_chunk_ids"].append(local_j_name)
                        else:
                            poll_dec_claimed[0] += c_dec
                            poll_full_dec_claimed[0] += c_full_dec
                            poll_scen_dec_claimed[0] += c_scen_dec
                            poll_prince_dec_claimed[0] += c_prince_dec
                            poll_non_prince_dec_claimed[0] += c_non_prince_dec
                            if c_is_fresh_scen:
                                poll_scen_dec_claimed_fresh[0] += c_scen_dec
                                poll_prince_dec_claimed_fresh[0] += c_prince_dec
                            inflight_bytes[0] += est_chunk_bytes
                            cur_peak = staged_bytes[0] + inflight_bytes[0]
                            if cur_peak > backpressure_state["peak_staged_plus_inflight_bytes"]:
                                backpressure_state["peak_staged_plus_inflight_bytes"] = cur_peak
                    if stop_reason:
                        if pull_action == "purge_remote":
                            rm_ok, rm_err = _remote_rm_files(ip, [rem_json, rem_npz])
                            if not rm_ok and rm_err:
                                out["error"] = f"{vm_name}:rm_excess_scen_failed:{j_base}:{rm_err}"
                        continue
                    try:
                        _scp_from_vm(
                            ip,
                            rem_npz,
                            local_npz_path,
                            run_cmd_fn=self.transfer_cmd_fn,
                            timeout=SCP_TIMEOUT_SEC,
                        )
                        pulled_ok = is_valid_npz_file(local_npz_path)
                    except Exception as exc:
                        with self._stage_lock:
                            poll_dec_claimed[0] = max(0, poll_dec_claimed[0] - c_dec)
                            poll_full_dec_claimed[0] = max(0, poll_full_dec_claimed[0] - c_full_dec)
                            poll_scen_dec_claimed[0] = max(0, poll_scen_dec_claimed[0] - c_scen_dec)
                            poll_prince_dec_claimed[0] = max(0, poll_prince_dec_claimed[0] - c_prince_dec)
                            poll_non_prince_dec_claimed[0] = max(0, poll_non_prince_dec_claimed[0] - c_non_prince_dec)
                            if c_is_fresh_scen:
                                poll_scen_dec_claimed_fresh[0] = max(0, poll_scen_dec_claimed_fresh[0] - c_scen_dec)
                                poll_prince_dec_claimed_fresh[0] = max(0, poll_prince_dec_claimed_fresh[0] - c_prince_dec)
                            inflight_bytes[0] = max(0, inflight_bytes[0] - est_chunk_bytes)
                        out["error"] = f"{vm_name}:pull_chunk_npz_error:{type(exc).__name__}:{exc}"
                        continue
                    if not pulled_ok:
                        with self._stage_lock:
                            poll_dec_claimed[0] = max(0, poll_dec_claimed[0] - c_dec)
                            poll_full_dec_claimed[0] = max(0, poll_full_dec_claimed[0] - c_full_dec)
                            poll_scen_dec_claimed[0] = max(0, poll_scen_dec_claimed[0] - c_scen_dec)
                            poll_prince_dec_claimed[0] = max(0, poll_prince_dec_claimed[0] - c_prince_dec)
                            poll_non_prince_dec_claimed[0] = max(0, poll_non_prince_dec_claimed[0] - c_non_prince_dec)
                            if c_is_fresh_scen:
                                poll_scen_dec_claimed_fresh[0] = max(0, poll_scen_dec_claimed_fresh[0] - c_scen_dec)
                                poll_prince_dec_claimed_fresh[0] = max(0, poll_prince_dec_claimed_fresh[0] - c_prince_dec)
                            inflight_bytes[0] = max(0, inflight_bytes[0] - est_chunk_bytes)
                        try:
                            if local_npz_path.exists():
                                local_npz_path.unlink()
                            if local_j_path.exists():
                                local_j_path.unlink()
                        except OSError:
                            pass
                        continue
                    actual_chunk_bytes = _estimate_chunk_bytes(cmeta, c_dec, local_npz_path)
                    with self._stage_lock:
                        inflight_bytes[0] = max(0, inflight_bytes[0] - est_chunk_bytes)
                        staged_bytes[0] += actual_chunk_bytes
                        cur_peak = staged_bytes[0] + inflight_bytes[0]
                        if cur_peak > backpressure_state["peak_staged_plus_inflight_bytes"]:
                            backpressure_state["peak_staged_plus_inflight_bytes"] = cur_peak
                    # Remove remote chunk .npz + .json ONLY after local .npz validates, checking exit code
                    rm_ok, rm_err = _remote_rm_files(ip, [rem_npz, rem_json])
                    if not rm_ok and rm_err:
                        out["error"] = f"{vm_name}:rm_pulled_failed:{j_base}:{rm_err}"
                else:
                    try:
                        if local_j_path.exists():
                            local_j_path.unlink()
                    except OSError:
                        pass
                    continue

                rem_sample = str(cmeta.get("sample_fct1_gz") or "").strip()
                if want_vgs_sample and rem_sample:
                    with vgs_pull_lock:
                        if not vgs_pulled["path"] and not local_vgs_traj.is_file():
                            try:
                                _scp_from_vm(
                                    ip,
                                    rem_sample,
                                    local_vgs_traj,
                                    run_cmd_fn=self.transfer_cmd_fn,
                                    timeout=SCP_TIMEOUT_SEC,
                                )
                                vgs_pulled["path"] = str(local_vgs_traj)
                            except Exception:
                                pass

                out["entries"].append(
                    {
                        "chunk_id": local_j_name,
                        "meta": cmeta,
                        "json_path": local_j_path,
                        "npz_path": local_npz_path,
                        "decisions": c_dec,
                    }
                )
                out["decisions"] += c_dec
            return out

        # Retry pushing current policy to any VM whose acknowledged (policy_iter, sha) is behind
        policy_push_retries += _retry_stale_vm_policy_pushes()

        now_poll_init = float(self.clock_fn())
        if self._fleet_last_usable_decision_ts is None:
            self._fleet_last_usable_decision_ts = now_poll_init
        with self._stage_lock:
            for vn in self.fleet.active_cpu_vms:
                self._vm_last_usable_chunk_ts.setdefault(vn, now_poll_init)

        deadline = now_poll_init + float(self.config.stream_collect_timeout_sec)
        non_prince_grace_deadline, scenario_full_game_grace_deadline = compute_stream_grace_deadlines(
            now_poll_init,
            deadline,
            max_scenario_row_share=max_scenario_row_share,
            hold_complete_crn_groups=bool(self.config.hold_complete_crn_groups),
        )

        def _staged_ready_for_merge(now_ts: float) -> bool:
            if self._short_stream_merge == (iteration, accumulated_decisions):
                return False
            return is_staged_stream_ready_for_merge(
                now_ts=now_ts,
                accumulated_decisions=accumulated_decisions,
                poll_target_decisions=poll_target_decisions,
                staged_entries=staged_entries,
                max_scenario_row_share=max_scenario_row_share,
                max_prince_row_share=max_prince_row_share,
                non_prince_grace_deadline=non_prince_grace_deadline,
                scenario_full_game_grace_deadline=scenario_full_game_grace_deadline,
                entry_diff_fn=_entry_diff_decisions,
                entry_scen_fn=_entry_scenario_decisions,
            )

        poll_count = 0
        fleet_stream_stalled = False
        stalled_restarted_vms: List[str] = []
        stalled_evicted_vms: List[str] = []
        backfilled_vms: List[str] = []
        while not _staged_ready_for_merge(float(self.clock_fn())):
            if self.stop_event.is_set():
                break
            poll_count += 1
            if poll_count > 1:
                policy_push_retries += _retry_stale_vm_policy_pushes()
            vm_items = list(self.fleet.active_cpu_vms.items())
            if not vm_items:
                added_bf = self._maybe_backfill_cpu_fleet(
                    reason="zero_active_cpu_vms",
                    current_cvfc=current_cvfc,
                    mix=mix,
                    policy_iter=ref_policy_iter,
                )
                if added_bf:
                    backfilled_vms.extend(added_bf)
                    vm_items = list(self.fleet.active_cpu_vms.items())
                if not vm_items:
                    break
            pass_new_decisions = 0
            evicted_this_pass = False
            backpressured_vms_this_pass: set[str] = set()
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(vm_items))) as ex:
                futs = [ex.submit(_poll_one_vm, vn, info) for vn, info in vm_items]
                for fut in concurrent.futures.as_completed(futs):
                    res = fut.result()
                    res_vn = str(res["vm_name"])
                    res_now = float(self.clock_fn())
                    if res["error"]:
                        errors.append(res["error"])
                    if res.get("backpressured"):
                        backpressured_vms_this_pass.add(res_vn)
                    if res.get("ssh_unreachable"):
                        with self._stage_lock:
                            h = self._ensure_vm_health(res_vn)
                            h["consecutive_ssh_failures"] = int(h.get("consecutive_ssh_failures", 0) or 0) + 1
                            h["consecutive_failures"] = int(h.get("consecutive_failures", 0) or 0) + 1
                            h["last_error"] = str(res["error"])
                            ssh_cf = h["consecutive_ssh_failures"]
                        print(
                            f"[fc_online_rl:{self.config.lineage_id}] WARN: SSH poll unreachable on {res_vn} "
                            f"({ssh_cf}/3): {res['error']}",
                            flush=True,
                        )
                        if ssh_cf >= 3:
                            self._evict_dead_cpu_vm(res_vn, reason=f"ssh_unreachable_3x:{res['error']}")
                            evicted_this_pass = True
                    else:
                        with self._stage_lock:
                            h = self._ensure_vm_health(res_vn)
                            h["consecutive_ssh_failures"] = 0
                            if res["entries"]:
                                h["chunks_pulled"] = int(h.get("chunks_pulled", 0) or 0) + len(res["entries"])
                                h["last_usable_chunk_ts"] = res_now
                                self._vm_last_usable_chunk_ts[res_vn] = res_now
                                self._vm_stall_restarts[res_vn] = 0
                    if res["stale_dropped"] > 0:
                        stale_chunks_dropped += int(res["stale_dropped"])
                        self._stale_chunks_dropped_total += int(res["stale_dropped"])
                        for bk in ("t_lt_150", "t_150_249", "t_ge_250"):
                            stale_dropped_by_turn[bk] += int(res.get("stale_dropped_by_turn", {}).get(bk, 0) or 0)
                            full_stale_dropped_by_turn[bk] += int(
                                res.get("full_stale_dropped_by_turn", {}).get(bk, 0) or 0
                            )
                    if res["stale_chunk_ids"]:
                        self._mark_chunks_consumed(res["stale_chunk_ids"], iteration=iteration, reason="stale_remote")
                    if res.get("foreign_dropped", 0) > 0:
                        foreign_chunks_dropped += int(res["foreign_dropped"])
                        self._foreign_chunks_dropped_total += int(res["foreign_dropped"])
                    if res.get("foreign_chunk_ids"):
                        self._mark_chunks_consumed(
                            res["foreign_chunk_ids"], iteration=iteration, reason="foreign_policy_sha_remote"
                        )
                    if res.get("excess_scenario_chunk_ids"):
                        self._mark_chunks_consumed(
                            res["excess_scenario_chunk_ids"], iteration=iteration, reason="excess_scenario_remote"
                        )
                    if res.get("excess_prince_chunk_ids"):
                        self._mark_chunks_consumed(
                            res["excess_prince_chunk_ids"], iteration=iteration, reason="excess_prince_remote"
                        )
                    duplicate_chunks_skipped += int(res["duplicate_skipped"])
                    for entry in res["entries"]:
                        cid = str(entry["chunk_id"])
                        if cid not in seen_local_json:
                            seen_local_json.add(cid)
                            staged_entries.append(entry)
                            dec_n = int(entry["decisions"])
                            accumulated_decisions += dec_n
                            if dec_n > 0:
                                pass_new_decisions += dec_n

            now_after_poll = float(self.clock_fn())
            pass_backpressured = (
                backpressure_state["staging_byte_cap_hits"] > 0
                or backpressure_state["free_disk_floor_hits"] > 0
            )
            if pass_new_decisions > 0 or pass_backpressured:
                self._fleet_last_usable_decision_ts = now_after_poll

            if pass_backpressured:
                # Respect staging backpressure pause: never falsely mark paused workers as stalled
                with self._stage_lock:
                    for vn in self.fleet.active_cpu_vms:
                        self._vm_last_usable_chunk_ts[vn] = max(
                            float(self._vm_last_usable_chunk_ts.get(vn, 0.0)), now_after_poll
                        )
            else:
                if backpressured_vms_this_pass:
                    with self._stage_lock:
                        for vn in backpressured_vms_this_pass:
                            self._vm_last_usable_chunk_ts[vn] = max(
                                float(self._vm_last_usable_chunk_ts.get(vn, 0.0)), now_after_poll
                            )
                # Detect live-PID streaming workers producing 0 usable chunks for >15m (default 900s)
                vm_stall_limit = float(self.config.stream_vm_stall_timeout_sec)
                vms_to_restart: List[str] = []
                for vn in list(self.fleet.active_cpu_vms.keys()):
                    if vn in backpressured_vms_this_pass:
                        continue
                    with self._stage_lock:
                        last_ts = float(self._vm_last_usable_chunk_ts.setdefault(vn, now_after_poll))
                        restarts_n = int(self._vm_stall_restarts.get(vn, 0) or 0)
                    stall_sec = now_after_poll - last_ts
                    if stall_sec > vm_stall_limit:
                        if restarts_n < 1:
                            print(
                                f"[fc_online_rl:{self.config.lineage_id}] WARN: streaming worker {vn} produced "
                                f"0 usable chunks for {stall_sec:.0f}s (>{vm_stall_limit:.0f}s, not backpressured); "
                                f"restarting worker actor.",
                                flush=True,
                            )
                            self._stop_single_streaming_actor(vn)
                            with self._stage_lock:
                                self._vm_stall_restarts[vn] = restarts_n + 1
                                self._vm_last_usable_chunk_ts[vn] = now_after_poll
                                h = self._ensure_vm_health(vn)
                                h["last_error"] = f"stream_zero_chunks_restart({int(stall_sec)}s)"
                                h["actor_pid"] = 0
                            vms_to_restart.append(vn)
                            stalled_restarted_vms.append(vn)
                        else:
                            self._evict_dead_cpu_vm(
                                vn,
                                reason=f"stream_zero_chunks_stall>{int(stall_sec)}s_after_restart",
                            )
                            evicted_this_pass = True
                            stalled_evicted_vms.append(vn)
                if vms_to_restart:
                    try:
                        self._start_streaming_actors(
                            current_cvfc=current_cvfc,
                            mix=mix,
                            policy_iter=ref_policy_iter,
                            check_liveness=False,
                        )
                    except Exception as exc:
                        errors.append(f"stalled_actor_restart:{type(exc).__name__}:{exc}")

            if evicted_this_pass:
                added_bf = self._maybe_backfill_cpu_fleet(
                    reason="stream_eviction",
                    current_cvfc=current_cvfc,
                    mix=mix,
                    policy_iter=ref_policy_iter,
                )
                if added_bf:
                    backfilled_vms.extend(added_bf)

            if _staged_ready_for_merge(now_after_poll):
                break
            if pass_backpressured:
                break
            # Fleet-wide stall halt: no new usable decisions for >=20m (default 1200s) while not backpressured
            fleet_stall_limit = float(self.config.stream_fleet_stall_timeout_sec)
            fleet_stall_sec = now_after_poll - float(self._fleet_last_usable_decision_ts)
            if fleet_stall_sec >= fleet_stall_limit:
                fleet_stream_stalled = True
                self.status = "HALTED_STREAM_STALL"
                self.halt_reason = (
                    f"fleet_stream_stall_no_usable_decisions({int(fleet_stall_sec)}s>={int(fleet_stall_limit)}s)"
                )
                self._log_escalation_alert(
                    "HALTED_STREAM_STALL",
                    f"Fleet produced 0 new usable decisions for {fleet_stall_sec:.0f}s (limit={fleet_stall_limit:.0f}s, not backpressured); halting cleanly.",
                    details={
                        "stall_sec": round(fleet_stall_sec, 1),
                        "timeout_sec": fleet_stall_limit,
                        "active_cpu_vms": sorted(self.fleet.active_cpu_vms.keys()),
                        "stalled_restarted_vms": list(stalled_restarted_vms),
                        "stalled_evicted_vms": list(stalled_evicted_vms),
                    },
                )
                break
            if now_after_poll >= deadline or self.stop_event.is_set():
                break

            # Periodically verify actor liveness and auto-restart dead/preempted actors
            if poll_count % 4 == 0:
                try:
                    self._start_streaming_actors(
                        current_cvfc=current_cvfc,
                        mix=mix,
                        policy_iter=ref_policy_iter,
                        check_liveness=True,
                    )
                except Exception as exc:
                    errors.append(f"actor_health_check:{type(exc).__name__}:{exc}")

            self.sleep_fn(float(self.config.stream_poll_sec))

        staging_backpressure_summary = {
            "max_staging_bytes": max_staging_bytes,
            "min_controller_free_bytes": min_controller_free_bytes,
            "staged_bytes_at_poll_end": int(staged_bytes[0]),
            "peak_staged_plus_inflight_bytes": int(backpressure_state["peak_staged_plus_inflight_bytes"]),
            "staging_byte_cap_hits": int(backpressure_state["staging_byte_cap_hits"]),
            "free_disk_floor_hits": int(backpressure_state["free_disk_floor_hits"]),
            "min_observed_free_bytes": backpressure_state["min_observed_free_bytes"],
            "excess_scenario_purged": int(backpressure_state["excess_scenario_purged"]),
            "excess_prince_purged": int(backpressure_state["excess_prince_purged"]),
        }

        # If we stopped or timed out before hitting poll_target_decisions, keep pulled chunks staged for next cycle!
        if accumulated_decisions < poll_target_decisions:
            return OnlineTelemetry(
                decisions=accumulated_decisions,
                games_completed=sum(
                    int(e["meta"].get("games_completed", e["meta"].get("games", 0)) or 0) for e in staged_entries
                ),
                cp_leak=0,
                extra={
                    "actor_mode": "stream",
                    "chunks_buffered": len(staged_entries),
                    "stale_chunks_dropped": stale_chunks_dropped,
                    "stale_dropped_by_turn": dict(stale_dropped_by_turn),
                    "foreign_chunks_dropped": foreign_chunks_dropped,
                    "duplicate_chunks_skipped": duplicate_chunks_skipped,
                    "policy_push_retries": policy_push_retries,
                    "staging_backpressure": staging_backpressure_summary,
                    "fleet_stream_stalled": fleet_stream_stalled,
                    "stalled_restarted_vms": stalled_restarted_vms,
                    "stalled_evicted_vms": stalled_evicted_vms,
                    "backfilled_vms": backfilled_vms,
                    "errors": errors,
                    "engine_profile": self.config.engine_profile,
                },
            )

        # P0 #3 + Bug #18 + Bug #31 + Bug #33/#36 + Bug #72: Always prioritize NEWEST `policy_iter`
        # first, reserve `min_prince_row_share` before filling pure King/Emperor chunks so Prince
        # anchors never starve to 0%, and balance full-game + scenario pools when active.
        min_prince_row_share: Optional[float] = (
            max(0.05, target_prince_share - 0.10)
            if max_prince_row_share is not None and target_prince_share >= 0.15
            else None
        )
        selected_entries, excess_entries = select_streaming_chunks_for_merge(
            staged_entries,
            select_target_decisions=select_target_decisions,
            max_prince_row_share=max_prince_row_share,
            max_scenario_row_share=max_scenario_row_share,
            entry_diff_fn=_entry_diff_decisions,
            entry_scen_fn=_entry_scenario_decisions,
            min_prince_row_share=min_prince_row_share,
        )
        # On a retry include additional staged chunks so a short complete episode can fit.
        if self._short_stream_merge and self._short_stream_merge[0] == iteration:
            selected_entries.extend(excess_entries)
            excess_entries = []
        selected_decisions = sum(int(e["decisions"]) for e in selected_entries)

        selected_chunks = [e["meta"] for e in selected_entries]
        selected_npz_paths = [Path(e["npz_path"]) for e in selected_entries if Path(e["npz_path"]).is_file()]
        if len(selected_npz_paths) != len(selected_entries):
            raise RuntimeError("Selected streaming shard disappeared before merge")

        # Fail closed: verify uniform engine_sha256 across all selected chunks
        chunk_shas: Dict[str, str] = {}
        for idx_c, cm in enumerate(selected_chunks):
            vn = str(cm.get("vm_name") or f"chunk_{idx_c}")
            # A restarted VM may now be running a different engine.
            vsha = str(cm.get("engine_sha256") or "").strip()
            chunk_shas[f"{vn}#{idx_c}"] = vsha
        observed_shas = {s for s in chunk_shas.values() if s}
        if len(observed_shas) > 1:
            raise RuntimeError(
                f"Non-uniform engine_sha256 across streaming chunks in iter={iteration}: {chunk_shas}"
            )
        expected_batch_sha = (
            self.engine_sha256
            if (self.engine_sha256 and not self.engine_sha256.endswith("_unverified"))
            else ""
        )
        if self._enable_remote_staging:
            verify_stream_engine_hashes(chunk_shas, expected_batch_sha)
        elif expected_batch_sha:
            for ck, vsha in chunk_shas.items():
                if vsha and vsha != expected_batch_sha:
                    raise RuntimeError(
                        f"Streaming chunk {ck} reported engine_sha256={vsha[:16]} != expected {expected_batch_sha[:16]}"
                    )

        local_merged_batch = ""
        merge_meta: Optional[Dict[str, Any]] = None
        total_decisions = selected_decisions
        if selected_npz_paths:
            merged_path = local_iter_dir / "batch.npz"
            merge_meta = merge_and_validate_npz_shards(
                selected_npz_paths,
                merged_path,
                observed_cp_leak=0,
                max_decisions=self.config.max_decisions_per_update,
                max_diff_row_shares=({0: max_prince_row_share} if max_prince_row_share is not None else None),
                min_diff_row_shares=({0: min_prince_row_share} if min_prince_row_share is not None else None),
                max_scenario_row_share=max_scenario_row_share,
                merge_lock_path=self.config.claims_dir / "npz_merge.lock",
            )
            total_decisions = int(merge_meta["n_samples"])
            if total_decisions < poll_target_decisions:
                self._short_stream_merge = (iteration, accumulated_decisions)
                return OnlineTelemetry(
                    decisions=total_decisions, games_completed=0,
                    extra={"actor_mode": "stream", "chunks_buffered": len(staged_entries),
                           "merge_meta": merge_meta, "staging_backpressure": staging_backpressure_summary},
                )
            self._short_stream_merge = None
            # Entirely unused shards can safely carry over. Never replay a partially used shard.
            counts = merge_meta["retained_rows_by_shard"]
            if sum(counts.values()) != total_decisions:
                raise RuntimeError("Retained shard counts do not match merged row count")
            excess_entries.extend(e for e in selected_entries if str(e["npz_path"]) not in counts)
            selected_entries = [e for e in selected_entries if str(e["npz_path"]) in counts]
            selected_chunks = [e["meta"] for e in selected_entries]
            selected_chunk_ids = [str(e["chunk_id"]) for e in selected_entries]
            cleanup_merged_controller_shards(merged_path, list(counts))
            for entry in selected_entries:
                jp = Path(entry["json_path"])
                try:
                    if jp.exists():
                        jp.unlink()
                except OSError:
                    pass
            self._mark_chunks_consumed(selected_chunk_ids, iteration=iteration, reason="merged")
            local_merged_batch = str(merged_path)

        def _weighted_mean(keys_in_order: Sequence[str], default: Optional[float] = None) -> Optional[float]:
            num = 0.0
            den = 0.0
            for cm in selected_chunks:
                val = None
                for k_name in keys_in_order:
                    if cm.get(k_name) is not None:
                        val = cm.get(k_name)
                        break
                if val is None:
                    continue
                try:
                    fv = float(val)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(fv):
                    return fv
                w = max(1.0, float(cm.get("games_completed", cm.get("games", cm.get("decisions", 1))) or 1.0))
                num += fv * w
                den += w
            return (num / den) if den > 0.0 else default

        def _pool_subgroup_ratio(
            sum_key: str,
            count_key: str,
            fallback_keys: Sequence[str],
            default: Optional[float] = None,
        ) -> Optional[float]:
            if selected_chunks and all(cm.get(count_key) is not None and cm.get(sum_key) is not None for cm in selected_chunks):
                tot_num = sum(float(cm.get(sum_key, 0.0) or 0.0) for cm in selected_chunks)
                tot_den = sum(float(cm.get(count_key, 0.0) or 0.0) for cm in selected_chunks)
                if tot_den > 0.0:
                    return tot_num / tot_den
                return default
            return _weighted_mean(fallback_keys, default)

        def _pool_subgroup_count(keys: Sequence[str]) -> Optional[int]:
            if not selected_chunks:
                return None
            total = 0
            for cm in selected_chunks:
                val = None
                for k_name in keys:
                    if cm.get(k_name) is not None:
                        val = cm.get(k_name)
                        break
                if val is None:
                    return None
                total += int(val or 0)
            return total

        total_games = sum(int(c.get("games_completed", c.get("games", 0)) or 0) for c in selected_chunks)
        retained = (merge_meta or {}).get("retained_rows_by_shard", {})
        policy_iter_hist: Dict[str, int] = {}
        lag_dec_sum = 0.0
        lag_dec_tot = 0
        for entry in selected_entries:
            cm = entry["meta"]
            p_it = int(cm.get("policy_iter", ref_policy_iter) or 0)
            dec_n = retained[str(entry["npz_path"])]
            if not dec_n:
                continue
            p_key = str(p_it)
            policy_iter_hist[p_key] = policy_iter_hist.get(p_key, 0) + dec_n
            lag_val = max(0, ref_policy_iter - p_it)
            lag_dec_sum += float(lag_val) * float(dec_n)
            lag_dec_tot += dec_n
        if lag_dec_tot != total_decisions:
            raise RuntimeError("Policy iteration histogram does not match merged row count")
        policy_iters_seen = sorted(map(int, policy_iter_hist))
        max_lag_obs = max(0, ref_policy_iter - min(policy_iters_seen)) if policy_iters_seen else 0
        mean_policy_lag = (lag_dec_sum / float(lag_dec_tot)) if lag_dec_tot > 0 else 0.0
        stream_freshness = {
            "ref_policy_iter": int(ref_policy_iter),
            "policy_iter_hist": dict(sorted(policy_iter_hist.items(), key=lambda kv: int(kv[0]))),
            "mean_policy_lag": round(mean_policy_lag, 6),
            "max_policy_lag_seen": int(max_lag_obs),
            "stale_chunks_dropped": int(stale_chunks_dropped),
            "stale_dropped_by_turn": dict(stale_dropped_by_turn),
        }
        signal_health = _pool_signal_health_telemetry(selected_chunks, merge_meta=merge_meta)

        # Exact subgroup pooling for T100 cities: apply Prince -> alive -> all fallback ONCE across selected population
        if selected_chunks and all(
            cm.get("prince_t100_n") is not None and cm.get("all_t100_n") is not None
            for cm in selected_chunks
        ):
            p_t100_sum = sum(float(cm.get("prince_t100_sum", 0.0) or 0.0) for cm in selected_chunks)
            p_t100_n = sum(int(cm.get("prince_t100_n", 0) or 0) for cm in selected_chunks)
            al_t100_sum = sum(float(cm.get("alive_t100_sum", 0.0) or 0.0) for cm in selected_chunks)
            al_t100_n = sum(int(cm.get("alive_t100_n", 0) or 0) for cm in selected_chunks)
            all_t100_sum = sum(float(cm.get("all_t100_sum", 0.0) or 0.0) for cm in selected_chunks)
            all_t100_n = sum(int(cm.get("all_t100_n", 0) or 0) for cm in selected_chunks)
            if p_t100_n > 0:
                pooled_t100: Optional[float] = p_t100_sum / float(p_t100_n)
            elif al_t100_n > 0:
                pooled_t100 = al_t100_sum / float(al_t100_n)
            elif all_t100_n > 0:
                pooled_t100 = all_t100_sum / float(all_t100_n)
            else:
                has_scen_only = any(int(cm.get("scenario_games", 0) or 0) > 0 for cm in selected_chunks)
                pooled_t100 = None if has_scen_only else (0.0 if total_games > 0 else None)
        else:
            pooled_t100 = _weighted_mean(("t100_cities",), None)

        # Exact subgroup pooling for dow_rate using dow_count / total_games (or dow_n)
        if selected_chunks and all(cm.get("dow_count") is not None for cm in selected_chunks):
            tot_dow = sum(float(cm.get("dow_count", 0.0) or 0.0) for cm in selected_chunks)
            tot_dow_n = sum(
                int(cm.get("dow_n", cm.get("games_completed", cm.get("games", 0))) or 0)
                for cm in selected_chunks
            )
            dow_mean: Optional[float] = (tot_dow / float(tot_dow_n)) if tot_dow_n > 0 else 0.0
        else:
            dow_mean = _weighted_mean(("dow_rate",), 0.0)

        val_kl_mean = _weighted_mean(("val_max_sub_kl",), 0.0)
        # Bug #39: Prefer Prince-only Archipelago WR and NEVER fall back to King/Emperor Archipelago
        # when the lineage tracks Prince baselines (`prince_archipelago_n` present & Prince in mix/baseline).
        pooled_prince_arch_n = _pool_subgroup_count(("prince_archipelago_n",))
        pooled_prince_arch_wr = (
            _pool_subgroup_ratio("prince_archipelago_wins", "prince_archipelago_n", ("prince_archipelago_wr",))
            if (pooled_prince_arch_n is not None and pooled_prince_arch_n > 0)
            else None
        )
        require_prince_arch = bool(
            (pooled_prince_arch_n is not None)
            and (target_prince_share > 0.0 or int(self.baseline_prince_games or 0) > 0)
        )
        pooled_arch_wr, pooled_arch_n = resolve_pooled_archipelago_wr(
            prince_arch_n=pooled_prince_arch_n,
            prince_arch_wr=pooled_prince_arch_wr,
            all_arch_n=_pool_subgroup_count(("archipelago_n", "archipelago_games")),
            all_arch_wr=_pool_subgroup_ratio("archipelago_wins", "archipelago_n", ("archipelago_wr",)),
            require_prince_only=require_prince_arch,
        )
        return OnlineTelemetry(
            decisions=total_decisions,
            games_completed=total_games,
            cp_leak=0,
            dow_rate=float(dow_mean) if dow_mean is not None else 0.0,
            bankrupt_turns_delta=_weighted_mean(("bankrupt_turns_delta",), None),
            t100_cities=pooled_t100,
            val_max_sub_kl=float(val_kl_mean) if val_kl_mean is not None else 0.0,
            cum_kl_from_pi0=_weighted_mean(("cum_kl_from_pi0",)),
            policy_entropy=_weighted_mean(("policy_entropy",)),
            prince_wr_drop_pp=_weighted_mean(("prince_wr_drop_pp",)),
            archipelago_wr_ratio=_weighted_mean(("archipelago_wr_ratio",)),
            rolling_t200_sci=_pool_subgroup_ratio("t200_sci_sum", "t200_sci_n", ("rolling_t200_sci", "t200_sci")),
            rolling_wr=_pool_subgroup_ratio("rolling_wins", "rolling_n", ("rolling_wr",)),
            prince_wr=_pool_subgroup_ratio("prince_wins", "prince_n", ("prince_wr",)),
            prince_games=_pool_subgroup_count(("prince_n", "prince_games")),
            king_wr=_pool_subgroup_ratio("king_wins", "king_n", ("king_wr",)),
            emperor_wr=_pool_subgroup_ratio("emperor_wins", "emperor_n", ("emperor_wr",)),
            deity_wr=_pool_subgroup_ratio("deity_wins", "deity_n", ("deity_wr",)),
            archipelago_wr=pooled_arch_wr,
            archipelago_games=pooled_arch_n,
            bankrupt_turns=_pool_subgroup_ratio("bankrupt_turns_sum", "bankrupt_turns_n", ("bankrupt_turns",)),
            extra={
                "actor_mode": "stream",
                "chunks_merged": len(selected_chunks),
                "chunks_carried_over": len(excess_entries),
                "decisions_carried_over": sum(int(e["decisions"]) for e in excess_entries),
                "stale_chunks_dropped": stale_chunks_dropped,
                "stale_chunks_dropped_total": int(self._stale_chunks_dropped_total),
                "stale_dropped_by_turn": dict(stale_dropped_by_turn),
                "full_stale_dropped_by_turn": dict(full_stale_dropped_by_turn),
                "subsystem_row_share": signal_health["subsystem_row_share"],
                "diff_row_share": dict((merge_meta or {}).get("diff_row_share") or {}),
                "unit_orders_eligible_total": signal_health["unit_orders_eligible_total"],
                "unit_orders_retained_total": signal_health["unit_orders_retained_total"],
                "unit_orders_war_eligible": signal_health["unit_orders_war_eligible"],
                "unit_orders_war_retained": signal_health["unit_orders_war_retained"],
                "unit_orders_peace_eligible": signal_health["unit_orders_peace_eligible"],
                "unit_orders_peace_retained": signal_health["unit_orders_peace_retained"],
                "unit_order_retention_rate": signal_health["unit_order_retention_rate"],
                "unit_order_war_retention_rate": signal_health["unit_order_war_retention_rate"],
                "unit_order_peace_retention_rate": signal_health["unit_order_peace_retention_rate"],
                "reward_component_means": signal_health["reward_component_means"],
                "cap_loss_on_capture_turn_frac": signal_health["cap_loss_on_capture_turn_frac"],
                "cap_loss_games": signal_health["cap_loss_games"],
                "cap_loss_on_capture_turn_hits": signal_health["cap_loss_on_capture_turn_hits"],
                "games_by_turn": signal_health["games_by_turn"],
                "full_games_by_turn": signal_health["full_games_by_turn"],
                "staging_backpressure": staging_backpressure_summary,
                "foreign_chunks_dropped": foreign_chunks_dropped,
                "foreign_chunks_dropped_total": int(self._foreign_chunks_dropped_total),
                "duplicate_chunks_skipped": duplicate_chunks_skipped,
                "policy_push_retries": policy_push_retries,
                "policy_iters_seen": policy_iters_seen,
                "max_policy_lag_observed": max_lag_obs,
                "stream_freshness": stream_freshness,
                "rl_batch": local_merged_batch,
                "local_rl_batch": local_merged_batch,
                "merge_meta": merge_meta,
                "vgs_sample_fct1": vgs_pulled["path"],
                "vm_count": len({str(c.get("vm_name", "")) for c in selected_chunks if c.get("vm_name")}),
                "errors": errors,
                "mix_spec_json": mix.to_mix_spec_json(),
                "engine_profile": self.config.engine_profile,
            },
        )

    def _default_collect_batch(
        self,
        iteration: int,
        current_cvfc: Path,
        mix: CurriculumMix,
    ) -> OnlineTelemetry:
        if self.config.actor_mode == "stream":
            return self._collect_streaming_iteration_batch(iteration, mix, current_cvfc)

        if self.config.dry_run:
            return OnlineTelemetry(
                decisions=self.config.min_decisions_per_update,
                games_completed=64,
                cp_leak=0,
                dow_rate=0.02,
                bankrupt_turns_delta=None,
                t100_cities=4.2,
                val_max_sub_kl=0.03,
                cum_kl_from_pi0=min(0.15, 0.005 * iteration),
                policy_entropy=0.85,
                prince_wr_drop_pp=0.0,
                archipelago_wr_ratio=1.0,
                rolling_t200_sci=85.0 + iteration * 2.0,
                rolling_wr=min(0.95, 0.50 + iteration * 0.01),
                prince_wr=min(0.95, 0.55 + iteration * 0.03),
                king_wr=min(0.90, 0.10 + iteration * 0.02),
                emperor_wr=min(0.80, 0.05 + iteration * 0.01),
            )

        if not self.fleet.active_cpu_vms:
            raise RuntimeError("No active CPU actor VMs available for live batch collection.")

        mix_spec_json = mix.to_mix_spec_json()
        accum = self._batch_accum.setdefault(
            iteration,
            {"wave": 0, "vm_records": [], "wave_batches": [], "vgs_sample": ""},
        )
        wave_idx = int(accum["wave"])
        wave_suffix = "" if wave_idx == 0 else f"_w{wave_idx:02d}"
        wave_seed_base = int(self.config.seed_base) + wave_idx * 100_000
        remote_dir = f"{self.config.remote_work_root}/{self.config.lineage_id}/iter_{iteration:04d}{wave_suffix}"
        local_iter_dir = self.work_dir / f"iter_{iteration:04d}"
        local_vgs_traj = self.work_dir / "vgs" / f"frontier_iter_{iteration:04d}.fct1.gz"
        want_vgs_sample = should_trigger_frontier_vgs(
            iteration,
            vgs_every=self.config.vgs_every,
            last_vgs_iteration=self.last_vgs_iteration,
            rolled_back=False,
        )

        vm_items = list(self.fleet.active_cpu_vms.items())
        vm_records: List[Dict[str, Any]] = []
        pulled_shards: List[Path] = []
        errors: List[str] = []
        vgs_pull_lock = threading.Lock()
        vgs_pulled = {"path": str(accum.get("vgs_sample") or "")}

        def _actor_report(output: Union[str, bytes, None], vm_name: str) -> Dict[str, Any]:
            # TimeoutExpired can carry flushed actor telemetry as bytes even with text=True.
            if isinstance(output, bytes):
                output = output.decode(errors="replace")
            report = _parse_last_json_object(output or "")
            leak = int(report.get("cp_leak", 0) or 0)
            if leak > 0:
                self._raise_fatal_cp_leak(
                    cp_leak=leak, source="batch_worker", iteration=iteration,
                    chunk_meta=report, vm_name=vm_name,
                )
            return report

        def _collect_one_vm(vm_idx: int, vm_name: str, info: Mapping[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[Path], Optional[str]]:
            ip = str(info.get("ip", "")).strip()
            worker_cap = int(info.get("worker_cap", 48))
            if not ip:
                return None, None, f"{vm_name}:missing_ip"
            try:
                if self._enable_remote_staging:
                    worker_script, remote_ckpt = self._ensure_cpu_vm_staged(ip, vm_name, current_cvfc)
                else:
                    worker_script = f"{self.config.remote_repo_dir}/scripts/fc_online_actor_worker.py"
                    remote_ckpt = str(current_cvfc)
            except Exception as exc:
                return None, None, f"{vm_name}:stage_error:{type(exc).__name__}:{exc}"

            remote_vm_dir = f"{remote_dir}/{vm_name}"
            remote_cmd = build_remote_collect_batch_command(
                worker_script=worker_script,
                binary=self.config.binary,
                checkpoint=remote_ckpt,
                out_dir=remote_vm_dir,
                worker_cap=worker_cap,
                mix_spec_json=mix_spec_json,
                lineage_id=self.config.lineage_id,
                iteration=iteration,
                vm_index=vm_idx,
                games=self.config.games_per_vm,
                group_k=self.config.group_k,
                seed_base=wave_seed_base,
                gamma_turn=self.config.gamma,
                unit_keep_prob=self.config.unit_keep_prob,
                micro_keep_prob=self.config.micro_keep_prob,
                engine_profile=self.config.engine_profile,
                macro_eps=float(self.config.macro_eps or 0.0),
                save_sample_fct1=bool(want_vgs_sample and vm_idx == 0),
            )
            ssh_cmd = [*_ssh_base(ip), remote_cmd]
            try:
                proc = self.run_cmd_fn(
                    ssh_cmd,
                    capture_output=True,
                    text=True,
                    timeout=SSH_COLLECT_TIMEOUT_SEC,
                )
            except subprocess.TimeoutExpired as exc:
                _actor_report(exc.stdout, vm_name)
                return None, None, f"{vm_name}:ssh_collect_timeout({SSH_COLLECT_TIMEOUT_SEC:.0f}s)"
            except Exception as exc:
                return None, None, f"{vm_name}:{type(exc).__name__}:{exc}"
            parsed = _actor_report(proc.stdout, vm_name)
            if proc.returncode != 0:
                err_tail = (proc.stderr or proc.stdout or "").strip()[:200]
                return None, None, f"{vm_name}:rc={proc.returncode}:{err_tail}"
            if not parsed:
                return None, None, f"{vm_name}:empty_or_non_json_telemetry"
            parsed.setdefault("vm_name", vm_name)
            staged_vm_sha = self._vm_engine_sha256.get(vm_name, "")
            if staged_vm_sha and not parsed.get("engine_sha256"):
                parsed["engine_sha256"] = staged_vm_sha

            local_shard: Optional[Path] = None
            if self._enable_remote_staging:
                remote_batch = str(parsed.get("rl_batch") or f"{remote_vm_dir}/batch.npz")
                shard_prefix = "" if wave_idx == 0 else f"w{wave_idx:02d}_"
                local_shard_dst = local_iter_dir / f"{shard_prefix}shard_{vm_name}.npz"
                try:
                    local_shard = _scp_from_vm(
                        ip,
                        remote_batch,
                        local_shard_dst,
                        run_cmd_fn=self.transfer_cmd_fn,
                        timeout=SCP_TIMEOUT_SEC,
                    )
                except Exception as exc:
                    return None, None, f"{vm_name}:pull_batch_error:{type(exc).__name__}:{exc}"

                remote_sample = str(parsed.get("sample_fct1_gz") or "").strip()
                if remote_sample:
                    with vgs_pull_lock:
                        if not vgs_pulled["path"] and not local_vgs_traj.is_file():
                            try:
                                _scp_from_vm(
                                    ip,
                                    remote_sample,
                                    local_vgs_traj,
                                    run_cmd_fn=self.transfer_cmd_fn,
                                    timeout=SCP_TIMEOUT_SEC,
                                )
                                vgs_pulled["path"] = str(local_vgs_traj)
                            except Exception:
                                pass

                # Tier-1 cleanup: delete remote shard on Spot CPU VM ONLY after local `.npz` validation
                if local_shard is not None and is_valid_npz_file(local_shard):
                    norm_vm_dir = remote_vm_dir.rstrip("/")
                    if remote_batch.startswith(f"{norm_vm_dir}/"):
                        cleanup_remote_path(ip, norm_vm_dir, run_cmd_fn=self.transfer_cmd_fn)
                    else:
                        cleanup_remote_actor_batch(
                            ip,
                            remote_batch,
                            local_shard,
                            run_cmd_fn=self.transfer_cmd_fn,
                        )
                        if remote_sample:
                            cleanup_remote_path(ip, remote_sample, run_cmd_fn=self.transfer_cmd_fn)
            elif parsed.get("rl_batch") and parsed.get("local_shard_path"):
                cleanup_remote_actor_batch(
                    ip,
                    str(parsed["rl_batch"]),
                    Path(str(parsed["local_shard_path"])),
                    run_cmd_fn=self.run_cmd_fn,
                )
            return parsed, local_shard, None

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(vm_items))) as ex:
            fut_map = {
                ex.submit(_collect_one_vm, idx, vm_name, info): vm_name
                for idx, (vm_name, info) in enumerate(vm_items)
            }
            for fut in concurrent.futures.as_completed(fut_map):
                rec, shard_p, err = fut.result()
                if err:
                    errors.append(err)
                if rec is not None:
                    vm_records.append(rec)
                if shard_p is not None:
                    pulled_shards.append(shard_p)

        if not vm_records:
            raise RuntimeError(
                f"Live batch collection failed across all CPU VMs ({len(errors)} errors): {'; '.join(errors[:4])}"
            )

        # Fail closed: assert uniform engine_sha256 across ALL worker VMs in this batch!
        batch_vm_shas: Dict[str, str] = {}
        for idx_r, rec in enumerate(vm_records):
            vn = str(rec.get("vm_name") or f"vm_{idx_r}")
            vsha = str(rec.get("engine_sha256") or self._vm_engine_sha256.get(vn) or "").strip()
            batch_vm_shas[vn] = vsha
        observed_shas = {sha for sha in batch_vm_shas.values() if sha}
        if len(observed_shas) > 1:
            raise RuntimeError(
                f"Non-uniform engine_sha256 across worker VMs in batch iter={iteration}: {batch_vm_shas}"
            )
        expected_batch_sha = (
            self.engine_sha256
            if (self.engine_sha256 and not self.engine_sha256.endswith("_unverified"))
            else ""
        )
        if expected_batch_sha:
            for vn, vsha in batch_vm_shas.items():
                if vsha and vsha != expected_batch_sha:
                    raise RuntimeError(
                        f"Worker VM {vn} reported engine_sha256={vsha[:16]} != expected {expected_batch_sha[:16]}"
                    )
        if self._enable_remote_staging and any(not vsha for vsha in batch_vm_shas.values()):
            raise RuntimeError(
                f"Missing verified engine_sha256 on one or more staged worker VMs in batch iter={iteration}: {batch_vm_shas}"
            )

        accum["vm_records"].extend(vm_records)
        all_vm_records: List[Dict[str, Any]] = list(accum["vm_records"])
        if vgs_pulled["path"]:
            accum["vgs_sample"] = vgs_pulled["path"]

        def _weighted_mean(key: str, default: Optional[float] = None) -> Optional[float]:
            num = 0.0
            den = 0.0
            for rec in all_vm_records:
                val = rec.get(key)
                if val is None:
                    continue
                try:
                    fv = float(val)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(fv):
                    return fv
                w = max(1.0, float(rec.get("games_completed", rec.get("decisions", 1)) or 1.0))
                num += fv * w
                den += w
            return (num / den) if den > 0.0 else default

        total_decisions = sum(int(r.get("decisions", 0) or 0) for r in all_vm_records)
        total_games = sum(int(r.get("games_completed", 0) or 0) for r in all_vm_records)
        max_cp_leak = max(int(r.get("cp_leak", 0) or 0) for r in all_vm_records)
        rl_batches = [str(r["rl_batch"]) for r in all_vm_records if r.get("rl_batch")]

        local_merged_batch = ""
        merge_meta: Optional[Dict[str, Any]] = None
        if self._enable_remote_staging and pulled_shards:
            merged_path = local_iter_dir / "batch.npz"
            prior_batches = [Path(p) for p in accum.get("wave_batches", []) if Path(p).is_file()]
            pulled_shards_sorted = sorted(pulled_shards, key=lambda p: str(p))
            merge_inputs = prior_batches + pulled_shards_sorted
            merge_meta = merge_and_validate_npz_shards(
                merge_inputs,
                merged_path,
                observed_cp_leak=max_cp_leak,
                max_decisions=self.config.max_decisions_per_update,
                merge_lock_path=self.config.claims_dir / "npz_merge.lock",
            )
            # Tier-2 cleanup: unlink constituent controller shard_*.npz after merged batch.npz validates
            cleanup_merged_controller_shards(merged_path, pulled_shards_sorted)
            local_merged_batch = str(merged_path)
            accum["wave_batches"] = [str(merged_path)]
            if merge_meta.get("decisions_capped_from") is not None or total_decisions <= 0:
                total_decisions = int(merge_meta["n_samples"])
        else:
            local_shards_extra = [
                Path(str(r["local_shard_path"]))
                for r in vm_records
                if r.get("local_shard_path")
            ]
            controller_iter_batch = local_iter_dir / "batch.npz"
            if local_shards_extra and controller_iter_batch.is_file():
                cleanup_merged_controller_shards(controller_iter_batch, local_shards_extra)

        # Accumulate across waves if below min_decisions_per_update; clear once threshold met
        if total_decisions >= int(self.config.min_decisions_per_update) or max_cp_leak > 0:
            self._batch_accum.pop(iteration, None)
        else:
            accum["wave"] = wave_idx + 1

        def _pool_batch_count(keys: Sequence[str]) -> Optional[int]:
            if not all_vm_records:
                return None
            total = 0
            for rec in all_vm_records:
                val = None
                for k_name in keys:
                    if rec.get(k_name) is not None:
                        val = rec.get(k_name)
                        break
                if val is None:
                    return None
                total += int(val or 0)
            return total

        def _batch_wr(group: str) -> Optional[float]:
            n = _pool_batch_count((f"{group}_n",))
            wins = _pool_batch_count((f"{group}_wins",))
            if n is not None and wins is not None:
                return wins / n if n else None
            return _weighted_mean(f"{group}_wr")

        dow_mean = _weighted_mean("dow_rate", 0.0)
        val_kl_mean = _weighted_mean("val_max_sub_kl", 0.0)
        batch_prince_arch_n = _pool_batch_count(("prince_archipelago_n",))
        batch_prince_arch_wr = _batch_wr("prince_archipelago") if (batch_prince_arch_n or 0) > 0 else None
        batch_target_prince_share = float((mix.difficulty_weights or {}).get("prince", 0.0) or 0.0)
        batch_require_prince_arch = bool(
            (batch_prince_arch_n is not None)
            and (batch_target_prince_share > 0.0 or int(self.baseline_prince_games or 0) > 0)
        )
        batch_arch_wr, batch_arch_n = resolve_pooled_archipelago_wr(
            prince_arch_n=batch_prince_arch_n,
            prince_arch_wr=batch_prince_arch_wr,
            all_arch_n=_pool_batch_count(("archipelago_n", "archipelago_games")),
            all_arch_wr=_batch_wr("archipelago"),
            require_prince_only=batch_require_prince_arch,
        )
        batch_signal_health = _pool_signal_health_telemetry(all_vm_records, merge_meta=merge_meta)
        return OnlineTelemetry(
            decisions=total_decisions,
            games_completed=total_games,
            cp_leak=max_cp_leak,
            dow_rate=float(dow_mean) if dow_mean is not None else 0.0,
            bankrupt_turns_delta=_weighted_mean("bankrupt_turns_delta", None),
            t100_cities=_weighted_mean("t100_cities", None),
            val_max_sub_kl=float(val_kl_mean) if val_kl_mean is not None else 0.0,
            cum_kl_from_pi0=_weighted_mean("cum_kl_from_pi0"),
            policy_entropy=_weighted_mean("policy_entropy"),
            prince_wr_drop_pp=_weighted_mean("prince_wr_drop_pp"),
            archipelago_wr_ratio=_weighted_mean("archipelago_wr_ratio"),
            rolling_t200_sci=_weighted_mean("rolling_t200_sci"),
            rolling_wr=_batch_wr("rolling"),
            prince_wr=_batch_wr("prince"),
            prince_games=_pool_batch_count(("prince_n", "prince_games")),
            king_wr=_batch_wr("king"),
            emperor_wr=_batch_wr("emperor"),
            deity_wr=_batch_wr("deity"),
            archipelago_wr=batch_arch_wr,
            archipelago_games=batch_arch_n,
            bankrupt_turns=_weighted_mean("bankrupt_turns"),
            extra={
                "rl_batches": rl_batches,
                "rl_batch": local_merged_batch or ",".join(rl_batches),
                "local_rl_batch": local_merged_batch,
                "merge_meta": merge_meta,
                "subsystem_row_share": batch_signal_health["subsystem_row_share"],
                "unit_orders_eligible_total": batch_signal_health["unit_orders_eligible_total"],
                "unit_orders_retained_total": batch_signal_health["unit_orders_retained_total"],
                "unit_orders_war_eligible": batch_signal_health["unit_orders_war_eligible"],
                "unit_orders_war_retained": batch_signal_health["unit_orders_war_retained"],
                "unit_orders_peace_eligible": batch_signal_health["unit_orders_peace_eligible"],
                "unit_orders_peace_retained": batch_signal_health["unit_orders_peace_retained"],
                "unit_order_retention_rate": batch_signal_health["unit_order_retention_rate"],
                "unit_order_war_retention_rate": batch_signal_health["unit_order_war_retention_rate"],
                "unit_order_peace_retention_rate": batch_signal_health["unit_order_peace_retention_rate"],
                "reward_component_means": batch_signal_health["reward_component_means"],
                "cap_loss_on_capture_turn_frac": batch_signal_health["cap_loss_on_capture_turn_frac"],
                "cap_loss_games": batch_signal_health["cap_loss_games"],
                "cap_loss_on_capture_turn_hits": batch_signal_health["cap_loss_on_capture_turn_hits"],
                "games_by_turn": batch_signal_health["games_by_turn"],
                "vgs_sample_fct1": vgs_pulled["path"],
                "vm_count": len(vm_records),
                "errors": errors,
                "mix_spec_json": mix_spec_json,
                "engine_profile": self.config.engine_profile,
            },
        )

    @staticmethod
    def _is_gpu_transport_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        return any(
            tok in msg
            for tok in (
                "connection timed out",
                "broken pipe",
                "connection refused",
                "connection reset",
                "mux_client",
                "rc=255",
                "kex_exchange_identification",
                "no route to host",
                "ssh_unreachable",
            )
        )

    def _clear_gpu_staging_caches(self, old_ip: str) -> None:
        if old_ip:
            self._gpu_python_exe.pop(old_ip, None)
            stale_keys = [k for k in self._staged_gpu_banks if k.startswith(f"{old_ip}:")]
            for k in stale_keys:
                self._staged_gpu_banks.pop(k, None)
        else:
            self._gpu_python_exe.clear()
            self._staged_gpu_banks.clear()

    def _default_train_step(
        self,
        iteration: int,
        init_cvfc: Path,
        anchor_cvfc: Path,
        out_cvfc: Path,
        telemetry: OnlineTelemetry,
        config: OnlineRLConfig,
    ) -> Tuple[Path, OnlineTelemetry]:
        if config.dry_run:
            out_cvfc.parent.mkdir(parents=True, exist_ok=True)
            content = (
                f"CVFC_DRYRUN lineage={config.lineage_id} iter={iteration} "
                f"init={init_cvfc.name} anchor={anchor_cvfc.name} "
                f"kl={config.target_kl} sub12={config.sub12_kl_mult} gamma={config.gamma}\n"
            ).encode("utf-8")
            tmp_path = out_cvfc.with_suffix(".cvfc.tmp")
            tmp_path.write_bytes(content)
            os.replace(str(tmp_path), str(out_cvfc))
            return out_cvfc, telemetry

        last_exc: Optional[Exception] = None
        gpu_step_t0 = time.monotonic()
        max_attempts = 3
        try:
            for attempt in range(1, max_attempts + 1):
                try:
                    return self._run_gpu_train_step_once(
                        iteration, init_cvfc, anchor_cvfc, out_cvfc, telemetry, config
                    )
                except Exception as exc:
                    last_exc = exc
                    if attempt < max_attempts and self._is_gpu_transport_error(exc) and self.fleet.active_gpu_vm is not None:
                        old_ip = str(self.fleet.active_gpu_vm.get("ip", "")).strip()
                        self._clear_gpu_staging_caches(old_ip)
                        rec_note = f"{config.lineage_id}:iter{iteration}"
                        if attempt >= 2:
                            try:
                                recovered = self.fleet.recover_preempted_gpu_vm(
                                    note=rec_note,
                                    prefer_fallback_burst=True,
                                )
                            except TypeError:
                                recovered = self.fleet.recover_preempted_gpu_vm(note=rec_note)
                        else:
                            recovered = self.fleet.recover_preempted_gpu_vm(note=rec_note)
                        print(
                            f"[fc_online_rl:{config.lineage_id}] Recovered GPU VM -> "
                            f"{recovered.get('name')} ({recovered.get('ip')}); retrying iter={iteration} train step (attempt {attempt + 1}/{max_attempts}).",
                            flush=True,
                        )
                        continue
                    raise
            raise last_exc or RuntimeError("GPU train step failed without exception details.")
        finally:
            # Pause per-worker streaming stall timers across GPU training + Spot preemption recovery
            # so a >900s GPU recovery never spuriously restarts all healthy CPU workers at once.
            gpu_elapsed = max(0.0, time.monotonic() - gpu_step_t0)
            if gpu_elapsed > 0.0:
                with self._stage_lock:
                    for vn in list(self._vm_last_usable_chunk_ts.keys()):
                        self._vm_last_usable_chunk_ts[vn] = float(self._vm_last_usable_chunk_ts[vn]) + gpu_elapsed

    def _run_gpu_train_step_once(
        self,
        iteration: int,
        init_cvfc: Path,
        anchor_cvfc: Path,
        out_cvfc: Path,
        telemetry: OnlineTelemetry,
        config: OnlineRLConfig,
    ) -> Tuple[Path, OnlineTelemetry]:
        if self.fleet.active_gpu_vm is None:
            raise RuntimeError("No active GPU VM claimed for live train step.")
        gpu_ip = str(self.fleet.active_gpu_vm.get("ip", "")).strip()
        gpu_name = str(self.fleet.active_gpu_vm.get("name", config.gpu_vm))
        if not gpu_ip:
            raise RuntimeError(f"Active GPU VM {gpu_name!r} has no IP address for SSH dispatch.")

        remote_iter_dir = Path(f"{config.remote_work_root}/{config.lineage_id}/train_iter_{iteration:04d}")
        remote_metrics = remote_iter_dir / "metrics.json"
        remote_out_cvfc = remote_iter_dir / out_cvfc.name
        local_iter_dir = self.work_dir / f"iter_{iteration:04d}"

        eff_init_cvfc = init_cvfc
        eff_anchor_cvfc = anchor_cvfc
        eff_frozen_ref_cvfc: Optional[Path] = (
            (self.frozen_ref_cvfc or self.init_cvfc) if config.anchor_mode == "dual_anchor" else None
        )
        rl_batch = str(
            telemetry.extra.get("rl_batch")
            or ",".join(telemetry.extra.get("rl_batches", []))
            or f"{config.remote_work_root}/{config.lineage_id}/iter_{iteration:04d}/batch.npz"
        )
        eff_preserve_bank: Optional[str] = config.preserve_bank or None
        eff_space_bank: Optional[str] = config.space_bank or None
        eff_pbrs_critic_pt: Optional[str] = config.pbrs_critic_pt or None
        eff_pbrs_critic_base: Optional[str] = config.pbrs_critic_base or None
        local_init_sidecar = critic_sidecar_path(init_cvfc)
        eff_init_critic_sidecar: Optional[Path] = local_init_sidecar if local_init_sidecar.is_file() else None
        eff_save_critic_sidecar: Path = critic_sidecar_path(remote_out_cvfc)
        uploaded_remote_batch: Optional[str] = None
        remote_iter_cleaned = False

        if self._enable_remote_staging:
            self._sync_gpu_code_once(gpu_ip, gpu_name)
            mk = self.transfer_cmd_fn(
                [*_ssh_base(gpu_ip), f"mkdir -p {shlex.quote(str(remote_iter_dir))}"],
                capture_output=True,
                text=True,
                timeout=SSH_TIMEOUT_SEC,
            )
            if mk.returncode != 0:
                raise RuntimeError(
                    f"Failed creating remote GPU train dir on {gpu_name}: {(mk.stderr or mk.stdout)[:200]}"
                )
            local_batch_str = str(telemetry.extra.get("local_rl_batch") or rl_batch)
            if local_batch_str and Path(local_batch_str).is_file():
                remote_batch = str(remote_iter_dir / "batch.npz")
                _batch_bytes = Path(local_batch_str).stat().st_size
                # Scale upload timeout with batch size (~8 MB/s conservative floor + 180s margin)
                # so large 5-10 GB varlen batches never hit a fixed 300s SCP timeout over cross-region links.
                _batch_scp_timeout = max(SCP_TIMEOUT_SEC, int(_batch_bytes / (8 * 1024 * 1024)) + 180)
                _scp_to_vm(
                    Path(local_batch_str),
                    gpu_ip,
                    remote_batch,
                    run_cmd_fn=self.transfer_cmd_fn,
                    timeout=_batch_scp_timeout,
                )
                rl_batch = remote_batch
                uploaded_remote_batch = remote_batch

            remote_init = remote_iter_dir / f"init_{init_cvfc.name}"
            _scp_to_vm(
                init_cvfc,
                gpu_ip,
                str(remote_init),
                run_cmd_fn=self.transfer_cmd_fn,
                timeout=SCP_TIMEOUT_SEC,
            )
            eff_init_cvfc = remote_init

            if local_init_sidecar.is_file():
                remote_init_sidecar = critic_sidecar_path(remote_init)
                _scp_to_vm(
                    local_init_sidecar,
                    gpu_ip,
                    str(remote_init_sidecar),
                    run_cmd_fn=self.transfer_cmd_fn,
                    timeout=SCP_TIMEOUT_SEC,
                )
                eff_init_critic_sidecar = remote_init_sidecar
            else:
                eff_init_critic_sidecar = None

            if anchor_cvfc.resolve() == init_cvfc.resolve():
                eff_anchor_cvfc = remote_init
            else:
                remote_anchor = remote_iter_dir / f"anchor_{anchor_cvfc.name}"
                _scp_to_vm(
                    anchor_cvfc,
                    gpu_ip,
                    str(remote_anchor),
                    run_cmd_fn=self.transfer_cmd_fn,
                    timeout=SCP_TIMEOUT_SEC,
                )
                eff_anchor_cvfc = remote_anchor

            if config.preserve_bank:
                eff_preserve_bank = self._stage_gpu_bank_once(gpu_ip, "preserve", config.preserve_bank)
            if config.space_bank:
                eff_space_bank = self._stage_gpu_bank_once(gpu_ip, "space", config.space_bank)
            if config.pbrs_critic_pt and float(config.pbrs_coef) > 0.0:
                eff_pbrs_critic_pt = self._stage_gpu_bank_once(gpu_ip, "pbrs_critic", config.pbrs_critic_pt)
                if config.pbrs_critic_base:
                    eff_pbrs_critic_base = self._stage_gpu_bank_once(gpu_ip, "pbrs_base", config.pbrs_critic_base)
            if config.anchor_mode == "dual_anchor":
                eff_frozen_ref_cvfc = self._stage_gpu_frozen_ref_once(
                    gpu_ip, self.frozen_ref_cvfc or self.init_cvfc
                )

        gpu_py = self._resolve_gpu_python_once(gpu_ip, gpu_name) if self._enable_remote_staging else "python3"
        if config.trainer_backend == "fast_single_process":
            train_argv = build_fast_gpu_triage_command(
                init_cvfc=eff_init_cvfc,
                anchor_cvfc=eff_anchor_cvfc,
                rl_batch=rl_batch,
                out_dir=remote_iter_dir,
                sub12_kl_mult=config.sub12_kl_mult,
                preserve_bank=eff_preserve_bank,
                space_bank=eff_space_bank,
                python_exe=gpu_py,
                script_path=f"{config.remote_repo_dir}/scripts/fc_gpu_batch_triage.py",
            )
        else:
            train_argv = build_gpu_learner_command(
                init_cvfc=eff_init_cvfc,
                anchor_cvfc=eff_anchor_cvfc,
                rl_batch=rl_batch,
                out_cvfc=remote_out_cvfc,
                metrics_json=remote_metrics,
                anchor_mode=config.anchor_mode,
                frozen_ref_cvfc=eff_frozen_ref_cvfc,
                dual_anchor_sub12_coef=config.dual_anchor_sub12_coef,
                dual_anchor_sub1_peace_coef=config.dual_anchor_sub1_peace_coef,
                plan_pg_coef=config.plan_pg_coef,
                plan_pg_ent_coef=config.plan_pg_ent_coef,
                plan_commit_interval=config.plan_commit_interval,
                plan_aux_coef=config.plan_aux_coef,
                cap_risk_aux_coef=config.cap_risk_aux_coef,
                target_kl=config.target_kl,
                sub12_kl_mult=config.sub12_kl_mult,
                threat_kl_peace_mult=config.threat_kl_peace_mult,
                ema_kl_coef=config.ema_kl_coef,
                val_frac=config.val_frac,
                gamma=config.gamma,
                gae_lambda=config.gae_lambda,
                lr=config.lr,
                ent_coef=config.ent_coef,
                vf_coef=config.vf_coef,
                crn_grpo_weight=config.crn_grpo_weight,
                clip_eps=config.clip_eps,
                clip_eps_high=config.clip_eps_high,
                dr_grpo=config.dr_grpo,
                dynamic_sampling_min_std=config.dynamic_sampling_min_std,
                pbrs_critic_pt=eff_pbrs_critic_pt,
                pbrs_critic_base=eff_pbrs_critic_base,
                pbrs_coef=config.pbrs_coef,
                pbrs_clip=config.pbrs_clip,
                pbrs_cap50_lambda=config.pbrs_cap50_lambda,
                pbrs_cap20_lambda=config.pbrs_cap20_lambda,
                epochs=config.epochs,
                loss=config.loss,
                max_sub_kl_stop=config.max_sub_kl_stop,
                mode=config.mode,
                preserve_bank=eff_preserve_bank,
                space_bank=eff_space_bank,
                space_coef=config.space_coef,
                init_critic_sidecar=eff_init_critic_sidecar,
                save_critic_sidecar=eff_save_critic_sidecar,
                v_win_min=config.v_win_min,
                v_win_max=config.v_win_max,
                bptt_len=config.bptt_len,
                bptt_burn_in=config.bptt_burn_in,
                minibatch_size=config.minibatch_size,
                python_exe=gpu_py,
                script_path=f"{config.remote_repo_dir}/scripts/fc_real_bnw_rl.py",
            )

        env_vars = build_learner_env(
            sub12_kl_mult=config.sub12_kl_mult,
            gamma=config.gamma,
            target_kl=config.target_kl,
            lineage_id=config.lineage_id,
            iteration=iteration,
        )
        prof_env = ENGINE_PROFILES.get(str(config.engine_profile or "").strip().lower(), {}).get("env", {})
        for _pk in ("CIV5_FC_V24_PLAN_PERSIST", "CIV5_FC_V24_PLAN_EMA", "CIV5_FC_V24_PLAN_INTERVAL"):
            if _pk in prof_env:
                env_vars[_pk] = str(prof_env[_pk])
        rr = config.remote_repo_dir.rstrip("/")
        env_vars["PYTHONPATH"] = f"{rr}/src:{rr}/scripts"
        env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in env_vars.items())
        remote_cmd = (
            f"mkdir -p {shlex.quote(str(remote_iter_dir))} && "
            f"{env_prefix} " + " ".join(shlex.quote(arg) for arg in train_argv)
        )
        ssh_cmd = [*_ssh_base(gpu_ip), remote_cmd]
        gpu_mt = str((self.fleet.active_gpu_vm or {}).get("machine_type") or "")
        train_timeout_sec = resolve_gpu_train_timeout_sec(
            gpu_name,
            bptt_len=int(config.bptt_len or 1),
            machine_type=gpu_mt,
        )
        try:
            try:
                proc = self.run_cmd_fn(
                    ssh_cmd,
                    capture_output=True,
                    text=True,
                    timeout=train_timeout_sec,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"GPU train step timed out on {gpu_name} after {train_timeout_sec:.0f}s"
                ) from exc

            if proc.returncode != 0:
                err_tail = (proc.stderr or proc.stdout or "").strip()[-2000:]
                raise RuntimeError(
                    f"GPU train step failed on {gpu_name} (rc={proc.returncode}): {err_tail}"
                )

            stdout_parsed = _parse_last_json_object(proc.stdout)
            raw_metrics_file: Dict[str, Any] = {}
            produced = out_cvfc

            if config.trainer_backend == "fast_single_process":
                remote_lb = str(
                    stdout_parsed.get("leaderboard_path") or (remote_iter_dir / "triage_leaderboard.json")
                )
                local_lb = local_iter_dir / "triage_leaderboard.json"
                if self._enable_remote_staging:
                    _scp_from_vm(
                        gpu_ip,
                        remote_lb,
                        local_lb,
                        run_cmd_fn=self.transfer_cmd_fn,
                        timeout=SCP_TIMEOUT_SEC,
                    )
                if local_lb.is_file():
                    try:
                        raw_metrics_file = json.loads(local_lb.read_text(encoding="utf-8"))
                    except Exception:
                        raw_metrics_file = {}
                parsed = parse_fast_triage_metrics(raw_metrics_file, stdout_data=stdout_parsed)
                remote_survivor = str(parsed.get("out_cvfc") or "").strip()
                if self._enable_remote_staging:
                    if remote_survivor:
                        _scp_from_vm(
                            gpu_ip,
                            remote_survivor,
                            out_cvfc,
                            run_cmd_fn=self.transfer_cmd_fn,
                            timeout=SCP_TIMEOUT_SEC,
                        )
                        produced = out_cvfc
                    else:
                        # All triage variants failed gates; signal rollback via kill-switch cleanly
                        produced = init_cvfc
                        parsed["val_max_sub_kl"] = max(
                            float(parsed.get("val_max_sub_kl", 0.0) or 0.0),
                            float(self.thresholds.max_val_sub_kl) + 0.01,
                        )
                    remote_iter_cleaned = bool(
                        cleanup_remote_path(gpu_ip, str(remote_iter_dir), run_cmd_fn=self.transfer_cmd_fn)
                    )
                else:
                    produced = Path(remote_survivor) if remote_survivor else out_cvfc
            else:
                local_metrics = local_iter_dir / "metrics.json"
                if self._enable_remote_staging:
                    _scp_from_vm(
                        gpu_ip,
                        str(remote_metrics),
                        local_metrics,
                        run_cmd_fn=self.transfer_cmd_fn,
                        timeout=SCP_TIMEOUT_SEC,
                    )
                if local_metrics.is_file():
                    try:
                        raw_metrics_file = json.loads(local_metrics.read_text(encoding="utf-8"))
                    except Exception:
                        raw_metrics_file = {}
                parsed = parse_real_bnw_rl_metrics(raw_metrics_file, fallback_stdout=stdout_parsed)
                remote_produced = str(parsed.get("out_cvfc") or remote_out_cvfc)
                if parsed["replay_quarantined"]:
                    # No candidate or sidecar exists. Retain the local batch for diagnosis.
                    extra = dict(telemetry.extra, train_backend=config.trainer_backend,
                                 gpu_vm=gpu_name, train_metrics=parsed)
                    return init_cvfc, dataclasses.replace(telemetry, extra=extra)
                if self._enable_remote_staging:
                    _scp_from_vm(
                        gpu_ip,
                        remote_produced,
                        out_cvfc,
                        run_cmd_fn=self.transfer_cmd_fn,
                        timeout=SCP_TIMEOUT_SEC,
                    )
                    produced = out_cvfc
                    explicit_remote_sidecar = str(
                        raw_metrics_file.get("out_critic_sidecar")
                        or parsed.get("out_critic_sidecar")
                        or ""
                    ).strip()
                    remote_out_sidecar = explicit_remote_sidecar or str(critic_sidecar_path(remote_produced))
                    local_out_sidecar = critic_sidecar_path(out_cvfc)
                    sidecar_pulled_ok = False
                    if remote_out_sidecar:
                        try:
                            _scp_from_vm(
                                gpu_ip,
                                remote_out_sidecar,
                                local_out_sidecar,
                                run_cmd_fn=self.transfer_cmd_fn,
                                timeout=SCP_TIMEOUT_SEC,
                            )
                            sidecar_pulled_ok = (
                                local_out_sidecar.is_file() and local_out_sidecar.stat().st_size > 0
                            )
                        except Exception as exc:
                            print(
                                f"[fc_online_rl] WARN: critic sidecar pull failed ({remote_out_sidecar}): "
                                f"{type(exc).__name__}: {exc}",
                                flush=True,
                            )
                            sidecar_pulled_ok = False
                    sidecar_receipt_ok = (not explicit_remote_sidecar) or sidecar_pulled_ok
                    if out_cvfc.is_file() and out_cvfc.stat().st_size > 0 and sidecar_receipt_ok:
                        remote_iter_cleaned = bool(
                            cleanup_remote_path(gpu_ip, str(remote_iter_dir), run_cmd_fn=self.transfer_cmd_fn)
                        )
                    elif explicit_remote_sidecar and not sidecar_pulled_ok:
                        print(
                            f"[fc_online_rl] WARN: preserving remote {remote_iter_dir} because critic sidecar "
                            f"SCP receipt was not verified at {local_out_sidecar}",
                            flush=True,
                        )
                else:
                    produced = Path(str(parsed.get("out_cvfc") or out_cvfc))
        finally:
            if self._enable_remote_staging and uploaded_remote_batch and not remote_iter_cleaned:
                cleanup_remote_path(gpu_ip, uploaded_remote_batch, run_cmd_fn=self.transfer_cmd_fn)

        remote_gpu_batches: List[str] = []
        if not remote_iter_cleaned:
            remote_gpu_batches.append(str(remote_iter_dir / "batch.npz"))
            for tok in rl_batch.split(","):
                t = tok.strip()
                if t and t not in remote_gpu_batches:
                    remote_gpu_batches.append(t)
        post_train_cleanup = cleanup_post_train_batches(
            produced,
            gpu_ip=(None if remote_iter_cleaned else gpu_ip),
            remote_gpu_batch_paths=(remote_gpu_batches if remote_gpu_batches else None),
            controller_batch_path=self.work_dir / f"iter_{iteration:04d}" / "batch.npz",
            controller_work_dir=self.work_dir,
            keep_last_batches=config.keep_last_batches,
            run_cmd_fn=(self.transfer_cmd_fn if self._enable_remote_staging else self.run_cmd_fn),
        )

        updated_fields: Dict[str, Any] = {}
        for k in (
            "val_max_sub_kl",
            "cum_kl_from_pi0",
            "policy_entropy",
            "val_loss",
            "prince_wr_drop_pp",
            "archipelago_wr_ratio",
        ):
            if k in parsed and parsed[k] is not None:
                updated_fields[k] = float(parsed[k])
        merged_extra = dict(telemetry.extra)
        merged_extra["train_backend"] = config.trainer_backend
        merged_extra["gpu_vm"] = gpu_name
        merged_extra["train_metrics"] = parsed
        merged_extra["post_train_cleanup"] = post_train_cleanup
        if raw_metrics_file:
            merged_extra["train_metrics_raw_keys"] = sorted(raw_metrics_file.keys())
        updated_fields["extra"] = merged_extra
        post_tel = dataclasses.replace(telemetry, **updated_fields)
        return produced, post_tel

    def _default_frontier_vgs(
        self,
        iteration: int,
        frontier_cvfc: Path,
        config: OnlineRLConfig,
    ) -> Dict[str, Any]:
        out_json = self.work_dir / "vgs" / f"vgs_iter_{iteration:04d}.json"
        traj_path = self.work_dir / "vgs" / f"frontier_iter_{iteration:04d}.fct1.gz"
        if not traj_path.is_file():
            # Fallback to any available `.fct1.gz` collected in this iteration or prior VGS dir
            search_dirs = [self.work_dir / f"iter_{iteration:04d}", self.work_dir / "vgs"]
            for sdir in search_dirs:
                if sdir.is_dir():
                    cands = sorted(sdir.glob("*.fct1.gz"), key=lambda p: p.stat().st_mtime, reverse=True)
                    if cands:
                        traj_path = cands[0]
                        break
        cmd = build_frontier_vgs_command(
            frontier_cvfc,
            trajectory_input=traj_path,
            out_json=out_json,
            allow_frozen_arm_d=(self.accepted_steps == 0),
        )
        rec: Dict[str, Any] = {
            "iteration": iteration,
            "frontier_cvfc": str(frontier_cvfc),
            "trajectory_input": str(traj_path),
            "command": cmd,
            "out_json": str(out_json),
            "dry_run": config.dry_run,
            "ts": utc_now_iso(),
        }
        if config.dry_run:
            rec["ok"] = True
            return rec

        if self._enable_remote_staging and not traj_path.is_file():
            rec["ok"] = True
            rec["skipped"] = True
            rec["returncode"] = 0
            rec["skip_reason"] = "no_fct1_trajectory_available"
            return rec

        out_json.parent.mkdir(parents=True, exist_ok=True)
        try:
            proc = self.run_cmd_fn(
                cmd,
                capture_output=True,
                text=True,
                timeout=VGS_TIMEOUT_SEC,
            )
            rec["returncode"] = int(proc.returncode)
            rec["ok"] = proc.returncode == 0
            rec["stdout_tail"] = (proc.stdout or "")[-300:]
            rec["stderr_tail"] = (proc.stderr or "")[-300:]
            if out_json.is_file():
                try:
                    rec["result"] = json.loads(out_json.read_text(encoding="utf-8"))
                except Exception:
                    pass
        except subprocess.TimeoutExpired:
            rec["returncode"] = -1
            rec["ok"] = False
            rec["error"] = f"vgs_timeout({VGS_TIMEOUT_SEC:.0f}s)"
        except Exception as exc:
            rec["returncode"] = -1
            rec["ok"] = False
            rec["error"] = f"vgs_error({type(exc).__name__}: {exc})"
        return rec

    def _check_live_batch_signal_health(
        self,
        iteration: int,
        collected_tel: OnlineTelemetry,
    ) -> Dict[str, Any]:
        """Run automatic live per-batch Signal-Health Guard via `fc_learning_integrity_gate`."""
        try:
            import fc_learning_integrity_gate as _lig  # type: ignore
        except ImportError:
            scripts_dir = str(Path(__file__).resolve().parent)
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
            import fc_learning_integrity_gate as _lig  # type: ignore

        eff_u_keep, _ = resolve_keep_probs(
            self.config.engine_profile,
            self.config.unit_keep_prob,
            self.config.micro_keep_prob,
        )
        prof_l = str(self.config.engine_profile or "").strip().lower()
        is_r6 = (
            prof_l in ("v26_space_conv_r6", "v26_space_conv_r6_v18", "v26_plan_macro_r6")
            or build_engine_actor_env(self.config.engine_profile).get("CIV5_FC_REWARD_V6_EVENT") == "1"
        )
        extra = dict(collected_tel.extra) if isinstance(collected_tel.extra, Mapping) else {}
        batch_summary: Dict[str, Any] = {
            **collected_tel.to_dict(),
            **extra,
            "engine_profile": self.config.engine_profile,
            "iteration": int(iteration),
        }
        health = _lig.check_batch_preflight_health(
            batch_summary,
            min_unit_order_share=(0.15 if eff_u_keep >= 0.5 else 0.0),
            min_unit_order_war_retention=(0.99 if (is_r6 or eff_u_keep >= 0.5) else 0.0),
            min_cap_loss_on_capture_turn_frac=(1.0 if is_r6 else None),
            require_present=False,
        )
        health["engine_profile"] = self.config.engine_profile
        health["unit_keep_prob"] = float(eff_u_keep)
        health["is_r6"] = bool(is_r6)
        return health

    def _quarantine_iteration(
        self, next_iter: int, collected_tel: OnlineTelemetry, sig_health: Mapping[str, Any],
    ) -> Dict[str, Any]:
        reasons_list = [str(r) for r in (sig_health.get("reasons") or [])]
        reasons_str = "; ".join(reasons_list) or "unknown_signal_health_violation"
        q_msg = (
            f"[online_rl] QUARANTINED by live Signal-Health Guard "
            f"(lineage={self.config.lineage_id}, iter={next_iter}, "
            f"profile={self.config.engine_profile}): {reasons_str}"
        )
        print(q_msg, file=sys.stderr, flush=True)
        self.status = "QUARANTINED_SIGNAL_HEALTH"
        self.halt_reason = f"signal_health_quarantine({reasons_str})"
        quarantine_event: Dict[str, Any] = {
            "event": "[online_rl] QUARANTINED by live Signal-Health Guard",
            "message": q_msg,
            "lineage_id": self.config.lineage_id,
            "iteration": next_iter,
            "status": self.status,
            "decision": "quarantined",
            "quarantined": True,
            "halt_reason": self.halt_reason,
            "engine_profile": self.config.engine_profile,
            "signal_health_guard": sig_health,
            "telemetry": collected_tel.to_dict(),
            "ts": utc_now_iso(),
        }
        self.signal_health_quarantine = {
            "event": quarantine_event["event"],
            "message": q_msg,
            "iteration": next_iter,
            "reasons": reasons_list,
            "metrics": dict(sig_health.get("metrics") or {}),
            "ts": quarantine_event["ts"],
        }
        self._log_escalation_alert(
            "QUARANTINED_SIGNAL_HEALTH",
            q_msg,
            details={
                "iteration": next_iter,
                "engine_profile": self.config.engine_profile,
                "reasons": reasons_list,
                "metrics": dict(sig_health.get("metrics") or {}),
            },
        )
        self.history.append(quarantine_event)
        append_jsonl(self.iterations_log_path, quarantine_event)
        append_jsonl(self.telemetry_log_path, quarantine_event)
        self.save_manifest_atomic()
        return quarantine_event

    def run_single_iteration(self) -> Dict[str, Any]:
        """Execute one complete moving-anchor online RL iteration (collect -> train -> kill-switch -> VGS/outer-gate)."""
        next_iter = self.iteration + 1
        step_init_cvfc = self.current_cvfc
        step_anchor_cvfc = self.anchor_cvfc
        cand_cvfc = self.checkpoints_dir / f"pi_{next_iter:04d}.cvfc"
        mix_before = self.curriculum.current_mix()

        # 1. Collect actor telemetry / decisions from persistent workers
        collector = self.collect_batch_fn or self._default_collect_batch
        collected_tel = collector(next_iter, step_init_cvfc, mix_before)
        # P0 #4: Fatal cp_leak invariant checked BEFORE decision-count wait so a leak can NEVER loop forever
        if int(collected_tel.cp_leak or 0) > 0 and (
            collected_tel.decisions < self.config.min_decisions_per_update or not self.config.dry_run
        ):
            self._raise_fatal_cp_leak(
                cp_leak=int(collected_tel.cp_leak),
                source="run_single_iteration_telemetry",
                iteration=next_iter,
                chunk_meta=collected_tel.to_dict(),
            )
        extra_m = collected_tel.extra if isinstance(collected_tel.extra, Mapping) else {}
        if self.status == "HALTED_STREAM_STALL" or bool(extra_m.get("fleet_stream_stalled")):
            if self.status != "HALTED_STREAM_STALL":
                self.status = "HALTED_STREAM_STALL"
            if not self.halt_reason:
                self.halt_reason = "fleet_stream_stall_no_usable_decisions"
            return {
                "iteration": next_iter,
                "status": "HALTED_STREAM_STALL",
                "stream_stalled": True,
                "halt_reason": self.halt_reason,
                "decisions": collected_tel.decisions,
                "min_decisions_per_update": self.config.min_decisions_per_update,
            }
        if collected_tel.decisions < self.config.min_decisions_per_update:
            bp_map = extra_m.get("staging_backpressure") if isinstance(extra_m.get("staging_backpressure"), Mapping) else {}
            is_bp = bool(
                int(bp_map.get("staging_byte_cap_hits", 0) or 0) > 0
                or int(bp_map.get("free_disk_floor_hits", 0) or 0) > 0
            )
            return {
                "iteration": next_iter,
                "status": "waiting_for_decisions",
                "backpressured": is_bp,
                "decisions": collected_tel.decisions,
                "min_decisions_per_update": self.config.min_decisions_per_update,
            }
        self._fleet_last_usable_decision_ts = float(self.clock_fn())

        # 1b. Automatic Live Per-Batch Signal-Health Guard BEFORE burning GPU train compute
        if not self.config.dry_run:
            sig_health = self._check_live_batch_signal_health(next_iter, collected_tel)
            if not sig_health.get("ok", True):
                return self._quarantine_iteration(next_iter, collected_tel, sig_health)

        # 2. Run moving-anchor learner step on GPU (anchor = pi_{k-1})
        trainer = self.train_step_fn or self._default_train_step
        shared_gpu_node = self._shared_gpu_node if self.config.shared_gpu_queue else None
        if shared_gpu_node is not None:
            self._accrue_session_spend()
            self.fleet.acquire_shared_gpu(
                shared_gpu_node,
                poll_sec=self.config.shared_gpu_poll_sec,
                timeout_sec=self.config.shared_gpu_wait_timeout_sec,
                stop_event=self.stop_event,
                sleep_fn=self.sleep_fn,
                note=f"{self.config.lineage_id}:{self.config.mode}:iter{next_iter}",
            )
            try:
                produced_cvfc, post_tel = trainer(
                    next_iter,
                    step_init_cvfc,
                    step_anchor_cvfc,
                    cand_cvfc,
                    collected_tel,
                    self.config,
                )
            finally:
                self._accrue_session_spend()
                self.fleet.release_shared_gpu(shared_gpu_node)
        else:
            produced_cvfc, post_tel = trainer(
                next_iter,
                step_init_cvfc,
                step_anchor_cvfc,
                cand_cvfc,
                collected_tel,
                self.config,
            )

        # Apply the same P0 check before changing any checkpoint pointer or accepted count.
        from fc_referee_audit import ppo_step0_mismatch

        # Dry-run simulations can have no learner. Any supplied metrics must pass.
        extra = post_tel.extra if isinstance(post_tel.extra, Mapping) else {}
        metrics = extra.get("train_metrics")
        if not isinstance(metrics, Mapping):
            metrics = {}
        if (not self.config.dry_run or "train_metrics" in extra) and (
            metrics.get("replay_quarantined") or ppo_step0_mismatch(metrics)
        ):
            return self._quarantine_iteration(next_iter, post_tel, {
                "ok": False, "reasons": ["PPO_STEP0_MISMATCH"], "metrics": metrics,
            })

        # Capture initial pi_0 baselines on iter 1 (collected under step_init_cvfc=pi_0) if still unset
        if self.baseline_bankrupt_turns is None and _coerce_finite_float(post_tel.bankrupt_turns) is not None:
            self.baseline_bankrupt_turns = float(post_tel.bankrupt_turns)  # type: ignore[arg-type]
        if self.baseline_t100_cities is None and _coerce_finite_float(post_tel.t100_cities) is not None:
            self.baseline_t100_cities = float(post_tel.t100_cities)  # type: ignore[arg-type]
        self.baseline_prince_wr, self.baseline_prince_games = _maybe_latch_wr_baseline(
            self.baseline_prince_wr,
            self.baseline_prince_games,
            post_tel.prince_wr,
            post_tel.prince_games,
            min_games=self.thresholds.min_baseline_wr_games,
        )
        self.baseline_archipelago_wr, self.baseline_archipelago_games = _maybe_latch_wr_baseline(
            self.baseline_archipelago_wr,
            self.baseline_archipelago_games,
            post_tel.archipelago_wr,
            post_tel.archipelago_games,
            min_games=self.thresholds.min_baseline_wr_games,
        )

        # 3. Evaluate hard inner kill-switches + guard against silent epoch-0 no-op rollbacks
        # In --actor-mode stream, NEVER blindly skip rollout regression checks on `consecutive_rollbacks > 0`
        # (which previously allowed `bkr 89.4 [rollback] -> 91.2 [bypass & advance]`!). ONLY skip rollout
        # regression checks when:
        #   (a) ALL chunks in this batch are still from baseline pi_0 (`max(seen_iters) == 0` while `ref_pi > 0`), OR
        #   (b) The prior rollback actually reverted to `prev_cvfc`, ALL chunks in this batch are strictly from
        #       that already-reverted pre-regression checkpoint (`max(seen_iters) < reverted_from_policy_iter`),
        #       AND rollout telemetry is NOT worse than the prior rollback.
        stream_only_baseline_pi0_chunks = False
        stream_reverted_pre_regression_ok = False
        if self.config.actor_mode == "stream":
            sf_map = None
            if isinstance(post_tel.extra, Mapping) and isinstance(post_tel.extra.get("stream_freshness"), Mapping):
                sf_map = post_tel.extra.get("stream_freshness")
            elif isinstance(collected_tel.extra, Mapping) and isinstance(
                collected_tel.extra.get("stream_freshness"), Mapping
            ):
                sf_map = collected_tel.extra.get("stream_freshness")
            seen_iters: List[int] = []
            ref_pi = 0
            if isinstance(sf_map, Mapping):
                ref_pi = int(sf_map.get("ref_policy_iter", 0) or 0)
                pi_hist = sf_map.get("policy_iter_hist")
                if isinstance(pi_hist, Mapping) and pi_hist:
                    seen_iters = [int(k) for k, v in pi_hist.items() if int(v or 0) > 0]
                if ref_pi > 0 and seen_iters and max(seen_iters) == 0:
                    stream_only_baseline_pi0_chunks = True
            if (
                self.consecutive_rollbacks > 0
                and isinstance(self.last_rollback_info, Mapping)
                and bool(self.last_rollback_info.get("reverted_to_prev"))
                and seen_iters
            ):
                reverted_from_pi = int(self.last_rollback_info.get("reverted_from_policy_iter", -1))
                if reverted_from_pi > 0 and max(seen_iters) < reverted_from_pi:
                    # Verify rollout telemetry is strictly NOT worse than the prior rollback
                    worse = False
                    for mk, higher_is_worse in (
                        ("bankrupt_turns", True),
                        ("dow_rate", True),
                        ("t100_cities", False),
                        ("prince_wr", False),
                        ("archipelago_wr", False),
                    ):
                        prev_v = _coerce_finite_float(self.last_rollback_info.get(mk))
                        cur_v = _coerce_finite_float(getattr(post_tel, mk, None))
                        if prev_v is not None and cur_v is not None:
                            if higher_is_worse and cur_v > prev_v + 1e-6:
                                worse = True
                                break
                            if (not higher_is_worse) and cur_v < prev_v - 1e-6:
                                worse = True
                                break
                    if not worse:
                        stream_reverted_pre_regression_ok = True
        ks = evaluate_inner_kill_switch(
            post_tel,
            thresholds=self.thresholds,
            baseline_bankrupt_turns=self.baseline_bankrupt_turns,
            baseline_t100_cities=self.baseline_t100_cities,
            baseline_prince_wr=self.baseline_prince_wr,
            baseline_archipelago_wr=self.baseline_archipelago_wr,
            baseline_prince_games=self.baseline_prince_games,
            baseline_archipelago_games=self.baseline_archipelago_games,
            iteration=next_iter,
            skip_rollout_regression_checks=(
                self.config.actor_mode == "stream"
                and (stream_only_baseline_pi0_chunks or stream_reverted_pre_regression_ok)
            ),
        )
        # Stamp resolved baselines and computed deltas onto post_tel so manifest history never logs null baselines
        tel_updates: Dict[str, Any] = {}
        if self.baseline_bankrupt_turns is not None and post_tel.baseline_bankrupt_turns is None:
            tel_updates["baseline_bankrupt_turns"] = float(self.baseline_bankrupt_turns)
        if post_tel.bankrupt_turns_delta is None and "bankrupt_turns_delta" in ks.metrics:
            tel_updates["bankrupt_turns_delta"] = float(ks.metrics["bankrupt_turns_delta"])
        if self.baseline_t100_cities is not None and post_tel.baseline_t100_cities is None:
            tel_updates["baseline_t100_cities"] = float(self.baseline_t100_cities)
        if post_tel.t100_cities_delta is None and "t100_cities_delta" in ks.metrics:
            tel_updates["t100_cities_delta"] = float(ks.metrics["t100_cities_delta"])
        if self.baseline_prince_wr is not None and post_tel.baseline_prince_wr is None:
            tel_updates["baseline_prince_wr"] = float(self.baseline_prince_wr)
        if self.baseline_prince_games is not None and post_tel.baseline_prince_games is None:
            tel_updates["baseline_prince_games"] = int(self.baseline_prince_games)
        if post_tel.prince_wr_drop_pp is None and "prince_wr_drop_pp" in ks.metrics:
            tel_updates["prince_wr_drop_pp"] = float(ks.metrics["prince_wr_drop_pp"])
        if self.baseline_archipelago_wr is not None and post_tel.baseline_archipelago_wr is None:
            tel_updates["baseline_archipelago_wr"] = float(self.baseline_archipelago_wr)
        if self.baseline_archipelago_games is not None and post_tel.baseline_archipelago_games is None:
            tel_updates["baseline_archipelago_games"] = int(self.baseline_archipelago_games)
        if post_tel.archipelago_wr_ratio is None and "archipelago_wr_ratio" in ks.metrics:
            tel_updates["archipelago_wr_ratio"] = float(ks.metrics["archipelago_wr_ratio"])
        if tel_updates:
            post_tel = dataclasses.replace(post_tel, **tel_updates)
        noop_reasons: List[str] = []
        train_metrics_map = post_tel.extra.get("train_metrics") if isinstance(post_tel.extra, Mapping) else None
        if isinstance(train_metrics_map, Mapping) and train_metrics_map.get("rolled_back_to_epoch") == 0:
            noop_reasons.append("trainer_rolled_back_to_epoch_0")
        elif (
            not self.config.dry_run
            and isinstance(produced_cvfc, Path)
            and produced_cvfc.is_file()
            and step_init_cvfc.is_file()
            and produced_cvfc.resolve() != step_init_cvfc.resolve()
            and produced_cvfc.stat().st_size > 1024
            and sha256_file_full(produced_cvfc) == sha256_file_full(step_init_cvfc)
        ):
            noop_reasons.append("noop_identical_checkpoint_sha256")
        if noop_reasons:
            ks = KillSwitchResult(
                tripped=True,
                action="rollback",
                reasons=tuple(list(ks.reasons) + noop_reasons),
                metrics=dict(ks.metrics),
            )

        self.iteration = next_iter
        rolled_back = ks.tripped
        circuit_breaker_tripped = False

        if rolled_back:
            # Instant 1-step rollback: in --actor-mode stream on a rollout-regression rollback,
            # actually revert current_cvfc & anchor_cvfc to self.prev_cvfc (and push hot-reload to actors!)
            # instead of leaving the regressed step_init_cvfc live!
            self.rollbacks += 1
            self.consecutive_rollbacks += 1
            _rollout_reg_prefixes = (
                "dow_rate(",
                "bankrupt_turns_delta(",
                "t100_cities(",
                "t100_cities_delta(",
                "missing_t100_cities",
                "prince_wr_drop_pp(",
                "archipelago_wr_ratio(",
            )
            is_rollout_regression = any(
                str(r).startswith(_rollout_reg_prefixes) for r in ks.reasons
            )
            reverted_to_prev = False
            reverted_from_pi = int(self.accepted_steps)
            if (
                self.config.actor_mode == "stream"
                and is_rollout_regression
                and self.prev_cvfc is not None
                and self.prev_cvfc.is_file()
                and self.prev_cvfc.resolve() != step_init_cvfc.resolve()
            ):
                rejected_cvfc = step_init_cvfc
                rejected_sha = sha256_file_full(rejected_cvfc) if rejected_cvfc.is_file() else ""
                # Revert the same accepted step's frozen anchor and reset cadence,
                # including when a controller restart intervened.
                if self.prev_ref_state is not None:
                    ref = self.prev_ref_state["frozen_ref_cvfc"]
                    self.frozen_ref_cvfc = Path(ref) if ref else None
                    self.ref_resets_count = self.prev_ref_state["ref_resets_count"]
                    self.last_ref_reset_step = self.prev_ref_state["last_ref_reset_step"]
                    self.prev_ref_state = None
                elif self.last_ref_reset_step == self.accepted_steps and self.accepted_steps > 0:
                    # Legacy manifests lack the snapshot. Never retain the rejected reference.
                    self.frozen_ref_cvfc = Path(self.config.frozen_ref_cvfc or self.init_cvfc)
                    self.ref_resets_count = 0
                    self.last_ref_reset_step = 0
                self.current_cvfc = Path(self.prev_cvfc)
                self.anchor_cvfc = Path(self.prev_cvfc)
                self.prev_cvfc = self.current_cvfc
                reverted_sha = sha256_file_full(self.current_cvfc) if self.current_cvfc.is_file() else ""
                init_sha = sha256_file_full(self.init_cvfc) if self.init_cvfc.is_file() else ""
                # Decrement accepted_steps consistently with the reverted policy_iter so
                # _retry_stale_vm_policy_pushes never re-stamps prev_cvfc with rejected policy_iter K.
                self.accepted_steps = max(0, int(self.accepted_steps) - 1)
                # Evict the rejected pi_K SHA from _known_policy_shas (and league_pool) so any
                # in-flight rejected chunks are dropped cleanly and never mix with reverted chunks.
                if rejected_sha and rejected_sha not in {reverted_sha, init_sha}:
                    with self._stage_lock:
                        self._known_policy_shas.discard(rejected_sha)
                if str(rejected_cvfc) != str(self.current_cvfc) and str(rejected_cvfc) in self.league_pool:
                    self.league_pool = [
                        p for p in self.league_pool if p != str(rejected_cvfc)
                    ] or [str(self.current_cvfc)]
                resulting_cvfc = self.current_cvfc
                reverted_to_prev = True
            else:
                resulting_cvfc = step_init_cvfc
            self.last_rollback_info = {
                "iteration": next_iter,
                "reverted_to_prev": bool(reverted_to_prev),
                "reverted_from_policy_iter": int(reverted_from_pi),
                "reverted_to_policy_iter": int(self.accepted_steps),
                "reverted_to_cvfc": str(self.current_cvfc),
                "bankrupt_turns": _coerce_finite_float(post_tel.bankrupt_turns),
                "t100_cities": _coerce_finite_float(post_tel.t100_cities),
                "prince_wr": _coerce_finite_float(post_tel.prince_wr),
                "archipelago_wr": _coerce_finite_float(post_tel.archipelago_wr),
                "dow_rate": _coerce_finite_float(post_tel.dow_rate),
                "reasons": list(ks.reasons),
            }
            # Ensure hot-reload pointer switches actors to safe/reverted checkpoint immediately
            self._publish_hot_reload()
            if (
                reverted_to_prev
                and self.config.actor_mode == "stream"
                and not self.config.dry_run
                and self.collect_batch_fn is None
            ):
                self._push_hot_reload_to_actors(
                    self.current_cvfc,
                    int(self.accepted_steps),
                    mix=self.curriculum.current_mix(),
                )
            decision_label = "rollback"

            if self.consecutive_rollbacks >= self.config.max_consecutive_rollbacks:
                circuit_breaker_tripped = True
                self.status = "HALTED_ROLLBACK_CIRCUIT_BREAKER"
                self.halt_reason = (
                    f"consecutive_rollbacks_circuit_breaker("
                    f"{self.consecutive_rollbacks}>={self.config.max_consecutive_rollbacks})"
                )
                self._log_escalation_alert(
                    "HALTED_ROLLBACK_CIRCUIT_BREAKER",
                    (
                        f"Lineage {self.config.lineage_id} halted cleanly after "
                        f"{self.consecutive_rollbacks} consecutive inner rollbacks "
                        f"(last reasons: {', '.join(ks.reasons)})."
                    ),
                    details={
                        "consecutive_rollbacks": self.consecutive_rollbacks,
                        "max_consecutive_rollbacks": self.config.max_consecutive_rollbacks,
                        "current_cvfc": str(self.current_cvfc),
                        "kill_switch_reasons": list(ks.reasons),
                    },
                )
        else:
            # Moving-anchor inner advancement: pi_{k-1} -> pi_k, next anchor = pi_k
            self.consecutive_rollbacks = 0
            self.last_rollback_info = None
            self.prev_ref_state = {
                "frozen_ref_cvfc": str(self.frozen_ref_cvfc) if self.frozen_ref_cvfc else None,
                "ref_resets_count": self.ref_resets_count,
                "last_ref_reset_step": self.last_ref_reset_step,
            }
            self.prev_cvfc = step_init_cvfc
            self.current_cvfc = Path(produced_cvfc)
            self.anchor_cvfc = Path(produced_cvfc)
            self._register_known_policy_sha(self.current_cvfc)
            self.accepted_steps += 1
            if (
                self.config.anchor_mode == "dual_anchor"
                and int(self.config.ref_reset_every) > 0
                and (self.accepted_steps % int(self.config.ref_reset_every) == 0)
            ):
                self.frozen_ref_cvfc = Path(self.current_cvfc)
                self.ref_resets_count += 1
                self.last_ref_reset_step = int(self.accepted_steps)
                print(
                    f"[online-rl:{self.config.lineage_id}] PERIODIC KL REF RESET #{self.ref_resets_count} "
                    f"at accepted_steps={self.accepted_steps} -> frozen_ref_cvfc={self.frozen_ref_cvfc.name}",
                    flush=True,
                )
            if post_tel.val_loss is not None and math.isfinite(float(post_tel.val_loss)):
                self.val_losses.append(float(post_tel.val_loss))
            if str(self.current_cvfc) not in self.league_pool:
                self.league_pool.append(str(self.current_cvfc))
            resulting_cvfc = self.current_cvfc
            decision_label = "advance"

            # Establish baselines on first accepted iteration if unset
            if self.baseline_t200_sci is None and post_tel.rolling_t200_sci is not None:
                self.baseline_t200_sci = float(post_tel.rolling_t200_sci)
            if self.baseline_wr is None and post_tel.rolling_wr is not None:
                self.baseline_wr = float(post_tel.rolling_wr)
            if self.baseline_bankrupt_turns is None and post_tel.bankrupt_turns is not None:
                self.baseline_bankrupt_turns = float(post_tel.bankrupt_turns)
            if self.baseline_t100_cities is None and post_tel.t100_cities is not None:
                self.baseline_t100_cities = float(post_tel.t100_cities)
            self.baseline_prince_wr, self.baseline_prince_games = _maybe_latch_wr_baseline(
                self.baseline_prince_wr,
                self.baseline_prince_games,
                post_tel.prince_wr,
                post_tel.prince_games,
                min_games=self.thresholds.min_baseline_wr_games,
            )
            self.baseline_archipelago_wr, self.baseline_archipelago_games = _maybe_latch_wr_baseline(
                self.baseline_archipelago_wr,
                self.baseline_archipelago_games,
                post_tel.archipelago_wr,
                post_tel.archipelago_games,
                min_games=self.thresholds.min_baseline_wr_games,
            )

            # Update bi-directional curriculum auto-ramp (preserving >= 20% peaceful Prince/Archipelago floor)
            self.curriculum.update(
                prince_wr=post_tel.prince_wr,
                king_wr=post_tel.king_wr,
                emperor_wr=post_tel.emperor_wr,
                deity_wr=post_tel.deity_wr,
                iteration=next_iter,
            )

            # Atomically hot-reload new frontier checkpoint pi_k to persistent actor fleet
            self._publish_hot_reload()
            if self.config.actor_mode == "stream" and not self.config.dry_run and self.collect_batch_fn is None:
                self._push_hot_reload_to_actors(
                    self.current_cvfc,
                    self.accepted_steps,
                    mix=self.curriculum.current_mix(),
                )

        # 4. Rolling Frontier VGS hook (strictly on current frontier pi_k, never frozen Arm D)
        vgs_record: Optional[Dict[str, Any]] = None
        if should_trigger_frontier_vgs(
            next_iter,
            vgs_every=self.config.vgs_every,
            last_vgs_iteration=self.last_vgs_iteration,
            rolled_back=rolled_back,
        ):
            vgs_runner = self.vgs_fn or self._default_frontier_vgs
            vgs_record = vgs_runner(next_iter, self.current_cvfc, self.config)
            self.last_vgs_iteration = next_iter
            self.vgs_runs.append(vgs_record)

        # 5. Decoupled Outer Certification (N=36 Virgin Gate via fc_lab_coord)
        gate_decision = should_trigger_outer_gate(
            next_iter,
            outer_gate_every=self.config.outer_gate_every,
            last_gate_iteration=self.last_gate_iteration,
            rolling_t200_sci=post_tel.rolling_t200_sci,
            baseline_t200_sci=self.baseline_t200_sci,
            rolling_wr=post_tel.rolling_wr,
            baseline_wr=self.baseline_wr,
            sci_jump_threshold=self.config.sci_jump_threshold,
            wr_jump_pp_threshold=self.config.wr_jump_pp_threshold,
            rolled_back=rolled_back,
        )
        enqueued_gate: Optional[Dict[str, Any]] = None
        if gate_decision.should_trigger:
            cand_id = f"{self.config.lineage_id}_pi{next_iter:04d}"
            enqueued_gate = fc_lab_coord.enqueue_candidate(
                self.config.queue_path,
                candidate_id=cand_id,
                checkpoint_path=str(self.current_cvfc),
                engine_sha256=self.engine_sha256,
                baseline_id=self.config.baseline_id,
                seed_panel="virgin_n36",
                state="queued_virgin",
                owner=self.owner,
                mechanism_tag=f"online_rl_{self.config.mode}",
                anchor_mode=self.config.anchor_mode,
                screen_metrics={
                    "iteration": next_iter,
                    "accepted_steps": self.accepted_steps,
                    "n_games_target": 36,
                    "curriculum_stage": self.curriculum.stage,
                    "rolling_t200_sci": post_tel.rolling_t200_sci,
                    "rolling_wr": post_tel.rolling_wr,
                    "delta_t200_sci": gate_decision.delta_t200_sci,
                    "delta_wr_pp": gate_decision.delta_wr_pp,
                    "trigger_reasons": list(gate_decision.reasons),
                },
                note=f"Auto-enqueued by {self.config.lineage_id} ({', '.join(gate_decision.reasons)})",
            )
            self.last_gate_iteration = next_iter
            if post_tel.rolling_t200_sci is not None:
                self.baseline_t200_sci = float(post_tel.rolling_t200_sci)
            if post_tel.rolling_wr is not None:
                self.baseline_wr = float(post_tel.rolling_wr)
            self.outer_gates_enqueued.append(enqueued_gate)

        record: Dict[str, Any] = {
            "iteration": next_iter,
            "lineage_id": self.config.lineage_id,
            "mode": self.config.mode,
            "decision": decision_label,
            "rolled_back": rolled_back,
            "consecutive_rollbacks": self.consecutive_rollbacks,
            "circuit_breaker_tripped": circuit_breaker_tripped,
            "init_cvfc": str(step_init_cvfc),
            "anchor_used_cvfc": str(step_anchor_cvfc),
            "candidate_cvfc": str(produced_cvfc),
            "resulting_cvfc": str(resulting_cvfc),
            "next_anchor_cvfc": str(self.anchor_cvfc),
            "kill_switch": ks.to_dict(),
            "telemetry": post_tel.to_dict(),
            "curriculum": self.curriculum.current_mix().to_dict(),
            "vgs_triggered": vgs_record is not None,
            "vgs_frontier_cvfc": str(vgs_record.get("frontier_cvfc", "")) if vgs_record else "",
            "outer_gate_triggered": gate_decision.should_trigger,
            "outer_gate_decision": gate_decision.to_dict(),
            "outer_gate_candidate_id": enqueued_gate["candidate_id"] if enqueued_gate else "",
            "ts": utc_now_iso(),
        }
        self.history.append(record)
        append_jsonl(self.iterations_log_path, record)
        self.save_manifest_atomic()
        return record

    def _check_budget(self) -> BudgetStatus:
        return check_budget_guard(
            self.config.ledger_path,
            total_budget_usd=self.config.total_budget_usd,
            reserve_floor_usd=self.config.budget_reserve_usd,
            session_spend_usd=self.session_spend_usd,
            budget_state_path=self.config.budget_state_path,
            halt_lock_path=self.config.halt_lock_path,
            now_ts=self.clock_fn(),
            hourly_burn_rate_usd=self.fleet.hourly_burn_rate_usd(),
            uncovered_session_spend_fn=self._uncovered_session_spend_since,
        )

    def _resolve_registry_db_path(self) -> Path:
        """Resolve `scientific_registry.db` path (uses custom test ledger dir when outside repo `runs/`, else `fc_lab_memory`)."""
        import fc_lab_memory  # type: ignore

        try:
            default_runs = (REPO_ROOT / "runs").resolve()
            ledger_parent = Path(self.config.ledger_path).resolve().parent
            if ledger_parent != default_runs:
                return ledger_parent / "scientific_registry.db"
        except Exception:
            pass
        return fc_lab_memory.get_default_db_path()

    def _record_terminal_experiment_once(self) -> Optional[int]:
        """Write 1 idempotent terminal wave record (spend, status, halt_reason, accepted_steps) to `scientific_registry.db`."""
        if self._terminal_experiment_recorded:
            return None
        try:
            import fc_lab_memory  # type: ignore

            db_path = self._resolve_registry_db_path()
            tag = f"online_rl:{self.config.lineage_id}"
            verdict = str(self.status or "stopped").upper()
            if self.config.dry_run:
                verdict = f"DRY_RUN_{verdict}"
            spend_usd = round(max(0.0, float(self.session_spend_usd)), 4)
            notes = (
                f"status={self.status}; halt_reason={self.halt_reason}; "
                f"accepted_steps={self.accepted_steps}; iterations={self.iteration}; "
                f"spend_usd={spend_usd:.4f}"
            )
            cfg_payload = {
                "dry_run": bool(self.config.dry_run),
                "lineage_id": self.config.lineage_id,
                "mode": self.config.mode,
                "actor_mode": self.config.actor_mode,
                "engine_profile": self.config.engine_profile,
                "status": self.status,
                "halt_reason": self.halt_reason,
                "iterations": int(self.iteration),
                "accepted_steps": int(self.accepted_steps),
                "rollbacks": int(self.rollbacks),
                "session_spend_usd": spend_usd,
            }
            # Guard against duplicate identical terminal row if teardown is re-entered
            with fc_lab_memory.connect(db_path) as conn:
                existing = conn.execute(
                    "SELECT id FROM experiments WHERE tag = ? AND checkpoint = ? AND verdict = ? AND notes = ? LIMIT 1",
                    (tag, str(self.current_cvfc), verdict, notes),
                ).fetchone()
                if existing is not None:
                    self._terminal_experiment_recorded = True
                    return int(existing["id"])
            row_id = fc_lab_memory.record_experiment(
                tag=tag,
                hypothesis=f"Online RL lineage {self.config.lineage_id} ({self.config.mode})",
                checkpoint=str(self.current_cvfc),
                engine_sha=str(self.engine_sha256),
                config=cfg_payload,
                cost_usd=spend_usd,
                verdict=verdict,
                notes=notes,
                db_path=db_path,
            )
            self._terminal_experiment_recorded = True
            return row_id
        except Exception as exc:
            print(
                f"[fc_online_rl:{self.config.lineage_id}] WARN: failed recording terminal wave in scientific_registry.db: {exc}",
                flush=True,
            )
            return None

    def run(self) -> Dict[str, Any]:
        """Run the continuous async online RL loop with hard signal, budget, and `finally:` VM safety."""
        validate_actor_plan_pg(self.config.plan_pg_coef)
        apply_worker_oom_score_adj()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.status = "starting"
        self.save_manifest_atomic()

        teardown_summary: Dict[str, Any] = {}
        try:
            with termination_signal_guard(label=self.owner, stop_event=self.stop_event):
                # 1. Pre-flight budget guard BEFORE claiming/starting any VMs
                pre_budget = self._check_budget()
                if not pre_budget.can_continue:
                    self.status = "budget_halted"
                    self.halt_reason = pre_budget.reason
                    self.save_manifest_atomic()
                    return {
                        "status": self.status,
                        "halt_reason": self.halt_reason,
                        "budget": pre_budget.to_dict(),
                        "iterations": self.iteration,
                        "accepted_steps": self.accepted_steps,
                        "rollbacks": self.rollbacks,
                        "consecutive_rollbacks": self.consecutive_rollbacks,
                    }

                if not self.config.dry_run:
                    from fc_eval import check_fleet_engine_fow
                    check_fleet_engine_fow(self.engine_sha256)

                # 2. Claim & start warm GPU VM first (unless --shared-gpu-queue defers GPU claim to train step)
                gpu_node = parse_gpu_vm_spec(self.config.gpu_vm)
                if self.config.shared_gpu_queue:
                    self._shared_gpu_node = gpu_node
                elif gpu_node is not None:
                    self.fleet.acquire_and_start_gpu(
                        gpu_node,
                        note=f"{self.config.lineage_id}:{self.config.mode}",
                    )
                cpu_count, cpu_pool = parse_cpu_vm_spec(self.config.cpu_vms)
                self._target_cpu_vm_count = cpu_count
                self._cpu_vm_pool = list(cpu_pool)
                if cpu_count > 0:
                    self.fleet.acquire_and_start_cpu_fleet(
                        cpu_count,
                        cpu_pool,
                        note=f"{self.config.lineage_id}:{self.config.mode}",
                    )
                # Start daemon lease heartbeat immediately after claiming VMs so 30+ min iterations never expire
                self.fleet.start_lease_heartbeat()

                self._last_spend_clock = self.clock_fn()
                self._fleet_last_usable_decision_ts = float(self._last_spend_clock)
                self._publish_hot_reload()
                if self.config.actor_mode == "stream" and not self.config.dry_run and self.collect_batch_fn is None:
                    self._start_streaming_actors(
                        current_cvfc=self.current_cvfc,
                        mix=self.curriculum.current_mix(),
                        policy_iter=self.accepted_steps,
                    )
                self.status = "running"
                self.save_manifest_atomic()

                # 3. Continuous update loop
                while not self.stop_event.is_set():
                    if self.config.max_iterations > 0 and self.iteration >= self.config.max_iterations:
                        self.status = "completed"
                        self.halt_reason = f"max_iterations_reached({self.config.max_iterations})"
                        break

                    # Hard budget cap / $20 reserve floor / BUDGET_HALT.lock check BEFORE every update cycle
                    self._accrue_session_spend()
                    budget = self._check_budget()
                    if not budget.can_continue:
                        self.status = "budget_halted"
                        self.halt_reason = budget.reason
                        break

                    # Renew all active CPU/GPU leases via fc_lab_coord
                    self.fleet.renew_all_leases()

                    # Execute one online RL update cycle
                    step_res = self.run_single_iteration()
                    if not self.config.dry_run:
                        tel_d = step_res.get("telemetry", {}) if isinstance(step_res.get("telemetry"), Mapping) else {}
                        tm = (tel_d.get("extra") or {}).get("train_metrics") or {}
                        print(
                            f"[fc_online_rl:{self.config.lineage_id}] iter={step_res.get('iteration')} "
                            f"decision={step_res.get('decision', step_res.get('status'))} "
                            f"games={tel_d.get('games_completed')} dec={tel_d.get('decisions')} "
                            f"cp_leak={tel_d.get('cp_leak')} dow={tel_d.get('dow_rate')} "
                            f"t200_sci={tel_d.get('rolling_t200_sci')} p_wr={tel_d.get('prince_wr')} "
                            f"k_wr={tel_d.get('king_wr')} max_kl={tel_d.get('val_max_sub_kl')} "
                            f"armd_kl12={tm.get('val_armd_sub_kl_12')} armd_kl1={tm.get('val_armd_sub_kl_1')}",
                            flush=True,
                        )
                    if (
                        step_res.get("circuit_breaker_tripped")
                        or step_res.get("quarantined")
                        or step_res.get("stream_stalled")
                        or self.status in ("HALTED_ROLLBACK_CIRCUIT_BREAKER", "QUARANTINED_SIGNAL_HEALTH", "HALTED_STREAM_STALL")
                    ):
                        break
                    if step_res.get("status") == "waiting_for_decisions":
                        if self.config.actor_mode == "stream" and self._fleet_last_usable_decision_ts is not None:
                            now_wait = float(self.clock_fn())
                            if step_res.get("backpressured"):
                                self._fleet_last_usable_decision_ts = now_wait
                            else:
                                wait_stall_sec = now_wait - float(self._fleet_last_usable_decision_ts)
                                if wait_stall_sec >= float(self.config.stream_fleet_stall_timeout_sec):
                                    self.status = "HALTED_STREAM_STALL"
                                    self.halt_reason = (
                                        f"fleet_stream_stall_no_usable_decisions({int(wait_stall_sec)}s"
                                        f">={int(self.config.stream_fleet_stall_timeout_sec)}s)"
                                    )
                                    self._log_escalation_alert(
                                        "HALTED_STREAM_STALL",
                                        f"Fleet produced 0 new usable decisions for {wait_stall_sec:.0f}s (not backpressured); halting cleanly.",
                                        details={"stall_sec": round(wait_stall_sec, 1)},
                                    )
                                    break
                        wait_s = min(30.0, max(0.0, float(self.config.update_interval_sec) / 12.0))
                        if wait_s > 0.0:
                            self.sleep_fn(wait_s)
                        continue

                if self.status == "running":
                    self.status = "stopped"
                    if not self.halt_reason:
                        self.halt_reason = "stop_requested"

        except KeyboardInterrupt:
            self.status = "interrupted"
            self.halt_reason = "keyboard_interrupt"
        except SystemExit as exc:
            self.status = "terminated"
            self.halt_reason = f"signal_exit({exc.code})"
        except Exception as exc:
            self.status = "error"
            self.halt_reason = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            # UNCONDITIONAL streaming actor shutdown + heartbeat stop + VM teardown + lease release
            if self.config.actor_mode == "stream" and self._streaming_actors:
                self._stop_streaming_actors()
            self.fleet.stop_lease_heartbeat()
            self._accrue_session_spend()
            teardown_summary = self.fleet.stop_and_release_all()
            self.save_manifest_atomic()
            self._record_terminal_experiment_once()

        final_budget = self._check_budget()
        return {
            "lineage_id": self.config.lineage_id,
            "mode": self.config.mode,
            "status": self.status,
            "halt_reason": self.halt_reason,
            "iterations": self.iteration,
            "accepted_steps": self.accepted_steps,
            "rollbacks": self.rollbacks,
            "consecutive_rollbacks": self.consecutive_rollbacks,
            "current_cvfc": str(self.current_cvfc),
            "anchor_cvfc": str(self.anchor_cvfc),
            "curriculum": self.curriculum.current_mix().to_dict(),
            "vgs_runs": len(self.vgs_runs),
            "outer_gates_enqueued": len(self.outer_gates_enqueued),
            "escalation_alerts": list(self.escalation_alerts),
            "budget": final_budget.to_dict(),
            "teardown": teardown_summary,
        }


# ============================================================================
# CLI Helpers (`plan` / `status` / `run`)
# ============================================================================

def build_lineage_plan(config: OnlineRLConfig) -> Dict[str, Any]:
    """Build a non-mutating inspection plan for a continuous online RL lineage."""
    cpu_count, cpu_pool = parse_cpu_vm_spec(config.cpu_vms)
    gpu_node = parse_gpu_vm_spec(config.gpu_vm)
    active_claims = fc_lab_coord.list_active_claims(config.claims_dir, purge_expired=False)
    unclaimed_pool = [vm for vm in cpu_pool if vm.name not in active_claims]
    selected_cpu = unclaimed_pool[:cpu_count]
    budget = check_budget_guard(
        config.ledger_path,
        total_budget_usd=config.total_budget_usd,
        reserve_floor_usd=config.budget_reserve_usd,
        budget_state_path=config.budget_state_path,
        halt_lock_path=config.halt_lock_path,
    )
    sched = CurriculumScheduler(initial_stage=config.curriculum_stage)
    est_hourly = sum(vm.hourly_usd for vm in selected_cpu) + (gpu_node.hourly_usd if gpu_node else 0.0)
    return {
        "lineage_id": config.lineage_id,
        "mode": config.mode,
        "actor_mode": config.actor_mode,
        "max_policy_lag": config.max_policy_lag,
        "engine_profile": config.engine_profile,
        "engine_env": build_engine_actor_env(config.engine_profile),
        "binary": config.binary,
        "init_cvfc": config.init_cvfc,
        "anchor_mode": config.anchor_mode,
        "frozen_ref_cvfc": config.frozen_ref_cvfc,
        "preserve_bank": config.preserve_bank,
        "space_bank": config.space_bank,
        "trainer_backend": config.trainer_backend,
        "games_per_vm": config.games_per_vm,
        "group_k": config.group_k,
        "seed_base": config.seed_base,
        "cpu_requested": cpu_count,
        "cpu_selected": [
            {
                "name": vm.name,
                "zone": vm.zone,
                "machine_type": vm.machine_type,
                "vcpus": vm.vcpus,
                "physical_worker_cap": vm.physical_cores,
                "hourly_usd": vm.hourly_usd,
            }
            for vm in selected_cpu
        ],
        "total_physical_workers": sum(vm.physical_cores for vm in selected_cpu),
        "gpu_vm": (
            {
                "name": gpu_node.name,
                "zone": gpu_node.zone,
                "machine_type": gpu_node.machine_type,
                "vcpus": gpu_node.vcpus,
                "hourly_usd": gpu_node.hourly_usd,
                "already_claimed": gpu_node.name in active_claims,
            }
            if gpu_node
            else None
        ),
        "estimated_hourly_usd": round(est_hourly, 4),
        "update_interval_sec": config.update_interval_sec,
        "min_decisions_per_update": config.min_decisions_per_update,
        "max_decisions_per_update": config.max_decisions_per_update,
        "shared_gpu_queue": config.shared_gpu_queue,
        "hyperparams": {
            "anchor_mode": config.anchor_mode,
            "target_kl": config.target_kl,
            "sub12_kl_mult": config.sub12_kl_mult,
            "threat_kl_peace_mult": config.threat_kl_peace_mult,
            "ema_kl_coef": config.ema_kl_coef,
            "val_frac": config.val_frac,
            "dual_anchor_sub12_coef": config.dual_anchor_sub12_coef,
            "dual_anchor_sub1_peace_coef": config.dual_anchor_sub1_peace_coef,
            "plan_aux_coef": config.plan_aux_coef,
            "cap_risk_aux_coef": config.cap_risk_aux_coef,
            "gamma": config.gamma,
            "bptt_len": config.bptt_len,
            "bptt_burn_in": config.bptt_burn_in,
            "vgs_every": config.vgs_every,
            "outer_gate_every": config.outer_gate_every,
        },
        "initial_curriculum": sched.current_mix().to_dict(),
        "kill_switch_thresholds": dataclasses.asdict(KillSwitchThresholds()),
        "budget": budget.to_dict(),
    }


def read_lineage_status(config: OnlineRLConfig) -> Dict[str, Any]:
    """Read durable manifest, active leases, promotion queue, and budget status."""
    work_dir = Path(config.work_dir)  # type: ignore[arg-type]
    manifest_path = work_dir / "manifest.json"
    manifest: Optional[Dict[str, Any]] = None
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = None

    owner = f"online_rl:{config.lineage_id}"
    active_claims = fc_lab_coord.list_active_claims(config.claims_dir, purge_expired=False)
    owned_claims = {k: v for k, v in active_claims.items() if v.get("owner") == owner}
    queue_summary = fc_lab_coord.summarize_candidate_queue(config.queue_path, auto_requeue_stale=False)
    budget = check_budget_guard(
        config.ledger_path,
        total_budget_usd=config.total_budget_usd,
        reserve_floor_usd=config.budget_reserve_usd,
        budget_state_path=config.budget_state_path,
        halt_lock_path=config.halt_lock_path,
    )
    return {
        "lineage_id": config.lineage_id,
        "manifest_exists": manifest is not None,
        "manifest": manifest,
        "owned_claims": owned_claims,
        "promotion_queue": {
            "total": queue_summary["total"],
            "queued_count": len(queue_summary["queued"]),
            "running_count": len(queue_summary["running"]),
            "promoted_count": len(queue_summary["promoted"]),
            "rejected_count": len(queue_summary["rejected"]),
        },
        "budget": budget.to_dict(),
    }


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--lineage-id", default="lineage_01")
    parser.add_argument("--mode", choices=VALID_MODES, default="curriculum_ladder")
    parser.add_argument(
        "--cpu-vms",
        default=DEFAULT_FULL_CPU_VMS,
        help=f"Number of Spot CPU VMs or comma-separated VM names from the {len(DEFAULT_CPU_FLEET)}-VM fleet (default: all {len(DEFAULT_CPU_FLEET)})",
    )
    parser.add_argument(
        "--gpu-vm",
        default="civ5-rl-learner",
        help="Warm GPU learner VM (e.g. civ5-rl-learner, civ5-rl-gpu-v2, or 'none')",
    )
    parser.add_argument(
        "--engine-profile",
        choices=VALID_ENGINE_PROFILES,
        default="",
        help="Runtime C++ engine profile (v24, v25, v25_2, v25_3, or v26_varlen; default v25 or auto-detected from --binary)",
    )
    parser.add_argument("--binary", default=DEFAULT_BINARY)
    parser.add_argument("--init-cvfc", default="")
    parser.add_argument(
        "--anchor-mode",
        choices=VALID_ONLINE_ANCHOR_MODES,
        default=DEFAULT_ONLINE_ANCHOR_MODE,
        help="Online RL KL anchor mode: moving_prev (default) or dual_anchor (moving pi_{k-1} + frozen Arm D on SUB 12 & peace-gated SUB 1)",
    )
    parser.add_argument(
        "--frozen-ref-cvfc",
        default="",
        help="Frozen Arm D anchor .cvfc for --anchor-mode dual_anchor (defaults to --init-cvfc or Arm D)",
    )
    parser.add_argument(
        "--dual-anchor-sub12-coef",
        type=float,
        default=DEFAULT_DUAL_ANCHOR_SUB12_COEF,
        help="Frozen ref_cvfc symmetric-KL weight on SUB 12 under --anchor-mode dual_anchor (default 0.40)",
    )
    parser.add_argument(
        "--dual-anchor-sub1-peace-coef",
        type=float,
        default=DEFAULT_DUAL_ANCHOR_SUB1_PEACE_COEF,
        help="Per-subsystem masked-mean frozen ref_cvfc peace-gated symmetric-KL weight on SUB 1 under --anchor-mode dual_anchor (default 0.20)",
    )
    parser.add_argument(
        "--plan-pg-coef",
        type=float,
        default=None,
        help="Discrete PLAN weight (only zero supported by current online FCT1 actors)",
    )
    parser.add_argument(
        "--plan-pg-ent-coef",
        type=float,
        default=0.01,
        help="Entropy bonus inside SMDP [PLAN] PG loss (default 0.01)",
    )
    parser.add_argument(
        "--plan-commit-interval",
        type=int,
        default=10,
        help="SMDP [PLAN] option commitment interval in turns (default 10; set 15 for v26_plan_macro_r6)",
    )
    parser.add_argument(
        "--plan-aux-coef",
        type=float,
        default=0.08,
        help="Auxiliary plan_fc distillation loss weight (default 0.08; set 0.0 for pure-outcome causal RL)",
    )
    parser.add_argument(
        "--cap-risk-aux-coef",
        type=float,
        default=DEFAULT_CAP_RISK_AUX_COEF,
        help="Auxiliary BCE weight for training cap_risk_20t_head in online RL (default 0.40)",
    )
    parser.add_argument("--preserve-bank", default="", help="Optional real-BNW preservation bank (.npz/.pt)")
    parser.add_argument("--space-bank", default="", help="Optional Space-closing demo bank (.npz)")
    parser.add_argument("--space-coef", type=float, default=0.04, help="Space-closing demo bank CE weight (default 0.04)")
    parser.add_argument("--loss", choices=("ppo", "cispo", "awr"), default="ppo", help="Policy loss for real_bnw_rl trainer (default ppo)")
    parser.add_argument("--lr", type=float, default=1.2e-5, help="Learner LR for online RL update (default 1.2e-5)")
    parser.add_argument("--ent-coef", type=float, default=None, help="Override PPO entropy bonus coef (default mode-based 0.005/0.008)")
    parser.add_argument("--vf-coef", type=float, default=None, help="Override value-head loss weight (e.g. 0.0 for critic-free CRN-GRPO)")
    parser.add_argument("--crn-grpo-weight", type=float, default=None, help="Override same-seed CRN-GRPO blend weight in [0,1] (default 0.25; 1.0 = pure critic-free CRN-GRPO)")
    parser.add_argument("--clip-eps", type=float, default=0.16, help="PPO lower/symmetric clip epsilon (default 0.16)")
    parser.add_argument("--clip-eps-high", type=float, default=None, help="DAPO Clip-Higher upper clip epsilon (e.g. 0.30 with --clip-eps 0.16)")
    parser.add_argument("--dr-grpo", action="store_true", default=False, help="Enable Dr.GRPO (no per-group std division in CRN-GRPO)")
    parser.add_argument("--dynamic-sampling-min-std", type=float, default=0.0, help="DAPO Dynamic Sampling: drop zero-variance complete CRN groups with episode return std < threshold")
    parser.add_argument("--ref-reset-every", type=int, default=0, help="Periodic KL reference reset cadence in accepted updates for --anchor-mode dual_anchor (0 disables; e.g. 5)")
    parser.add_argument("--pbrs-critic-pt", default="", help="Optional frozen PureCivFormerValueCritic .pt for clipped policy-invariant PBRS")
    parser.add_argument("--pbrs-critic-base", default="", help="Optional base .cvfc backbone for --pbrs-critic-pt")
    parser.add_argument("--pbrs-coef", type=float, default=0.0, help="Clipped PBRS potential scale coefficient (0.0 disables; e.g. 0.15)")
    parser.add_argument("--pbrs-clip", type=float, default=0.08, help="Bound PBRS potentials to half this magnitude (0 disables bounding, default 0.08)")
    parser.add_argument("--pbrs-cap50-lambda", type=float, default=0.80, help="Weight on cap_risk_50t in PBRS potential (default 0.80)")
    parser.add_argument("--pbrs-cap20-lambda", type=float, default=0.40, help="Weight on cap_risk_20t in PBRS potential (default 0.40)")
    parser.add_argument("--epochs", type=int, default=3, help="Epochs per online RL update (default 3)")
    parser.add_argument("--max-sub-kl-stop", type=float, default=0.10, help="Per-subsystem KL early-stop/rollback ceiling inside trainer (default 0.10)")
    parser.add_argument(
        "--curriculum-stage",
        choices=CurriculumScheduler.VALID_STAGES,
        default="prince_king",
        help="Initial curriculum stage. deity_anchor pins Deity opponents outside the peaceful Prince anchor.",
    )
    parser.add_argument("--baseline-id", default=DEFAULT_BASELINE_ID)
    parser.add_argument("--update-interval-sec", type=float, default=360.0)
    parser.add_argument("--min-decisions-per-update", type=int, default=250_000)
    parser.add_argument(
        "--max-decisions-per-update",
        type=int,
        default=0,
        help="Optional exact decision cap per update batch (0 = uncapped); slices merged batch.npz deterministically from the front to preserve BPTT contiguity",
    )
    parser.add_argument(
        "--shared-gpu-queue",
        action="store_true",
        default=False,
        help="Acquire the shared GPU VM claim only around each train step (polling every 5s up to 1800s) and leave it warm while sibling lineages are active",
    )
    parser.add_argument("--games-per-vm", type=int, default=DEFAULT_GAMES_PER_VM, help=f"Games collected per CPU VM per iteration (default {DEFAULT_GAMES_PER_VM} to saturate physical cores)")
    parser.add_argument("--group-k", type=int, default=4, help="CRN rollouts per seed on CPU actors (default 4)")
    parser.add_argument("--seed-base", type=int, default=DEFAULT_ONLINE_SEED_BASE, help="Disjoint base seed (>=1600001)")
    parser.add_argument("--outer-gate-every", type=int, default=15)
    parser.add_argument("--vgs-every", type=int, default=10)
    parser.add_argument("--target-kl", type=float, default=0.025)
    parser.add_argument("--sub12-kl-mult", type=float, default=4.0)
    parser.add_argument(
        "--threat-kl-peace-mult",
        type=float,
        default=1.0,
        help="Peace-gated SUB 1 threat-KL multiplier forwarded to GPU learner (default 1.0)",
    )
    parser.add_argument(
        "--ema-kl-coef",
        type=float,
        default=0.25,
        help="EMA-anchor KL coefficient forwarded to GPU learner (default 0.25; e.g. 0.12 for King breakthrough)",
    )
    parser.add_argument(
        "--val-frac",
        type=float,
        default=0.15,
        help="Validation map-group holdout fraction forwarded to GPU learner (default 0.15)",
    )
    parser.add_argument("--gamma", type=float, default=0.9985)
    parser.add_argument(
        "--gae-lambda",
        type=float,
        default=0.99,
        help="Per-turn GAE(lambda) trace decay forwarded to GPU learner (default 0.99; retains ~31%% credit over 100 turns)",
    )
    parser.add_argument("--total-budget-usd", type=float, default=DEFAULT_TOTAL_BUDGET_USD)
    parser.add_argument("--budget-reserve-usd", type=float, default=DEFAULT_BUDGET_RESERVE_USD)
    parser.add_argument("--claims-dir", type=Path, default=DEFAULT_CLAIMS_DIR)
    parser.add_argument("--queue-path", type=Path, default=DEFAULT_QUEUE_PATH)
    parser.add_argument("--ledger-path", type=Path, default=DEFAULT_LEDGER_PATH)
    parser.add_argument("--budget-state-path", type=Path, default=None)
    parser.add_argument("--halt-lock-path", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument(
        "--trainer-backend",
        choices=VALID_TRAINER_BACKENDS,
        default="real_bnw_rl",
        help="GPU learner backend over SSH: real_bnw_rl (fc_real_bnw_rl.py) or fast_single_process (fc_gpu_batch_triage.py)",
    )
    parser.add_argument(
        "--max-consecutive-rollbacks",
        type=int,
        default=DEFAULT_MAX_CONSECUTIVE_ROLLBACKS,
        help="Halt lineage with HALTED_ROLLBACK_CIRCUIT_BREAKER after N consecutive rollbacks",
    )
    parser.add_argument(
        "--min-t100-cities",
        type=float,
        default=3.5,
        help="Inner kill-switch floor on alive-Prince T100 city count (default 3.5)",
    )
    parser.add_argument(
        "--max-dow-rate",
        type=float,
        default=0.10,
        help="Inner kill-switch ceiling on self-DOW rate (default 0.10)",
    )
    parser.add_argument(
        "--keep-last-batches",
        type=int,
        default=0,
        help="Number of verified controller iter_XXXX/batch.npz files to retain after GPU train (default 0)",
    )
    parser.add_argument(
        "--v-win-min",
        type=float,
        default=DEFAULT_RL_V_WIN_MIN,
        help="Lower bound of V_win HL-Gauss critic supports forwarded to GPU learner (default -1.5)",
    )
    parser.add_argument(
        "--v-win-max",
        type=float,
        default=DEFAULT_RL_V_WIN_MAX,
        help="Upper bound of V_win HL-Gauss critic supports forwarded to GPU learner (default 3.8)",
    )
    parser.add_argument(
        "--bptt-len",
        type=int,
        default=1,
        help="Recurrent BPTT unroll horizon in turns forwarded to GPU learner (default 1; supports 1, 8, 16, 32)",
    )
    parser.add_argument(
        "--bptt-burn-in",
        type=int,
        default=0,
        help="R2D2 no-grad burn-in turns before active BPTT window forwarded to GPU learner (default 0; e.g. 4)",
    )
    parser.add_argument(
        "--actor-mode",
        choices=VALID_ACTOR_MODES,
        default=DEFAULT_ACTOR_MODE_CLI,
        help="CPU actor execution mode: stream (barrier-free continuous async actors, default) or batch (synchronous collect-batch)",
    )
    parser.add_argument(
        "--max-policy-lag",
        type=int,
        default=DEFAULT_MAX_POLICY_LAG,
        help="IMPALA/PPO off-policy staleness bound in --actor-mode stream: drop chunks with policy_iter < current_iter - max_policy_lag (default 2; recommended 1 for tight on-policy King runs)",
    )
    parser.add_argument(
        "--stream-flush-games",
        type=int,
        default=DEFAULT_STREAM_FLUSH_GAMES,
        help="Streaming actor chunk flush threshold in completed games (default 8)",
    )
    parser.add_argument(
        "--stream-flush-decisions",
        type=int,
        default=DEFAULT_STREAM_FLUSH_DECISIONS,
        help="Streaming actor chunk flush threshold in decisions (default 12000)",
    )
    parser.add_argument(
        "--stream-flush-sec",
        type=float,
        default=DEFAULT_STREAM_FLUSH_SEC,
        help="Streaming actor max flush interval in seconds (default 25.0)",
    )
    parser.add_argument(
        "--hold-complete-crn-groups",
        dest="hold_complete_crn_groups",
        action="store_true",
        default=None,
        help="Buffer streaming replicas by (policy_iter, seed) until all K replicas complete (auto-enabled when group_k>=2 and crn_grpo_weight>0)",
    )
    parser.add_argument(
        "--no-hold-complete-crn-groups",
        dest="hold_complete_crn_groups",
        action="store_false",
        help="Disable atomic CRN-group buffering in --actor-mode stream",
    )
    parser.add_argument(
        "--stream-poll-sec",
        type=float,
        default=DEFAULT_STREAM_POLL_SEC,
        help="Harvester poll interval in seconds in --actor-mode stream (default 8.0)",
    )
    parser.add_argument(
        "--max-staging-gb",
        type=float,
        default=DEFAULT_MAX_STAGING_GB,
        help="Hard byte cap on local streaming staging queue in GiB before pulling more chunk .npz files (default 24.0)",
    )
    parser.add_argument(
        "--min-free-disk-gb",
        type=float,
        default=DEFAULT_MIN_FREE_DISK_GB,
        help="Minimum controller free-disk reservation floor in GiB required before pulling new chunk .npz files (default 40.0)",
    )
    parser.add_argument(
        "--unit-keep-prob",
        type=float,
        default=None,
        help="Pass-through Sub-11 unit order keep probability forwarded to remote actors (default: 1.00 on v26_space_conv_r6, 0.12 legacy)",
    )
    parser.add_argument(
        "--micro-keep-prob",
        type=float,
        default=None,
        help="Pass-through Sub-2/9/12 micro keep probability forwarded to remote actors (default: 0.25 on v26_space_conv_r6, 0.10 legacy)",
    )
    parser.add_argument(
        "--scenario-bank-dir",
        default="",
        help="Optional local causal scenario-bank directory (manifest.json + saves/) staged to CPU actors",
    )
    parser.add_argument(
        "--scenario-share",
        type=float,
        default=0.0,
        help="Fraction of CRN seed groups drawn from --scenario-bank-dir (0.0..0.95, default 0.0)",
    )
    parser.add_argument(
        "--macro-eps",
        type=float,
        default=0.0,
        help="Optional logged uniform legal-action exploration mix on SUB 0/1/3 via CIV5_FC_MACRO_EPS (0.0..0.25, default 0.0; pair with --loss cispo)",
    )


def _config_from_args(args: argparse.Namespace) -> OnlineRLConfig:
    return OnlineRLConfig(
        lineage_id=args.lineage_id,
        mode=args.mode,
        cpu_vms=args.cpu_vms,
        gpu_vm=args.gpu_vm,
        engine_profile=str(getattr(args, "engine_profile", "") or ""),
        binary=args.binary,
        init_cvfc=args.init_cvfc,
        anchor_mode=str(getattr(args, "anchor_mode", DEFAULT_ONLINE_ANCHOR_MODE) or DEFAULT_ONLINE_ANCHOR_MODE),
        frozen_ref_cvfc=str(getattr(args, "frozen_ref_cvfc", "") or ""),
        dual_anchor_sub12_coef=float(getattr(args, "dual_anchor_sub12_coef", DEFAULT_DUAL_ANCHOR_SUB12_COEF)),
        dual_anchor_sub1_peace_coef=float(getattr(args, "dual_anchor_sub1_peace_coef", DEFAULT_DUAL_ANCHOR_SUB1_PEACE_COEF)),
        plan_pg_coef=(float(args.plan_pg_coef) if getattr(args, "plan_pg_coef", None) is not None else None),
        plan_pg_ent_coef=float(getattr(args, "plan_pg_ent_coef", 0.01)),
        plan_commit_interval=max(1, int(getattr(args, "plan_commit_interval", 10) or 10)),
        plan_aux_coef=float(getattr(args, "plan_aux_coef", 0.08)),
        cap_risk_aux_coef=float(getattr(args, "cap_risk_aux_coef", DEFAULT_CAP_RISK_AUX_COEF)),
        preserve_bank=str(getattr(args, "preserve_bank", "") or ""),
        space_bank=str(getattr(args, "space_bank", "") or ""),
        space_coef=float(getattr(args, "space_coef", 0.04)),
        loss=str(getattr(args, "loss", "ppo") or "ppo"),
        lr=float(getattr(args, "lr", 1.2e-5)),
        ent_coef=(float(args.ent_coef) if getattr(args, "ent_coef", None) is not None else None),
        vf_coef=(float(args.vf_coef) if getattr(args, "vf_coef", None) is not None else None),
        crn_grpo_weight=(float(args.crn_grpo_weight) if getattr(args, "crn_grpo_weight", None) is not None else None),
        clip_eps=float(getattr(args, "clip_eps", 0.16)),
        clip_eps_high=(float(args.clip_eps_high) if getattr(args, "clip_eps_high", None) is not None else None),
        dr_grpo=bool(getattr(args, "dr_grpo", False)),
        dynamic_sampling_min_std=float(getattr(args, "dynamic_sampling_min_std", 0.0) or 0.0),
        ref_reset_every=max(0, int(getattr(args, "ref_reset_every", 0) or 0)),
        pbrs_critic_pt=str(getattr(args, "pbrs_critic_pt", "") or ""),
        pbrs_critic_base=str(getattr(args, "pbrs_critic_base", "") or ""),
        pbrs_coef=float(getattr(args, "pbrs_coef", 0.0) or 0.0),
        pbrs_clip=float(getattr(args, "pbrs_clip", 0.08)),
        pbrs_cap50_lambda=float(getattr(args, "pbrs_cap50_lambda", 0.80) or 0.80),
        pbrs_cap20_lambda=float(getattr(args, "pbrs_cap20_lambda", 0.40) or 0.40),
        epochs=int(getattr(args, "epochs", 3)),
        max_sub_kl_stop=float(getattr(args, "max_sub_kl_stop", 0.10)),
        curriculum_stage=str(getattr(args, "curriculum_stage", "prince_king") or "prince_king"),
        baseline_id=args.baseline_id,
        update_interval_sec=args.update_interval_sec,
        min_decisions_per_update=args.min_decisions_per_update,
        max_decisions_per_update=max(0, int(getattr(args, "max_decisions_per_update", 0) or 0)),
        shared_gpu_queue=bool(getattr(args, "shared_gpu_queue", False)),
        games_per_vm=int(getattr(args, "games_per_vm", DEFAULT_GAMES_PER_VM) or DEFAULT_GAMES_PER_VM),
        group_k=int(getattr(args, "group_k", 4) or 4),
        seed_base=int(getattr(args, "seed_base", DEFAULT_ONLINE_SEED_BASE) or DEFAULT_ONLINE_SEED_BASE),
        outer_gate_every=args.outer_gate_every,
        vgs_every=args.vgs_every,
        target_kl=args.target_kl,
        sub12_kl_mult=args.sub12_kl_mult,
        threat_kl_peace_mult=float(getattr(args, "threat_kl_peace_mult", 1.0)),
        ema_kl_coef=float(getattr(args, "ema_kl_coef", 0.25)),
        val_frac=float(getattr(args, "val_frac", 0.15)),
        gamma=args.gamma,
        gae_lambda=float(getattr(args, "gae_lambda", 0.99)),
        total_budget_usd=args.total_budget_usd,
        budget_reserve_usd=args.budget_reserve_usd,
        claims_dir=args.claims_dir,
        queue_path=args.queue_path,
        ledger_path=args.ledger_path,
        budget_state_path=args.budget_state_path,
        halt_lock_path=args.halt_lock_path,
        work_dir=args.work_dir,
        max_iterations=int(getattr(args, "max_iterations", 0) or 0),
        resume=bool(getattr(args, "resume", False)),
        dry_run=bool(getattr(args, "dry_run", False)),
        max_consecutive_rollbacks=int(args.max_consecutive_rollbacks),
        min_t100_cities=float(getattr(args, "min_t100_cities", 3.5)),
        max_dow_rate=float(getattr(args, "max_dow_rate", 0.10)),
        trainer_backend=str(args.trainer_backend),
        keep_last_batches=max(0, int(getattr(args, "keep_last_batches", 0) or 0)),
        v_win_min=float(getattr(args, "v_win_min", DEFAULT_RL_V_WIN_MIN)),
        v_win_max=float(getattr(args, "v_win_max", DEFAULT_RL_V_WIN_MAX)),
        bptt_len=int(getattr(args, "bptt_len", 1) or 1),
        bptt_burn_in=int(getattr(args, "bptt_burn_in", 0) or 0),
        actor_mode=str(getattr(args, "actor_mode", DEFAULT_ACTOR_MODE_CLI) or DEFAULT_ACTOR_MODE_CLI),
        max_policy_lag=int(getattr(args, "max_policy_lag", DEFAULT_MAX_POLICY_LAG)),
        stream_flush_games=int(getattr(args, "stream_flush_games", DEFAULT_STREAM_FLUSH_GAMES) or DEFAULT_STREAM_FLUSH_GAMES),
        stream_flush_decisions=int(getattr(args, "stream_flush_decisions", DEFAULT_STREAM_FLUSH_DECISIONS) or DEFAULT_STREAM_FLUSH_DECISIONS),
        stream_flush_sec=float(getattr(args, "stream_flush_sec", DEFAULT_STREAM_FLUSH_SEC) or DEFAULT_STREAM_FLUSH_SEC),
        stream_poll_sec=float(getattr(args, "stream_poll_sec", DEFAULT_STREAM_POLL_SEC) or DEFAULT_STREAM_POLL_SEC),
        max_staging_bytes=int(max(0.0, float(getattr(args, "max_staging_gb", DEFAULT_MAX_STAGING_GB))) * (1024**3)),
        min_controller_free_bytes=int(max(0.0, float(getattr(args, "min_free_disk_gb", DEFAULT_MIN_FREE_DISK_GB))) * (1024**3)),
        unit_keep_prob=(float(args.unit_keep_prob) if getattr(args, "unit_keep_prob", None) is not None else None),
        micro_keep_prob=(float(args.micro_keep_prob) if getattr(args, "micro_keep_prob", None) is not None else None),
        scenario_bank_dir=str(getattr(args, "scenario_bank_dir", "") or "").strip(),
        scenario_share=max(0.0, min(0.95, float(getattr(args, "scenario_share", 0.0) or 0.0))),
        macro_eps=max(0.0, min(0.25, float(getattr(args, "macro_eps", 0.0) or 0.0))),
        hold_complete_crn_groups=getattr(args, "hold_complete_crn_groups", None),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Continuous Async Online RL Engine (moving-anchor + kill-switches + curriculum + VGS)"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run continuous async online RL loop for a lineage")
    _add_common_args(p_run)
    p_run.add_argument("--max-iterations", type=int, default=0, help="Stop after N updates (0 = continuous)")
    p_run.add_argument("--resume", action="store_true", help="Resume lineage state from existing manifest.json in --work-dir")
    p_run.add_argument("--dry-run", action="store_true", help="Simulate fleet & updates locally without GCP")
    p_run.add_argument(
        "--skip-integrity-gate",
        action="store_true",
        help="Bypass automatic Gate 1 learning integrity pre-flight check (not recommended)",
    )

    p_status = sub.add_parser("status", help="Inspect lineage manifest, claims, queue, and budget")
    _add_common_args(p_status)

    p_plan = sub.add_parser("plan", help="Preview VM selection, worker caps, curriculum, and budget")
    _add_common_args(p_plan)

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    apply_worker_oom_score_adj()
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    cfg = _config_from_args(args)

    if args.cmd == "plan":
        print(json.dumps(build_lineage_plan(cfg), indent=2))
        return 0
    if args.cmd == "status":
        print(json.dumps(read_lineage_status(cfg), indent=2))
        return 0
    if args.cmd == "run":
        try:
            validate_actor_plan_pg(cfg.plan_pg_coef)
        except ValueError as exc:
            print(f"[online_rl] {exc}", file=sys.stderr)
            return 2
        if not cfg.dry_run and not bool(getattr(args, "skip_integrity_gate", False)):
            try:
                import fc_learning_integrity_gate as _lig  # type: ignore
            except ImportError:
                sys.path.insert(0, str(Path(__file__).resolve().parent))
                import fc_learning_integrity_gate as _lig  # type: ignore
            gate_res = _lig.run_gate()
            if not gate_res.get("all_ok", False):
                print(
                    "[online_rl] BLOCKED by Gate 1 Learning Integrity pre-flight: "
                    + json.dumps(
                        {
                            "failed_checks": gate_res.get("failed_checks", []),
                            "failure_reasons": gate_res.get("failure_reasons", []),
                        },
                        indent=2,
                    ),
                    file=sys.stderr,
                )
                return 2
            print(
                f"[online_rl] Gate 1 Learning Integrity pre-flight PASSED "
                f"({gate_res.get('elapsed_s', 0.0):.3f}s, all_ok=True)",
                flush=True,
            )
        lineage = OnlineRLLineage(cfg)
        result = lineage.run()
        print(json.dumps(result, indent=2))
        return 0 if result.get("status") in ("completed", "budget_halted", "stopped") else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
