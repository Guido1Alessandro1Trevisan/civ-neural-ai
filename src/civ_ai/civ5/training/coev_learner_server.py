#!/usr/bin/env python3
"""3-Role Concurrent Multi-Agent League Co-Evolution Learner Server.

Trains three completely separate, independently parameterized policies concurrently
from shared Civ V headless episodes with zero gradient conflict:
  1. `major`     (`policy_major.cvnn`, 779,952 B, 7-hook 10D CivNeuralPolicyNetV2)
                 -> placed on `cuda:0` (fallback: `mps`/`cpu`)
  2. `citystate` (`policy_citystate.cvnn`, 58,160 B, 2-hook CityStatePolicyNet)
                 -> placed on `cuda:1` if >=2 GPUs else `cuda:0` (fallback: `mps`/`cpu`)
  3. `barbarian` (`policy_barbarian.cvnn`, 36,200 B, 1-hook BarbarianPolicyNet)
                 -> placed on `cuda:1` if >=2 GPUs else `cuda:0` (fallback: `mps`/`cpu`)

Key architectural properties (AlphaStar League / OpenAI Five / Asymmetric PSRO):
  - Immutable versioned checkpoints: every published version is stored immutably
    on disk and in RAM so policy versions never mutate mid-episode.
  - Pre-seeded Major League Pool: loads existing `v2_iter5`, `async_v5`, `async_v10`,
    `async_v15` checkpoints + `r3_baseline`, appending new versioned checkpoints for
    all 3 roles as they train.
  - Configurable 50 / 25 / 15 / 10 matchmaking mix via `GET /match_spec`:
      * 50% `latest_coev`: latest major + latest citystate + latest barbarian
      * 25% `historical_mix`: historical league checkpoint mixtures
      * 15% `r3_baseline`: original Vox Populi r3 baseline opponents
      * 10% `hard_scenario`: Emperor/Immortal/Deity r3 or Archipelago/Pangaea stress
  - ProcessPoolExecutor(spawn) episode parser (zero GIL contention).
  - PPO policy-lag filtering (`--max-policy-lag 12` default): drops stale trajectories
    from gradient updates while keeping historical checkpoints playable as opponents.
  - Tighter major KL anchor (`--kl-coef 0.015` default) to protect 10D personality
    separation, plus separate KL anchors for citystate & barbarian policies.
  - Compute budgets (`--max-wall-minutes` and `--target-games`), turn curriculum up
    to 250-300 turns, and automatic Spot VM checkpoint resume from `work_dir`.

HTTP API (stdlib `ThreadingHTTPServer`):
  - `GET  /match_spec`                   -> JSON episode assignment (immutable IDs + SHAs)
  - `GET  /policy/<role>/<policy_id>`    -> immutable `.cvnn` bytes (`ETag`/`304` support)
  - `POST /submit_episode`               -> compressed tar with all 3 trajectory streams
  - `GET  /status`                       -> JSON telemetry for all 3 roles + league
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import contextlib
import gc
import gzip
import hashlib
import inspect
import io
import json
import math
import multiprocessing
import os
import random
import shutil
import signal
import socket
import struct
import sys
import tarfile
import tempfile
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_SRC_ROOT = Path(__file__).resolve().parents[3]
_REPO_ROOT = _SRC_ROOT.parent if _SRC_ROOT.name == "src" else _SRC_ROOT
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from civ_ai.civ5.training.impala_utils import (
    EXPECTED_CVNN_BYTES as EXPECTED_MAJOR_BYTES,
    ParsedGame,
    _extract_game_asi_stats,
    compute_rolling_asi,
    parse_games_curriculum,
    serialize_cvnn_v2_bytes,
    turns_for_games,
)
from civ_ai.civ5.models.minors_coev import (
    EXPECTED_BARB_BYTES,
    EXPECTED_CS_BYTES,
    MAX_CANDS as MINOR_MAX_CANDS,
    ROLE_BARBARIAN,
    ROLE_CITY_STATE,
    BarbarianPolicyNet,
    CityStatePolicyNet,
    CoEvRolePolicyNet,
    D_C as MINOR_D_C,
    D_S as MINOR_D_S,
    MinorTrajRecord,
    compute_role_returns,
    export_cvnn_role,
    load_cvnn_role,
    parse_cs_survival_from_csvs,
    read_minor_traj_bytes,
    role_hl_gauss_targets,
    serialize_cvnn_role_bytes,
)
from civ_ai.civ5.training.coev_episode_parser import (
    COEV1_MAGIC,
    CoEvParsedGame,
    ParsedCivicsStream,
    ParsedCoEvEpisode,
    ParsedDiploStream,
    ParsedEconStream,
    ParsedMajorTraj,
    ParsedRoleStream,
    ParsedTacticalStream,
    count_packed_traj_records as _count_packed_traj_records,
    expand_ragged_base_and_mask,
    expand_ragged_into,
    pack_episode_coev1,
    unpack_episode_coev1,
)
from civ_ai.civ5.training import dataset as ds_mod
from civ_ai.civ5.training.dataset import (
    D_C as MAJOR_D_C,
    MAX_CANDS as MAJOR_MAX_CANDS,
    compute_aux_targets_v3,
    compute_decomposed_returns_v2,
    parse_game_outcomes_v2,
    read_cvtraj_v2,
    read_cvtraj_v2_bytes,
)
from civ_ai.civ5.models.major_v2 import (
    CivNeuralPolicyNetV2,
    PlanMemoryGroup,
    build_plan_memory_group,
    export_cvnn_v2,
    pack_minibatch_plan_group,
    precompute_traj_turn_slots,
)
from civ_ai.civ5.models.major_v3 import (
    CVNN_V3_MAGIC,
    CVNN_V3_VERSION,
    D_SCENARIO_CTX,
    D_S_EMPIRE as V3_D_S_EMPIRE,
    EXPECTED_CVNN_V3_BYTES,
    CivNeuralPolicyNetV3,
    RegimeHeadV3,
    build_hook_dispatch,
    export_cvnn_v3,
    hl_gauss_targets as v3_hl_gauss_targets,
    load_cvnn_v3,
    serialize_cvnn_v3_bytes,
)
from civ_ai.civ5.training.rl_ops import (
    _safe_quantile,
    _standardize_per_hook,
    anneal_alpha,
    anneal_moda_quantile,
    explained_variance,
    load_weights_into_v2,
    masked_kl_div,
    masked_log_probs_and_entropy,
)
from civ_ai.civ5.models.tactical import (
    CAND_IDX as TACT_CAND_IDX,
    CTX_IDX as TACT_CTX_IDX,
    D_C as TACT_D_C,
    D_OUTCOME as TACT_D_OUTCOME,
    D_S as TACT_D_S,
    HEADER_STRUCT as TACT_HEADER_STRUCT,
    MAX_CANDS as TACT_MAX_CANDS,
    NUM_HOOKS as TACT_NUM_HOOKS,
    NUM_HOOKS_V1 as TACT_NUM_HOOKS_V1,
    TH3_POSITION_RERANK,
    TMNN_MAGIC,
    TMNN_VERSION,
    TMNN_VERSION_V1,
    TTR1_MAGIC,
    TacticalMicroNet,
    TacticalTrajRecord,
    load_tactical_cvnn,
    load_ttr1,
    load_ttr1_bytes,
)
from civ_ai.civ5.models.true_value_adjudicator import (
    AdjudicatorWeightsNP,
    load_adjudicator_npz,
)
from civ_ai.civ5.training.save_fork_curriculum import RootSaveRecord
from civ_ai.civ5.training.train_tactical import (
    TacticalPPOConfig,
    TacticalPPOTrainer,
    compute_tactical_reward,
)
from civ_ai.civ5.models.diplo import (
    D_C as DIPLO_D_C,
    D_OUTCOME as DIPLO_D_OUTCOME,
    D_S as DIPLO_D_S,
    D_Z as DIPLO_D_Z,
    DPNN_MAGIC,
    DPNN_VERSION,
    DTR1_MAGIC,
    MAX_CANDS as DIPLO_MAX_CANDS,
    WEIGHT_HEADER_STRUCT as DIPLO_HEADER_STRUCT,
    DiploCollabNet,
    DiploTrajRecord,
    load_diplo_cvnn,
    load_dtr1_bytes,
    load_dtr1_records,
    save_diplo_cvnn,
)
from civ_ai.civ5.training.train_diplo import (
    DiploPPOConfig,
    compute_diplo_rewards,
    ppo_update_diplo,
)
from civ_ai.civ5.models.civics import (
    CFNN_MAGIC,
    CFNN_VERSION,
    CFR1_MAGIC,
    D_C as CIVICS_D_C,
    D_OUTCOME as CIVICS_D_OUTCOME,
    D_S as CIVICS_D_S,
    D_Z as CIVICS_D_Z,
    MAX_CANDS as CIVICS_MAX_CANDS,
    WEIGHT_HEADER_STRUCT as CIVICS_HEADER_STRUCT,
    CivicsFaithNet,
    CivicsTrajRecord,
    load_cfr1_bytes,
    load_cfr1_records,
    load_civics_cvnn,
    save_civics_cvnn,
)
from civ_ai.civ5.training.train_civics import (
    CivicsPPOConfig,
    compute_civics_rewards,
    ppo_update_civics,
)
from civ_ai.civ5.models.econ import (
    D_C as ECON_D_C,
    D_OUTCOME as ECON_D_OUTCOME,
    D_S as ECON_D_S,
    D_Z as ECON_D_Z,
    ECNN_MAGIC,
    ECNN_VERSION,
    ETR1_MAGIC,
    MAX_CANDS as ECON_MAX_CANDS,
    WEIGHT_HEADER_STRUCT as ECON_HEADER_STRUCT,
    EconPolicyNet,
    EconTrajRecord,
    hl_gauss_targets as econ_hl_gauss_targets,
    load_econ_cvnn,
    load_etr1_bytes,
    save_econ_cvnn,
)
from civ_ai.civ5.training.train_econ import (
    EconTrainConfig,
    compute_econ_rewards,
)


def serialize_tactical_cvnn_bytes(model: TacticalMicroNet) -> bytes:
    return model.serialize_cvnn_bytes()


def serialize_diplo_cvnn_bytes(model: DiploCollabNet) -> bytes:
    from civ_ai.civ5.models.diplo import serialize_diplo_cvnn_bytes as _ser_diplo
    return _ser_diplo(model)


def serialize_civics_cvnn_bytes(model: CivicsFaithNet) -> bytes:
    hdr = CIVICS_HEADER_STRUCT.pack(
        CFNN_MAGIC,
        CFNN_VERSION,
        model.num_hooks,
        model.d_s,
        model.d_z,
        model.d_c,
        model.d_h,
        model.d_p,
        0,
    )
    return hdr + model.pack_actor_weights().astype("<f4").tobytes()


def serialize_econ_cvnn_bytes(model: EconPolicyNet) -> bytes:
    hdr = ECON_HEADER_STRUCT.pack(
        ECNN_MAGIC,
        ECNN_VERSION,
        model.num_hooks,
        model.d_s,
        model.d_z,
        model.d_c,
        model.d_h,
        model.d_p,
        0,
    )
    return hdr + model.pack_actor_weights().astype("<f4").tobytes()


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    m = model
    while hasattr(m, "_orig_mod") or hasattr(m, "module"):
        m = m._orig_mod if hasattr(m, "_orig_mod") else m.module
    return m


def _to_dev(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Transfer a CPU tensor to `device` via PyTorch's caching staging buffer (no dynamic pin_memory locks)."""
    return t.to(device)


def _to_dev_pinned(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Async pinned H2D DMA transfer on CUDA; direct transfer on CPU/MPS."""
    if device.type == "cuda" and t.device.type == "cpu" and t.numel() > 0:
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


def _filter_sd_with_support_guard(
    sd: Dict[str, torch.Tensor],
    cur_sd: Dict[str, torch.Tensor],
) -> Tuple[Dict[str, torch.Tensor], bool]:
    """Filter state_dict by matching keys/shapes while guarding against changed HL-Gauss support ranges."""
    skip_keys: set = set()
    sup_changed = False
    for sup_k, head_prefs in (
        ("value_head.supports", ("value_head.v_out.",)),
        ("value_head.hl_head.supports", ("value_head.hl_head.logits_proj.", "value_head.hl_head.edges")),
        ("value_head.hl_head.edges", ("value_head.hl_head.logits_proj.", "value_head.hl_head.supports")),
        ("value_head.win_supports", ("value_head.v_win.",)),
        ("value_head.shape_supports", ("value_head.v_shape.",)),
    ):
        if sup_k in sd and sup_k in cur_sd:
            if sd[sup_k].shape != cur_sd[sup_k].shape or not bool(
                torch.allclose(sd[sup_k].float().cpu(), cur_sd[sup_k].float().cpu(), atol=1e-4)
            ):
                sup_changed = True
                skip_keys.add(sup_k)
                for pref in head_prefs:
                    for k in cur_sd:
                        if k == pref or k.startswith(pref):
                            skip_keys.add(k)
    filtered = {
        k: v
        for k, v in sd.items()
        if k not in skip_keys and k in cur_sd and cur_sd[k].shape == v.shape
    }
    return filtered, sup_changed


def _load_pt_or_cvnn(model: torch.nn.Module, path: str, device: torch.device, cvnn_loader: Any) -> None:
    p = Path(path)
    if p.suffix == ".pt":
        ck = torch.load(p, map_location=device, weights_only=False)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        cur_sd = model.state_dict()
        filtered, _ = _filter_sd_with_support_guard(sd, cur_sd)
        model.load_state_dict(filtered, strict=False)
        # Automatic v1 (3-hook) -> v2 (4-hook) tactical .pt warm-start for beta[0..2] + beta[3]=0.20
        if (
            isinstance(model, TacticalMicroNet)
            and "beta" in sd
            and sd["beta"].ndim == 1
            and int(sd["beta"].shape[0]) == TACT_NUM_HOOKS_V1
            and int(model.beta.shape[0]) == TACT_NUM_HOOKS
        ):
            with torch.no_grad():
                model.beta[:TACT_NUM_HOOKS_V1].copy_(sd["beta"].to(device=model.beta.device, dtype=model.beta.dtype))
                model.beta[TACT_NUM_HOOKS_V1:].fill_(0.20)
    else:
        cvnn_loader(model, str(p))

DEFAULT_MAPS = ("Continents.lua", "Archipelago.lua", "Pangaea.lua")
HARD_STRESS_MAPS = ("Archipelago.lua", "Pangaea.lua")
HARD_HANDICAPS = ("HANDICAP_EMPEROR", "HANDICAP_IMMORTAL", "HANDICAP_DEITY")
DEFAULT_HARD_SCENARIOS = (
    "HANDICAP_KING:25",
    "HANDICAP_KING:50",
    "HANDICAP_KING:75",
    "HANDICAP_KING:100",
    "HANDICAP_EMPEROR:50",
)
DYNAMIC_HANDICAP_LADDER: Tuple[Tuple[str, int], ...] = (
    ("HANDICAP_KING", 25),
    ("HANDICAP_KING", 50),
    ("HANDICAP_KING", 75),
    ("HANDICAP_KING", 100),
    ("HANDICAP_EMPEROR", 25),
    ("HANDICAP_EMPEROR", 50),
    ("HANDICAP_EMPEROR", 75),
    ("HANDICAP_EMPEROR", 100),
    ("HANDICAP_IMMORTAL", 25),
    ("HANDICAP_IMMORTAL", 50),
    ("HANDICAP_IMMORTAL", 75),
    ("HANDICAP_IMMORTAL", 100),
    ("HANDICAP_DEITY", 25),
    ("HANDICAP_DEITY", 50),
    ("HANDICAP_DEITY", 75),
    ("HANDICAP_DEITY", 100),
)
DEFAULT_BOSS_RAID_RUNGS = (
    "EMPEROR:100",
    "IMMORTAL:75",
    "IMMORTAL:100",
    "DEITY:50",
    "DEITY:100",
)
ERA_SHIFT_POOL: Tuple[str, ...] = (
    "ERA_CLASSICAL",
    "ERA_MEDIEVAL",
    "ERA_RENAISSANCE",
    "ERA_INDUSTRIAL",
)
ERA_TURN_CAPS: Dict[str, int] = {
    "ERA_CLASSICAL": 150,
    "ERA_MEDIEVAL": 150,
    "ERA_RENAISSANCE": 150,
    "ERA_INDUSTRIAL": 120,
}
ERA_TO_NORM: Dict[str, float] = {
    "": 0.0,
    "ERA_ANCIENT": 0.0,
    "ERA_CLASSICAL": 0.25,
    "ERA_MEDIEVAL": 0.50,
    "ERA_RENAISSANCE": 0.75,
    "ERA_INDUSTRIAL": 1.0,
}
R3_BASELINE_ID = "r3_baseline"
SHARP_ARCHETYPE_NAMES: Tuple[str, ...] = (
    "Warmonger",
    "ScienceTurtle",
    "WonderCulture",
    "DiploPatron",
    "NavalRaider",
    "WideExpander",
    "OpportunistBackstabber",
    "DefensiveFortress",
    "FaithZealot",
)
_BUCKET_TO_ID: Dict[str, int] = {
    "latest_coev": 0,
    "historical_mix": 1,
    "r3_baseline": 2,
    "hard_scenario": 3,
    "boss_raid": 4,
    "save_fork_grpo": 5,
}


def _is_game_asymmetric(game: Any) -> bool:
    """True for hard_scenario, boss_raid, or Hard save_fork_grpo (scenario_ctx[2] > 0)."""
    bucket = str(getattr(game, "match_type", None) or getattr(game, "bucket", "latest_coev") or "latest_coev")
    if bucket in ("hard_scenario", "boss_raid"):
        return True
    if bucket == "save_fork_grpo":
        sc = getattr(game, "scenario_ctx", None)
        if sc is not None and len(sc) > 2 and float(sc[2]) > 0.0:
            return True
    return False


def apply_save_fork_grpo_blend(
    adv_w_np: np.ndarray,
    game_idx_np: np.ndarray,
    pid_np: np.ndarray,
    turn_np: np.ndarray,
    term_r_win_np: np.ndarray,
    fork_group_idx_np: np.ndarray,
    game_max_turn_np: np.ndarray,
    gamma_win: float,
    grpo_weight: float = 0.70,
    anchor_only_np: Optional[np.ndarray] = None,
    min_std: float = 0.02,
    skip_low_std: bool = False,
    group_grpo_weights: Optional[Dict[int, float]] = None,
) -> Tuple[np.ndarray, int]:
    """Compute zero-variance CRN group-relative advantages for complete save-fork groups (>=2 branches).

    For each complete `(fork_group_idx >= 0, player_id)` group with `>=2` distinct branches `k`:
      `A_grpo[k] = (R_k - mean(R)) / max(std(R), 1e-6)`
      `adv_blended[t] = grpo_weight * A_grpo[k] * gamma_win^(T - t) + (1 - grpo_weight) * adv_w_vtrace[t]`
    Groups with `std(R) < min_std` (default 0.02) never amplify FP noise into +/-1.0 (when
    `skip_low_std=True`, the GRPO blend is skipped entirely so 100% of V-trace advantage is kept).
    """
    out = np.array(adv_w_np, dtype=np.float32, copy=True)
    if out.size == 0 or not np.any(fork_group_idx_np >= 0):
        return out, 0

    gw = float(gamma_win)
    w_g_default = float(grpo_weight)
    min_std_f = max(0.0, float(min_std))
    active_np = (~anchor_only_np) if anchor_only_np is not None else np.ones(out.shape[0], dtype=bool)
    n_groups_applied = 0

    uniq_fgs = np.unique(fork_group_idx_np[fork_group_idx_np >= 0])
    for fg_id in uniq_fgs.tolist():
        fg_rows = np.flatnonzero((fork_group_idx_np == fg_id) & active_np)
        if fg_rows.size == 0:
            continue
        w_g = float(group_grpo_weights.get(int(fg_id), w_g_default)) if group_grpo_weights is not None else w_g_default
        w_v = 1.0 - w_g
        uniq_pids = np.unique(pid_np[fg_rows])
        fg_applied = False
        for pid in uniq_pids.tolist():
            p_rows = fg_rows[pid_np[fg_rows] == pid]
            uniq_gs = np.unique(game_idx_np[p_rows])
            if uniq_gs.size < 2:
                continue
            branch_rows: List[Tuple[int, np.ndarray]] = []
            r_vals: List[float] = []
            for gi in uniq_gs.tolist():
                g_rows = p_rows[game_idx_np[p_rows] == gi]
                if g_rows.size == 0:
                    continue
                branch_rows.append((gi, g_rows))
                r_vals.append(float(np.mean(term_r_win_np[g_rows])))
            if len(branch_rows) < 2:
                continue
            r_arr = np.asarray(r_vals, dtype=np.float64)
            mean_r = float(np.mean(r_arr))
            std_r = float(np.std(r_arr))
            if std_r < min_std_f:
                if skip_low_std:
                    continue
                a_grpo = np.zeros_like(r_arr)
            else:
                a_grpo = (r_arr - mean_r) / max(std_r, 1e-6)
            for (gi, g_rows), a_k in zip(branch_rows, a_grpo.tolist()):
                t_max_g = max(int(game_max_turn_np[gi]), int(turn_np[g_rows].max()))
                dt = np.maximum(0, t_max_g - turn_np[g_rows])
                grpo_step = float(a_k) * np.power(gw, dt, dtype=np.float64)
                out[g_rows] = (w_g * grpo_step + w_v * out[g_rows].astype(np.float64)).astype(np.float32)
            fg_applied = True
        if fg_applied:
            n_groups_applied += 1
    return out, n_groups_applied


_HANDICAP_STRENGTH_KNOTS: Dict[str, Tuple[float, float, float]] = {
    # handicap -> (val_at_0pct, val_at_50pct, val_at_100pct)
    "HANDICAP_SETTLER": (0.0, 0.0, 0.0),
    "HANDICAP_CHIEFTAIN": (0.0, 0.0, 0.0),
    "HANDICAP_WARLORD": (0.0, 0.0, 0.0),
    "HANDICAP_PRINCE": (0.0, 0.0, 0.0),
    "HANDICAP_KING": (0.0, 0.15, 0.30),
    "HANDICAP_EMPEROR": (0.30, 0.40, 0.50),
    "HANDICAP_IMMORTAL": (0.50, 0.62, 0.75),
    "HANDICAP_DEITY": (0.75, 0.87, 1.00),
}

TARGET_HOOK_PI_SHARES: Tuple[float, ...] = (0.28, 0.18, 0.12, 0.14, 0.10, 0.13, 0.05)
TARGET_HOOK_V_SHARES: Tuple[float, ...] = (0.26, 0.16, 0.10, 0.15, 0.13, 0.14, 0.06)


def _handicap_to_strength(handicap: str, handicap_pct: int = 100) -> float:
    """Map (opp_handicap, handicap_pct) to continuous handicap_strength in [0.0, 1.0]."""
    h = str(handicap or "HANDICAP_PRINCE").strip().upper()
    if not h.startswith("HANDICAP_"):
        h = f"HANDICAP_{h}"
    v0, v50, v100 = _HANDICAP_STRENGTH_KNOTS.get(h, (0.0, 0.0, 0.0))
    pct = max(0.0, min(100.0, float(handicap_pct)))
    if pct <= 50.0:
        val = v0 + (v50 - v0) * (pct / 50.0)
    else:
        val = v50 + (v100 - v50) * ((pct - 50.0) / 50.0)
    return float(max(0.0, min(1.0, val)))


def _build_scenario_ctx(
    bucket: str,
    era: str = "",
    max_turns: int = 150,
    handicap: str = "HANDICAP_PRINCE",
    handicap_pct: int = 100,
) -> np.ndarray:
    """Build training-only 4-float critic context: [is_boss_raid, is_3v3_hard, handicap_strength, max_turns_norm]."""
    del era  # Wave 8: slot 2 carries continuous handicap_strength instead of dead start_era_norm
    h_str = _handicap_to_strength(handicap, handicap_pct)
    turns_norm = min(max(float(max_turns) / 300.0, 0.0), 1.5)
    return np.array(
        [
            1.0 if bucket == "boss_raid" else 0.0,
            1.0 if bucket == "hard_scenario" else 0.0,
            h_str,
            turns_norm,
        ],
        dtype=np.float32,
    )


def _parse_reset_hooks(raw: Optional[str], num_hooks: int = 7) -> List[int]:
    """Parse comma-separated hook indices (e.g. '0,4' or '0,4,6') for surgical head reset."""
    if not raw:
        return []
    out: List[int] = []
    seen = set()
    for tok in str(raw).split(","):
        s = tok.strip()
        if not s:
            continue
        h = int(s)
        if not (0 <= h < num_hooks):
            raise ValueError(f"--reset-hooks index {h} out of range (0..{num_hooks - 1})")
        if h not in seen:
            seen.add(h)
            out.append(h)
    return out


def reset_major_hooks(
    model: torch.nn.Module,
    hook_indices: Sequence[int],
    beta_val: float = 0.55,
) -> List[int]:
    """Surgically re-initialize specified HookHeadV3/HookHead modules matching HookHeadV3.__init__
    (kaiming_uniform_(relu) on cand_proj/pair_proj, orthogonal_(gain=0.1) on out_proj) and set
    beta[h] = beta_val (>= BETA_MIN=0.5), leaving trunk, plan_gru, civ_emb, film_proj, cand_attn,
    value_head, and all other hooks untouched."""
    if not hook_indices:
        return []
    hooks = getattr(model, "hooks", None)
    if hooks is None:
        return []
    n_hooks = len(hooks)
    reset_done: List[int] = []
    with torch.no_grad():
        for h in hook_indices:
            h_i = int(h)
            if not (0 <= h_i < n_hooks):
                raise ValueError(f"Hook index {h_i} out of range (0..{n_hooks - 1})")
            head = hooks[h_i]
            for name, mod in head.named_modules():
                if isinstance(mod, torch.nn.Linear):
                    if name == "out_proj" or mod.out_features == 1:
                        torch.nn.init.orthogonal_(mod.weight, gain=0.1)
                    else:
                        torch.nn.init.kaiming_uniform_(mod.weight, a=0.0, nonlinearity="relu")
                    if mod.bias is not None:
                        torch.nn.init.zeros_(mod.bias)
                elif (
                    hasattr(mod, "weight")
                    and isinstance(mod.weight, torch.nn.Parameter)
                    and mod.weight.ndim == 1
                ):
                    torch.nn.init.ones_(mod.weight)
                    if hasattr(mod, "bias") and isinstance(mod.bias, torch.nn.Parameter):
                        torch.nn.init.zeros_(mod.bias)
            beta_param = getattr(model, "beta", None)
            if isinstance(beta_param, torch.nn.Parameter) and h_i < int(beta_param.numel()):
                beta_param[h_i].fill_(float(beta_val))
            reset_done.append(h_i)
    return reset_done


def _compute_civ_emb_parseval_loss(raw_major: torch.nn.Module) -> torch.Tensor:
    """Lightweight Parseval orthogonality penalty ||W_c^T W_c - I||_F^2 on column-normalized civ_emb."""
    civ_emb = getattr(raw_major, "civ_emb", None)
    if civ_emb is None or not hasattr(civ_emb, "weight"):
        return torch.zeros((), dtype=torch.float32)
    w = civ_emb.weight.float()
    w_norm = F.normalize(w, p=2, dim=0, eps=1e-6)
    gram = w_norm.T @ w_norm
    eye = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
    return (gram - eye).pow(2).sum()


def _compute_target_budget_hook_weights(
    hook_id: torch.Tensor,
    anchor_only: Optional[torch.Tensor] = None,
    num_hooks: int = 7,
    is_asym: Optional[torch.Tensor] = None,
    old_ent_norm: Optional[torch.Tensor] = None,
    k_valid: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-row (w_pi, w_v) Target-Budget Hook Weights (0.0 on anchor_only, mean 1.0 on active).

    When `is_asym` is supplied, enforces a minimum bucket weight floor so `hard_scenario + boss_raid`
    receive at least `min(0.25, actual_hard_share * 2.0)` of `pi_loss` weight whenever present.
    Wave 11 Unbiased State-Only Decision-Importance Weighting:
      - When `k_valid` is supplied, zeros `w_pi` on forced 1-candidate rows (`k_valid <= 1`) while
        leaving `w_v` completely untouched.
      - When `old_ent_norm` is supplied (detached `H(pi_old) / log(max(K_valid, 2))` from unscaled
        logits), multiplies `w_pi` by per-hook mean-normalized `(1.0 + 0.40 * (old_ent_norm - 0.5)).clamp(0.6, 1.8)`
        (strictly state-only => zero policy-gradient bias while preserving exact hook shares).
    """
    dev = hook_id.device
    n = int(hook_id.shape[0])
    if n == 0:
        z = torch.empty(0, dtype=torch.float32, device=dev)
        return z, z
    active_v = (~anchor_only) if anchor_only is not None else torch.ones(n, dtype=torch.bool, device=dev)
    n_act_v = int(active_v.sum().item())
    if n_act_v == 0:
        z = torch.zeros(n, dtype=torch.float32, device=dev)
        return z, z
    active_pi = active_v & (k_valid.to(device=dev) > 1) if k_valid is not None else active_v
    n_act_pi = int(active_pi.sum().item())

    h_idx = hook_id.long().clamp(0, num_hooks - 1)
    counts_v = torch.bincount(h_idx[active_v], minlength=num_hooks).float()
    present_v = counts_v > 0.0
    p_v_raw = torch.tensor(TARGET_HOOK_V_SHARES[:num_hooks], dtype=torch.float32, device=dev)
    if p_v_raw.numel() < num_hooks:
        pad = torch.full((num_hooks - p_v_raw.numel(),), 1.0 / float(num_hooks), dtype=torch.float32, device=dev)
        p_v_raw = torch.cat([p_v_raw, pad], dim=0)
    p_v_eff = torch.where(present_v, p_v_raw, torch.zeros_like(p_v_raw))
    p_v_eff = p_v_eff / p_v_eff.sum().clamp(min=1e-8)
    raw_v = p_v_eff * float(n_act_v) / counts_v.clamp(min=1.0)
    table_v = torch.where(present_v, torch.clamp(raw_v, min=0.25, max=8.0), torch.zeros_like(raw_v))
    w_v = torch.where(active_v, table_v[h_idx], torch.zeros(n, dtype=torch.float32, device=dev))
    w_v = w_v / w_v[active_v].mean().clamp(min=1e-8)

    if n_act_pi == 0:
        return torch.zeros(n, dtype=torch.float32, device=dev), w_v

    counts_pi = torch.bincount(h_idx[active_pi], minlength=num_hooks).float()
    present_pi = counts_pi > 0.0
    p_pi_raw = torch.tensor(TARGET_HOOK_PI_SHARES[:num_hooks], dtype=torch.float32, device=dev)
    if p_pi_raw.numel() < num_hooks:
        pad = torch.full((num_hooks - p_pi_raw.numel(),), 1.0 / float(num_hooks), dtype=torch.float32, device=dev)
        p_pi_raw = torch.cat([p_pi_raw, pad], dim=0)
    p_pi_eff = torch.where(present_pi, p_pi_raw, torch.zeros_like(p_pi_raw))
    p_pi_eff = p_pi_eff / p_pi_eff.sum().clamp(min=1e-8)
    raw_pi = p_pi_eff * float(n_act_pi) / counts_pi.clamp(min=1.0)
    table_pi = torch.where(present_pi, torch.clamp(raw_pi, min=0.15, max=15.0), torch.zeros_like(raw_pi))
    w_pi = torch.where(active_pi, table_pi[h_idx], torch.zeros(n, dtype=torch.float32, device=dev))

    if old_ent_norm is not None:
        imp_raw = (1.0 + 0.40 * (old_ent_norm.to(device=dev, dtype=torch.float32).detach() - 0.5)).clamp(0.6, 1.8)
        imp_act = torch.where(active_pi, imp_raw, torch.zeros_like(imp_raw))
        h_sum = torch.zeros(num_hooks, dtype=torch.float32, device=dev)
        h_sum.scatter_add_(0, h_idx, imp_act)
        h_mean = torch.where(present_pi, h_sum / counts_pi.clamp(min=1.0), torch.ones_like(counts_pi))
        imp_norm = imp_raw / h_mean[h_idx].clamp(min=1e-8)
        w_pi = torch.where(active_pi, w_pi * imp_norm, torch.zeros_like(w_pi))

    if is_asym is not None:
        asym_b = is_asym.to(device=dev, dtype=torch.bool)
        hard_f = (active_pi & asym_b).float()
        fair_f = (active_pi & (~asym_b)).float()
        n_hard_t = hard_f.sum()
        n_fair_t = fair_f.sum()
        has_both = (n_hard_t > 0.0) & (n_fair_t > 0.0)
        actual_hard_share = n_hard_t / float(n_act_pi)
        min_hard_share = torch.clamp(actual_hard_share * 2.0, max=0.25)
        w_hard_sum = (w_pi * hard_f).sum()
        w_fair_sum = (w_pi * fair_f).sum()
        w_tot = (w_hard_sum + w_fair_sum).clamp(min=1e-8)
        cur_hard_share = w_hard_sum / w_tot
        need_boost = has_both & (cur_hard_share < min_hard_share)
        scale_h = (min_hard_share * w_tot) / w_hard_sum.clamp(min=1e-8)
        scale_f = ((1.0 - min_hard_share) * w_tot) / w_fair_sum.clamp(min=1e-8)
        boosted = torch.where(hard_f > 0.5, w_pi * scale_h, torch.where(fair_f > 0.5, w_pi * scale_f, w_pi))
        w_pi = torch.where(need_boost, boosted, w_pi)
    w_pi = w_pi / w_pi[active_pi].mean().clamp(min=1e-8)
    return w_pi, w_v


def _hl_gauss_cvar(
    logits: torch.Tensor,
    supports: torch.Tensor,
    alpha: float = 0.25,
) -> torch.Tensor:
    """Exact discrete CVaR_alpha(Z) from K-atom HL-Gauss categorical value logits [B, K]."""
    a = max(1e-6, min(1.0, float(alpha)))
    with torch.amp.autocast(device_type=logits.device.type, enabled=False):
        probs = F.softmax(logits.float(), dim=-1)
        sup = supports.to(device=probs.device, dtype=torch.float32)
        cdf = torch.cumsum(probs, dim=-1)
        cdf_prev = cdf - probs
        tail_mass = (torch.clamp(cdf, max=a) - cdf_prev).clamp(min=0.0)
        return (tail_mass * sup.unsqueeze(0)).sum(dim=-1) / tail_mass.sum(dim=-1).clamp(min=1e-8)


def _compute_weighted_aux_loss(
    aux_out: Dict[str, torch.Tensor],
    w_aux: torch.Tensor,
    target_state_delta: Optional[torch.Tensor] = None,
    target_horizon_returns: Optional[torch.Tensor] = None,
    target_z: Optional[torch.Tensor] = None,
    state_delta_mask: Optional[torch.Tensor] = None,
    horizon_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Per-turn weighted DenseAuxHeadV3 loss (w_aux = 1/count(g,p,t) normalized to mean 1.0)."""
    w = w_aux.float()
    losses: List[torch.Tensor] = []
    if target_state_delta is not None:
        per_elem = F.smooth_l1_loss(
            aux_out["next_state_delta"].float(),
            target_state_delta.float(),
            reduction="none",
        ).mean(dim=-1)
        vm = w * state_delta_mask.float() if state_delta_mask is not None else w
        denom = vm.sum()
        losses.append(
            torch.where(
                denom > 0.0,
                (per_elem * vm).sum() / denom.clamp(min=1e-8),
                per_elem.sum() * 0.0,
            )
        )
    if target_horizon_returns is not None:
        per_h = F.smooth_l1_loss(
            aux_out["horizon_returns"].float(),
            target_horizon_returns.float(),
            reduction="none",
        )
        hm = w.unsqueeze(-1) * horizon_mask.float() if horizon_mask is not None else w.unsqueeze(-1).expand_as(per_h)
        denom = hm.sum()
        losses.append(
            torch.where(
                denom > 0.0,
                (per_h * hm).sum() / denom.clamp(min=1e-8),
                per_h.sum() * 0.0,
            )
        )
    if target_z is not None:
        per_z = (aux_out["z_recon"].float() - target_z.float()).pow(2).mean(dim=-1)
        denom_z = w.sum()
        losses.append(
            0.25
            * torch.where(
                denom_z > 0.0,
                (per_z * w).sum() / denom_z.clamp(min=1e-8),
                per_z.sum() * 0.0,
            )
        )
    if not losses:
        return aux_out["next_state_delta"].sum() * 0.0
    return sum(losses)


def _compute_regime_head_loss(
    raw_major: torch.nn.Module,
    aux_out: Optional[Dict[str, torch.Tensor]],
    s_mb: torch.Tensor,
    m_mb: torch.Tensor,
    z_mb: torch.Tensor,
    civ_mb: torch.Tensor,
    turn_mb: torch.Tensor,
    handicap_strength_mb: torch.Tensor,
    extra_valid_mask: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Training-only regime_head loss: BCE-with-logits against `handicap_strength` masked to turn >= 15."""
    regime_pred: Optional[torch.Tensor] = None
    if aux_out is not None:
        if "regime_logit" in aux_out:
            regime_pred = aux_out["regime_logit"]
        elif "regime_pred" in aux_out:
            regime_pred = aux_out["regime_pred"]
        elif "regime" in aux_out:
            regime_pred = aux_out["regime"]
    if regime_pred is None:
        regime_head = getattr(raw_major, "regime_head", None)
        if regime_head is None:
            return None
        d_m = int(getattr(raw_major, "d_m", m_mb.shape[-1]))
        d_h = int(getattr(raw_major, "d_h", 224))
        d_s = int(getattr(raw_major, "d_s", s_mb.shape[-1]))
        in_dim: Optional[int] = getattr(regime_head, "in_features", None)
        if in_dim is None:
            in_dim = getattr(regime_head, "d_in", None)
        if in_dim is None:
            for sub in regime_head.modules():
                if isinstance(sub, torch.nn.Linear):
                    in_dim = int(sub.in_features)
                    break
        sig_params = [
            p
            for p in inspect.signature(regime_head.forward).parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if len(sig_params) >= 2:
            e_civ_mb = raw_major.lookup_civ_emb(civ_mb)
            h_s_mb = raw_major.encode_state(s_mb, m_mb, z_mb, e_civ_mb)
            regime_pred = regime_head(h_s_mb, m_mb)
        elif in_dim == d_m:
            regime_pred = regime_head(m_mb)
        elif in_dim == d_h:
            e_civ_mb = raw_major.lookup_civ_emb(civ_mb)
            h_s_mb = raw_major.encode_state(s_mb, m_mb, z_mb, e_civ_mb)
            regime_pred = regime_head(h_s_mb)
        elif in_dim == d_h + d_m:
            e_civ_mb = raw_major.lookup_civ_emb(civ_mb)
            h_s_mb = raw_major.encode_state(s_mb, m_mb, z_mb, e_civ_mb)
            regime_pred = regime_head(torch.cat([h_s_mb, m_mb], dim=-1))
        elif in_dim == d_s + d_m:
            regime_pred = regime_head(torch.cat([s_mb, m_mb], dim=-1))
        else:
            regime_pred = regime_head(m_mb)
    if regime_pred.ndim >= 2 and regime_pred.shape[-1] == 1:
        regime_pred = regime_pred.squeeze(-1)
    vm = (turn_mb >= 15)
    if extra_valid_mask is not None:
        vm = vm & (extra_valid_mask > 0.5)
    return RegimeHeadV3.compute_loss(
        regime_pred,
        handicap_strength_mb,
        valid_mask=vm,
    )


def _random_k_mask(rng: random.Random, num_civs: int, k: int) -> int:
    """Randomly pick `k` distinct seats out of `num_civs` as a bitmask."""
    n = max(1, int(num_civs))
    k_eff = max(1, min(n, int(k)))
    mask = 0
    for seat in rng.sample(range(n), k_eff):
        mask |= (1 << seat)
    return mask


def _random_half_mask(rng: random.Random, num_civs: int) -> int:
    """Randomly pick `half` distinct seats out of `num_civs` so learner seats are never fixed to 0..half-1."""
    n = max(1, int(num_civs))
    return _random_k_mask(rng, n, max(1, n // 2))


def _sample_ffa_seat_count(rng: random.Random, num_civs: int) -> int:
    """Mixed 6-FFA lobby seat count: 40% 1v5, 35% 2v4, 25% 3v3 (clamped for smaller lobbies)."""
    n = max(2, int(num_civs))
    half = max(1, n // 2)
    u = rng.random()
    if u < 0.40:
        k = 1
    elif u < 0.75:
        k = min(2, max(1, n - 1))
    else:
        k = min(3, half)
    return max(1, min(n - 1, k))


def _sample_hard_seat_count(rng: random.Random, num_civs: int) -> int:
    """Hard-scenario 6-FFA lobby seat count: 50% 3v3, 30% 2v4, 20% 1v5 (clamped for smaller lobbies)."""
    n = max(2, int(num_civs))
    half = max(1, n // 2)
    u = rng.random()
    if u < 0.50:
        k = min(3, half)
    elif u < 0.80:
        k = min(2, max(1, n - 1))
    else:
        k = 1
    return max(1, min(n - 1, k))


def _hl_gauss_weighted_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    supports: torch.Tensor,
    sigma: float,
    weights_norm: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Per-sample HL-Gauss cross-entropy weighted by normalized `weights_norm` (sum == 1)."""
    with torch.amp.autocast(device_type=logits.device.type, enabled=False):
        target_probs = v3_hl_gauss_targets(y, supports, sigma)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        ce = -(target_probs * log_probs).sum(dim=-1)
        if weights_norm is not None:
            return (weights_norm.float() * ce).sum()
        return ce.mean()


def _standardize_per_hook_fast(
    vals: torch.Tensor,
    hook_id: torch.Tensor,
    num_hooks: int = 7,
) -> torch.Tensor:
    """Vectorized per-hook standardization using scatter_add_ (zero Python loops / GPU syncs)."""
    if vals.numel() == 0:
        return torch.zeros_like(vals)
    stat_dtype = torch.float32 if vals.device.type == "mps" else torch.float64
    vf = vals.to(dtype=stat_dtype)
    h_idx = hook_id.long()
    cnt = torch.zeros(num_hooks, dtype=stat_dtype, device=vals.device)
    s1 = torch.zeros(num_hooks, dtype=stat_dtype, device=vals.device)
    s2 = torch.zeros(num_hooks, dtype=stat_dtype, device=vals.device)
    cnt.scatter_add_(0, h_idx, torch.ones_like(vf))
    s1.scatter_add_(0, h_idx, vf)
    s2.scatter_add_(0, h_idx, vf * vf)
    safe_cnt = cnt.clamp(min=1.0)
    mean = s1 / safe_cnt
    var = (s2 / safe_cnt - mean * mean).clamp(min=0.0)
    std = torch.sqrt(var) + 1e-8
    out = ((vf - mean[h_idx]) / std[h_idx]).to(dtype=vals.dtype)
    return torch.where(cnt[h_idx] > 0.0, out, torch.zeros_like(out))


def _standardize_per_bucket_and_hook(
    vals: torch.Tensor,
    hook_id: torch.Tensor,
    bucket_id: torch.Tensor,
    device: torch.device,
    num_hooks: int = 7,
    num_buckets: int = 5,
    multi_bucket: Optional[bool] = None,
) -> torch.Tensor:
    """Vectorized zero-sync standardization of advantages per (matchmaking bucket, hook) with strict
    3-regime isolation:
      - Regime 0 (Fair buckets `bucket_id < 3`: latest_coev, historical_mix, r3_baseline):
        zero-mean unit-std per `(bucket, hook)`, falling back ONLY to `(Fair, hook)`.
      - Regime 1 (Asym/Hard buckets `bucket_id in {3, 4}`: hard_scenario, boss_raid):
        RMS scaling (NO mean subtraction, so all-loss Hard batches stay negative!), falling back
        ONLY to `(Hard/Boss, hook)` or `(bucket_id)`.
      - Regime 2 (Save-Fork CRN GRPO `bucket_id == 5`: save_fork_grpo):
        RMS scaling isolated in its own regime, falling back ONLY to `(save_fork_grpo, hook)` or `(bucket_id)` —
        NEVER pooling Fair + Hard + Save-Fork stats!
    """
    if vals.numel() == 0:
        return torch.zeros_like(vals)
    n_hooks = max(7, int(num_hooks))
    n_buckets = max(len(_BUCKET_TO_ID), int(num_buckets))
    stat_dtype = torch.float32 if vals.device.type == "mps" else torch.float64
    vf = vals.to(dtype=stat_dtype)
    b_idx = bucket_id.long().clamp(0, n_buckets - 1)
    h_idx = hook_id.long().clamp(0, n_hooks - 1)
    is_save_fork = b_idx == _BUCKET_TO_ID["save_fork_grpo"]
    is_asym = b_idx >= 3
    regime_idx = torch.where(
        is_save_fork,
        torch.full_like(b_idx, 2),
        (b_idx >= 3).long(),
    )
    ones = torch.ones_like(vf)

    # Regime-isolated (regime_idx, hook_id) stats: 3 * n_hooks cells (0=Fair, 1=Hard/Boss, 2=Save-Fork GRPO)
    rh_key = regime_idx * n_hooks + h_idx
    n_rh = 3 * n_hooks
    rh_cnt = torch.zeros(n_rh, dtype=stat_dtype, device=vals.device)
    rh_s1 = torch.zeros(n_rh, dtype=stat_dtype, device=vals.device)
    rh_s2 = torch.zeros(n_rh, dtype=stat_dtype, device=vals.device)
    rh_cnt.scatter_add_(0, rh_key, ones)
    rh_s1.scatter_add_(0, rh_key, vf)
    rh_s2.scatter_add_(0, rh_key, vf * vf)
    rh_safe = rh_cnt.clamp(min=1.0)
    rh_mean = rh_s1 / rh_safe
    rh_var = (rh_s2 / rh_safe - rh_mean * rh_mean).clamp(min=0.0)
    rh_std = torch.sqrt(rh_var) + 1e-8
    rh_rms = torch.sqrt(rh_s2 / rh_safe).clamp(min=1e-4)

    fair_fallback = ((vf - rh_mean[rh_key]) / rh_std[rh_key])
    fair_fallback = torch.where(rh_cnt[rh_key] > 0.0, fair_fallback, torch.zeros_like(fair_fallback))

    # Per-bucket stats (for Asym bucket-only fallback and count gate)
    b_cnt = torch.zeros(n_buckets, dtype=stat_dtype, device=vals.device)
    b_s2 = torch.zeros(n_buckets, dtype=stat_dtype, device=vals.device)
    b_cnt.scatter_add_(0, b_idx, ones)
    b_s2.scatter_add_(0, b_idx, vf * vf)
    b_rms = torch.sqrt(b_s2 / b_cnt.clamp(min=1.0)).clamp(min=1e-4)

    asym_rh_norm = vf / rh_rms[rh_key]
    asym_b_norm = vf / b_rms[b_idx]
    asym_fallback = torch.where(rh_cnt[rh_key] >= 8.0, asym_rh_norm, asym_b_norm)
    fallback = torch.where(is_asym, asym_fallback, fair_fallback)

    if multi_bucket is False:
        return fallback.to(dtype=vals.dtype)

    bh_key = b_idx * n_hooks + h_idx
    n_cells = n_buckets * n_hooks
    bh_cnt = torch.zeros(n_cells, dtype=stat_dtype, device=vals.device)
    bh_s1 = torch.zeros(n_cells, dtype=stat_dtype, device=vals.device)
    bh_s2 = torch.zeros(n_cells, dtype=stat_dtype, device=vals.device)
    bh_cnt.scatter_add_(0, bh_key, ones)
    bh_s1.scatter_add_(0, bh_key, vf)
    bh_s2.scatter_add_(0, bh_key, vf * vf)

    safe_cnt = bh_cnt.clamp(min=1.0)
    bh_mean = bh_s1 / safe_cnt
    bh_var = (bh_s2 / safe_cnt - bh_mean * bh_mean).clamp(min=0.0)
    bh_std = torch.sqrt(bh_var) + 1e-8
    bh_rms = torch.sqrt(bh_s2 / safe_cnt).clamp(min=1e-4)

    bh_norm = torch.where(
        is_asym,
        vf / bh_rms[bh_key],
        (vf - bh_mean[bh_key]) / bh_std[bh_key],
    )
    use_bh = (b_cnt[b_idx] >= 16.0) & (bh_cnt[bh_key] >= 8.0)
    return torch.where(use_bh, bh_norm, fallback).to(dtype=vals.dtype)


def _scale_rms_per_bucket_and_hook(
    vals: torch.Tensor,
    hook_id: torch.Tensor,
    bucket_id: torch.Tensor,
    device: torch.device,
    eps: float = 1e-4,
    num_hooks: int = 7,
    num_buckets: int = 5,
    multi_bucket: Optional[bool] = None,
) -> torch.Tensor:
    """Scale non-negative values (e.g. clamped UPGO advantages) by per-(bucket, hook) RMS without mean-centering."""
    if vals.numel() == 0:
        return torch.zeros_like(vals)
    n_hooks = max(7, int(num_hooks))
    n_buckets = max(len(_BUCKET_TO_ID), int(num_buckets))
    stat_dtype = torch.float32 if vals.device.type == "mps" else torch.float64
    vf = vals.to(dtype=stat_dtype)
    b_idx = bucket_id.long().clamp(0, n_buckets - 1)
    h_idx = hook_id.long().clamp(0, n_hooks - 1)
    ones = torch.ones_like(vf)

    h_cnt = torch.zeros(n_hooks, dtype=stat_dtype, device=vals.device)
    h_s2 = torch.zeros(n_hooks, dtype=stat_dtype, device=vals.device)
    h_cnt.scatter_add_(0, h_idx, ones)
    h_s2.scatter_add_(0, h_idx, vf * vf)
    h_rms = torch.sqrt(h_s2 / h_cnt.clamp(min=1.0)).clamp(min=float(eps))
    out = (vf / h_rms[h_idx]).to(dtype=vals.dtype)
    if multi_bucket is False:
        return out

    b_cnt = torch.zeros(n_buckets, dtype=stat_dtype, device=vals.device)
    b_cnt.scatter_add_(0, b_idx, ones)

    bh_key = b_idx * n_hooks + h_idx
    n_cells = n_buckets * n_hooks
    bh_cnt = torch.zeros(n_cells, dtype=stat_dtype, device=vals.device)
    bh_s2 = torch.zeros(n_cells, dtype=stat_dtype, device=vals.device)
    bh_cnt.scatter_add_(0, bh_key, ones)
    bh_s2.scatter_add_(0, bh_key, vf * vf)
    bh_rms = torch.sqrt(bh_s2 / bh_cnt.clamp(min=1.0)).clamp(min=float(eps))
    bh_scaled = (vf / bh_rms[bh_key]).to(dtype=vals.dtype)
    use_bh = (b_cnt[b_idx] >= 16.0) & (bh_cnt[bh_key] >= 8.0)
    return torch.where(use_bh, bh_scaled, out)


def _standardize_per_bucket_hook_phase(
    vals: torch.Tensor,
    hook_id: torch.Tensor,
    bucket_id: torch.Tensor,
    turn: Optional[torch.Tensor],
    device: torch.device,
    phase_id: Optional[torch.Tensor] = None,
    num_hooks: int = 7,
    num_buckets: int = 5,
    multi_bucket: Optional[bool] = None,
) -> torch.Tensor:
    """Vectorized zero-sync standardization stratified by (bucket_id, hook_id, phase_id).

    phase_id: 0 for t < 80, 1 for 80 <= t < 170, 2 for t >= 170.
    Falls back to (bucket_id, hook_id) whenever a (bucket, hook, phase) cell has < 16 samples.
    """
    if vals.numel() == 0:
        return torch.zeros_like(vals)
    n_hooks = max(7, int(num_hooks))
    n_buckets = max(len(_BUCKET_TO_ID), int(num_buckets))
    bh_fallback = _standardize_per_bucket_and_hook(
        vals, hook_id, bucket_id, device,
        num_hooks=n_hooks, num_buckets=n_buckets, multi_bucket=multi_bucket,
    )
    n_phases = 3

    stat_dtype = torch.float32 if vals.device.type == "mps" else torch.float64
    vf = vals.to(dtype=stat_dtype)
    b_idx = bucket_id.long().clamp(0, n_buckets - 1)
    h_idx = hook_id.long().clamp(0, n_hooks - 1)
    if phase_id is not None:
        p_idx = phase_id.to(device=vals.device, dtype=torch.long)
    else:
        assert turn is not None
        t_long = turn.to(device=vals.device, dtype=torch.long)
        p_idx = torch.where(
            t_long < 80,
            torch.zeros_like(t_long),
            torch.where(t_long < 170, torch.ones_like(t_long), torch.full_like(t_long, 2)),
        )
    ones = torch.ones_like(vf)

    bhp_key = (b_idx * n_hooks + h_idx) * n_phases + p_idx
    n_cells = n_buckets * n_hooks * n_phases
    cnt = torch.zeros(n_cells, dtype=stat_dtype, device=vals.device)
    s1 = torch.zeros(n_cells, dtype=stat_dtype, device=vals.device)
    s2 = torch.zeros(n_cells, dtype=stat_dtype, device=vals.device)
    cnt.scatter_add_(0, bhp_key, ones)
    s1.scatter_add_(0, bhp_key, vf)
    s2.scatter_add_(0, bhp_key, vf * vf)

    safe_cnt = cnt.clamp(min=1.0)
    mean = s1 / safe_cnt
    var = (s2 / safe_cnt - mean * mean).clamp(min=0.0)
    std = torch.sqrt(var) + 1e-8
    rms = torch.sqrt(s2 / safe_cnt).clamp(min=1e-4)
    is_asym = b_idx >= 3
    bhp_norm = torch.where(
        is_asym,
        vf / rms[bhp_key],
        (vf - mean[bhp_key]) / std[bhp_key],
    ).to(dtype=vals.dtype)
    use_bhp = cnt[bhp_key] >= 16.0
    return torch.where(use_bhp, bhp_norm, bh_fallback)


def compute_vtrace_gae(
    traj_groups: Sequence[Tuple[int, int, np.ndarray]],
    turn_np: np.ndarray,
    rw_np: np.ndarray,
    rs_np: np.ndarray,
    vw_np: np.ndarray,
    vs_np: np.ndarray,
    rho_np: np.ndarray,
    c_np: np.ndarray,
    n: int,
    gamma_g: float,
    gae_lam: float = 0.99,
    gamma_shape: Optional[float] = None,
    return_details: bool = False,
    log_ratio_np: Optional[np.ndarray] = None,
    anchor_only_np: Optional[np.ndarray] = None,
    vw_risk_np: Optional[np.ndarray] = None,
    clip_rho: Optional[float] = None,
    return_rho_pg: bool = False,
):
    """Vectorized Turn-Level Collapsed IMPALA V-trace / GAE + AlphaStar UPGO across all trajectories.

    Wave 8/9 Turn-Level V-Trace Collapse:
      - Eliminates `dt == 0` intra-turn critic chatter by collapsing unique turns `t_0 < t_1 < ... < t_M`
        (`dt >= 1`) before running the reverse V-trace/UPGO backup:
          * `V_turn = mean(V(s_i) for i in turn)`
          * `ut_rho = min(min(1.0, clip_rho), exp(mean(log_pi - log_mu)))`
          * `ut_c   = min(1.0, exp(clip(sum(log_pi - log_mu), -10, 0)))` (1 wildly off-policy step cuts trace)
      - Returns UNMULTIPLIED `adv_w`, `adv_s` (and `rho_pg` separately when `return_rho_pg=True`) so
        advantage standardization NEVER sign-flips low-`rho_pg` losing moves positive; caller multiplies
        by `rho_pg[idx]` INSIDE `pi_loss`!
      - Optional `vw_risk_np`: when supplied (e.g. CVaR_0.25 risk-aware baseline on asymmetric rows),
        computes policy advantages `adv_w` against the risk-aware value stream while keeping critic
        targets `td_vw` unbiased on `E[Z]` (`vw_np`).
      - Optional `anchor_only_np`: excludes `anchor_only` plan_gru-tick rows from V-trace backup
        (their outputs stay 0.0).
    """
    adv_w_np = np.zeros(n, dtype=np.float32)
    adv_s_np = np.zeros(n, dtype=np.float32)
    td_vw_np = np.zeros(n, dtype=np.float32)
    td_vs_np = np.zeros(n, dtype=np.float32)
    upgo_adv_np = np.zeros(n, dtype=np.float32)
    rho_pg_np = np.zeros(n, dtype=np.float32)
    if anchor_only_np is not None:
        valid_pidxs = [g[2][~anchor_only_np[g[2]]] for g in traj_groups if g[2].shape[0] > 0]
        valid_pidxs = [p for p in valid_pidxs if p.shape[0] > 0]
    else:
        valid_pidxs = [g[2] for g in traj_groups if g[2].shape[0] > 0]
    if not valid_pidxs or n == 0:
        if return_details:
            if return_rho_pg:
                return adv_w_np, adv_s_np, td_vw_np, td_vs_np, upgo_adv_np, rho_pg_np
            return adv_w_np, adv_s_np, td_vw_np, td_vs_np, upgo_adv_np
        if return_rho_pg:
            return adv_w_np, adv_s_np, rho_pg_np
        return adv_w_np, adv_s_np

    gamma_w = float(gamma_g)
    gamma_s = float(gamma_shape if gamma_shape is not None else gamma_g)

    lens = np.array([int(p.shape[0]) for p in valid_pidxs], dtype=np.int64)
    num_traj = int(lens.shape[0])
    all_idx = np.concatenate(valid_pidxs, axis=0)
    total = int(all_idx.shape[0])

    traj_id_flat = np.repeat(np.arange(num_traj, dtype=np.int64), lens)
    turns_s = turn_np[all_idx]

    # Collapse contiguous same-(traj, turn) decisions into unique turns (dt >= 1 strictly!)
    is_new_turn = np.empty(total, dtype=bool)
    is_new_turn[0] = True
    if total > 1:
        is_new_turn[1:] = (traj_id_flat[1:] != traj_id_flat[:-1]) | (turns_s[1:] != turns_s[:-1])
    turn_group_id = np.cumsum(is_new_turn, dtype=np.int64) - 1
    num_ut = int(turn_group_id[-1]) + 1
    ut_first = np.flatnonzero(is_new_turn)
    ut_counts = np.bincount(turn_group_id, minlength=num_ut).astype(np.float64)

    ut_traj = traj_id_flat[ut_first]
    ut_turn = turns_s[ut_first]
    vw_all_f64 = vw_np[all_idx].astype(np.float64, copy=False)
    vs_all_f64 = vs_np[all_idx].astype(np.float64, copy=False)
    rw_all_f64 = rw_np[all_idx].astype(np.float64, copy=False)
    rs_all_f64 = rs_np[all_idx].astype(np.float64, copy=False)

    ut_vw = np.bincount(turn_group_id, weights=vw_all_f64, minlength=num_ut) / ut_counts
    ut_vs = np.bincount(turn_group_id, weights=vs_all_f64, minlength=num_ut) / ut_counts
    ut_gw = np.bincount(turn_group_id, weights=rw_all_f64, minlength=num_ut) / ut_counts
    ut_gs = np.bincount(turn_group_id, weights=rs_all_f64, minlength=num_ut) / ut_counts

    use_risk = vw_risk_np is not None
    if use_risk:
        vw_risk_all_f64 = vw_risk_np[all_idx].astype(np.float64, copy=False)
        ut_vw_risk = np.bincount(turn_group_id, weights=vw_risk_all_f64, minlength=num_ut) / ut_counts
    else:
        vw_risk_all_f64 = vw_all_f64
        ut_vw_risk = ut_vw

    rho_v_cap = min(1.0, float(clip_rho)) if clip_rho is not None else 1.0
    if log_ratio_np is not None:
        lr_s = np.clip(log_ratio_np[all_idx].astype(np.float64, copy=False), -10.0, 10.0)
        mean_lr = np.bincount(turn_group_id, weights=lr_s, minlength=num_ut) / ut_counts
        sum_lr = np.bincount(turn_group_id, weights=lr_s, minlength=num_ut)
        ut_rho = np.minimum(rho_v_cap, np.exp(np.clip(mean_lr, -10.0, 10.0)))
        ut_c = np.minimum(1.0, np.exp(np.clip(sum_lr, -10.0, 0.0)))
    else:
        log_rho_s = np.log(np.maximum(rho_np[all_idx].astype(np.float64, copy=False), 1e-8))
        mean_log_rho = np.bincount(turn_group_id, weights=log_rho_s, minlength=num_ut) / ut_counts
        ut_rho = np.minimum(rho_v_cap, np.exp(mean_log_rho))
        log_c_s = np.log(np.maximum(c_np[all_idx].astype(np.float64, copy=False), 1e-8))
        sum_log_c = np.bincount(turn_group_id, weights=log_c_s, minlength=num_ut)
        ut_c = np.minimum(1.0, np.exp(np.clip(sum_log_c, -10.0, 0.0)))

    ut_lens = np.bincount(ut_traj, minlength=num_traj)
    ut_ends = np.cumsum(ut_lens) - 1
    ut_starts = ut_ends - ut_lens + 1
    max_ut_len = int(ut_lens.max())

    ut_dt = np.zeros(num_ut, dtype=np.int64)
    if num_ut > 1:
        ut_dt[:-1] = np.maximum(1, ut_turn[1:] - ut_turn[:-1])
    ut_dt[ut_ends] = 0

    ut_disc_w = np.power(gamma_w, ut_dt, dtype=np.float64)
    ut_disc_w[ut_ends] = 0.0
    ut_disc_s = np.power(gamma_s, ut_dt, dtype=np.float64)
    ut_disc_s[ut_ends] = 0.0

    ut_next_gw = np.zeros(num_ut, dtype=np.float64)
    ut_next_gs = np.zeros(num_ut, dtype=np.float64)
    ut_next_vw = np.zeros(num_ut, dtype=np.float64)
    ut_next_vs = np.zeros(num_ut, dtype=np.float64)
    if num_ut > 1:
        ut_next_gw[:-1] = ut_gw[1:]
        ut_next_gs[:-1] = ut_gs[1:]
        ut_next_vw[:-1] = ut_vw[1:]
        ut_next_vs[:-1] = ut_vs[1:]
    ut_next_gw[ut_ends] = 0.0
    ut_next_gs[ut_ends] = 0.0
    ut_next_vw[ut_ends] = 0.0
    ut_next_vs[ut_ends] = 0.0

    ut_rw = ut_gw - ut_disc_w * ut_next_gw
    ut_rs = ut_gs - ut_disc_s * ut_next_gs

    ut_delta_w = ut_rw + ut_disc_w * ut_next_vw - ut_vw
    ut_delta_s = ut_rs + ut_disc_s * ut_next_vs - ut_vs
    ut_rho_dw = ut_rho * ut_delta_w
    ut_rho_ds = ut_rho * ut_delta_s

    ut_lam_dt = np.power(gae_lam, ut_dt, dtype=np.float64)
    ut_disc_lam_w = ut_disc_w * ut_lam_dt
    ut_disc_lam_s = ut_disc_s * ut_lam_dt
    ut_decay_w = ut_disc_lam_w * ut_c
    ut_decay_s = ut_disc_lam_s * ut_c

    ut_row = ut_traj
    ut_col = np.arange(num_ut, dtype=np.int64) - np.repeat(ut_starts, ut_lens)

    rho_dw_2d = np.zeros((num_traj, max_ut_len), dtype=np.float64)
    rho_ds_2d = np.zeros((num_traj, max_ut_len), dtype=np.float64)
    decay_w_2d = np.zeros((num_traj, max_ut_len), dtype=np.float64)
    decay_s_2d = np.zeros((num_traj, max_ut_len), dtype=np.float64)
    step_rw_2d = np.zeros((num_traj, max_ut_len), dtype=np.float64)
    disc_w_2d = np.zeros((num_traj, max_ut_len), dtype=np.float64)
    next_vw_2d = np.zeros((num_traj, max_ut_len), dtype=np.float64)

    rho_dw_2d[ut_row, ut_col] = ut_rho_dw
    rho_ds_2d[ut_row, ut_col] = ut_rho_ds
    decay_w_2d[ut_row, ut_col] = ut_decay_w
    decay_s_2d[ut_row, ut_col] = ut_decay_s
    step_rw_2d[ut_row, ut_col] = ut_rw
    disc_w_2d[ut_row, ut_col] = ut_disc_w
    next_vw_2d[ut_row, ut_col] = ut_next_vw

    vtd_w_2d = np.empty((num_traj, max_ut_len), dtype=np.float64)
    vtd_s_2d = np.empty((num_traj, max_ut_len), dtype=np.float64)
    next_vtd_w_2d = np.empty((num_traj, max_ut_len), dtype=np.float64)
    next_vtd_s_2d = np.empty((num_traj, max_ut_len), dtype=np.float64)
    g_upgo_2d = np.empty((num_traj, max_ut_len), dtype=np.float64)

    if use_risk:
        ut_next_vw_risk = np.zeros(num_ut, dtype=np.float64)
        if num_ut > 1:
            ut_next_vw_risk[:-1] = ut_vw_risk[1:]
        ut_next_vw_risk[ut_ends] = 0.0
        ut_rho_dw_risk = ut_rho * (ut_rw + ut_disc_w * ut_next_vw_risk - ut_vw_risk)
        rho_dw_risk_2d = np.zeros((num_traj, max_ut_len), dtype=np.float64)
        rho_dw_risk_2d[ut_row, ut_col] = ut_rho_dw_risk
        next_vtd_wr_2d = np.empty((num_traj, max_ut_len), dtype=np.float64)
        vtd_wr = np.zeros(num_traj, dtype=np.float64)

    vtd_w = np.zeros(num_traj, dtype=np.float64)
    vtd_s = np.zeros(num_traj, dtype=np.float64)
    g_upgo = np.zeros(num_traj, dtype=np.float64)
    for k in range(max_ut_len - 1, -1, -1):
        next_vtd_w_2d[:, k] = vtd_w
        next_vtd_s_2d[:, k] = vtd_s
        vtd_w = rho_dw_2d[:, k] + decay_w_2d[:, k] * vtd_w
        vtd_s = rho_ds_2d[:, k] + decay_s_2d[:, k] * vtd_s
        vtd_w_2d[:, k] = vtd_w
        vtd_s_2d[:, k] = vtd_s
        g_upgo = step_rw_2d[:, k] + disc_w_2d[:, k] * np.maximum(g_upgo, next_vw_2d[:, k])
        g_upgo_2d[:, k] = g_upgo
        if use_risk:
            next_vtd_wr_2d[:, k] = vtd_wr
            vtd_wr = rho_dw_risk_2d[:, k] + decay_w_2d[:, k] * vtd_wr

    ut_vtd_w = vtd_w_2d[ut_row, ut_col]
    ut_vtd_s = vtd_s_2d[ut_row, ut_col]
    ut_next_vtd_w = next_vtd_w_2d[ut_row, ut_col]
    ut_next_vtd_s = next_vtd_s_2d[ut_row, ut_col]
    ut_v_target_w = ut_vw + ut_vtd_w
    ut_v_target_s = ut_vs + ut_vtd_s
    ut_g_upgo = g_upgo_2d[ut_row, ut_col]

    if use_risk:
        ut_next_vtd_wr = next_vtd_wr_2d[ut_row, ut_col]
        ut_boot_w = ut_rw + ut_disc_w * ut_next_vw_risk + ut_disc_lam_w * ut_next_vtd_wr
    else:
        ut_boot_w = ut_rw + ut_disc_w * ut_next_vw + ut_disc_lam_w * ut_next_vtd_w
    ut_boot_s = ut_rs + ut_disc_s * ut_next_vs + ut_disc_lam_s * ut_next_vtd_s

    rho_pg_s = rho_np[all_idx].astype(np.float64, copy=False)
    if clip_rho is not None:
        rho_pg_s = np.minimum(float(clip_rho), rho_pg_s)
    # Return unmultiplied advantages + separate rho_pg so standardization never sign-flips losing moves!
    adv_w_np[all_idx] = (ut_boot_w[turn_group_id] - vw_risk_all_f64).astype(np.float32)
    adv_s_np[all_idx] = (ut_boot_s[turn_group_id] - vs_all_f64).astype(np.float32)
    rho_pg_np[all_idx] = rho_pg_s.astype(np.float32)
    td_vw_np[all_idx] = (ut_v_target_w[turn_group_id] - vw_all_f64).astype(np.float32)
    td_vs_np[all_idx] = (ut_v_target_s[turn_group_id] - vs_all_f64).astype(np.float32)
    upgo_adv_np[all_idx] = (ut_g_upgo[turn_group_id] - vw_all_f64).astype(np.float32)
    if return_details:
        if return_rho_pg:
            return adv_w_np, adv_s_np, td_vw_np, td_vs_np, upgo_adv_np, rho_pg_np
        return adv_w_np, adv_s_np, td_vw_np, td_vs_np, upgo_adv_np
    if return_rho_pg:
        return adv_w_np, adv_s_np, rho_pg_np
    return adv_w_np, adv_s_np


def _format_handicap_rung(handicap: str, pct: int) -> str:
    h = str(handicap).upper()
    if h.startswith("HANDICAP_"):
        h = h[len("HANDICAP_"):]
    return f"{h}:{int(pct)}"


def _parse_start_rung_idx(raw: str) -> int:
    tok = str(raw or "KING:50").strip().upper()
    if ":" in tok:
        h, pct_s = tok.split(":", 1)
        h = h.strip()
        if not h.startswith("HANDICAP_"):
            h = f"HANDICAP_{h}"
        pct = int(pct_s.strip())
    else:
        h = tok if tok.startswith("HANDICAP_") else f"HANDICAP_{tok}"
        pct = 100
    target = (h, pct)
    for idx, rung in enumerate(DYNAMIC_HANDICAP_LADDER):
        if rung == target:
            return idx
    return 0


def _parse_hard_scenarios(raw: str) -> List[Tuple[str, int]]:
    out: List[Tuple[str, int]] = []
    for tok in str(raw).split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" in tok:
            h, pct_s = tok.split(":", 1)
            h = h.strip().upper()
            if not h.startswith("HANDICAP_"):
                h = f"HANDICAP_{h}"
            pct = max(0, min(200, int(pct_s.strip())))
        else:
            h = tok.upper()
            if not h.startswith("HANDICAP_"):
                h = f"HANDICAP_{h}"
            pct = 100
        out.append((h, pct))
    return out or [(s.split(":")[0], int(s.split(":")[1])) for s in DEFAULT_HARD_SCENARIOS]


def _log(*args: Any) -> None:
    print(time.strftime("[%H:%M:%S]"), "[coev-learner]", *args, file=sys.stderr, flush=True)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _select_role_devices(device_arg: str) -> Tuple[torch.device, torch.device]:
    """Place major on cuda:0 and minor roles (CS+Barb) on cuda:1 when >=2 GPUs exist."""
    if device_arg == "cuda" or (device_arg == "auto" and torch.cuda.is_available()):
        n_gpu = torch.cuda.device_count()
        if n_gpu >= 2:
            return torch.device("cuda:0"), torch.device("cuda:1")
        return torch.device("cuda:0"), torch.device("cuda:0")
    if device_arg == "mps" or (device_arg == "auto" and torch.backends.mps.is_available()):
        dev = torch.device("mps")
        return dev, dev
    dev = torch.device("cpu")
    return dev, dev


# ---------------------------------------------------------------------------
# Parsed Shared Episode (Legacy Tar Worker Parser; Dataclasses live in coev_episode_parser.py)
# ---------------------------------------------------------------------------
def parse_coev_episode_tar_bytes(
    raw_bytes: bytes,
    major_gamma: float = 0.9985,
    minor_gamma: float = 0.97,
    parse_cs_barb: bool = True,
    parse_tact_diplo: bool = True,
    parse_civics: bool = True,
    major_gamma_shape: float = 0.992,
    compute_aux: bool = True,
    parse_econ: bool = True,
    v_true_adjudicator_path: Optional[str] = None,
) -> Optional[ParsedCoEvEpisode]:
    """Worker-process parser (runs in ProcessPoolExecutor(spawn), zero GIL contention, in-memory BytesIO)."""
    wanted = {
        "match_spec.json",
        "traj_v2.cvtraj",
        "traj.cvtraj",
        "summary.csv",
        "wars.csv",
        "events.csv",
        "stdout.txt",
        "job.json",
    }
    if parse_cs_barb:
        wanted.update({"traj_cs.mtr1", "traj_barb.mtr1"})
    if parse_tact_diplo:
        wanted.update({"traj_tact.ttraj", "tact.ttraj", "traj_diplo.dtraj", "diplo.dtraj"})
    if parse_civics:
        wanted.update({"traj_civics.ctraj", "civics.ctraj", "traj_civics.cfr1", "civics.cfr1"})
    if parse_econ:
        wanted.update({"econ.cvtraj", "traj_econ.etraj", "econ.etraj", "traj_econ.etr1", "econ.etr1"})

    # Extract wanted members directly into RAM via BytesIO (eliminates ~11 MB/ep /tmp disk I/O)
    members: Dict[str, bytes] = {}

    def _extract_tar_to_ram(buf: bytes) -> None:
        with tarfile.open(fileobj=io.BytesIO(buf), mode="r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                base = Path(member.name).name
                if base not in wanted:
                    continue
                src = tf.extractfile(member)
                if src is not None:
                    members[base] = src.read()

    try:
        _extract_tar_to_ram(raw_bytes)
    except tarfile.ReadError:
        _extract_tar_to_ram(gzip.decompress(raw_bytes))

    spec: Dict[str, Any] = {}
    spec_bytes = members.get("match_spec.json")
    if spec_bytes:
        try:
            spec = json.loads(spec_bytes.decode("utf-8"))
        except Exception:
            spec = {}

    now = time.time()
    match_id = str(spec.get("match_id") or f"ep_{int(now * 1000)}")
    bucket = str(spec.get("bucket") or "latest_coev")
    handicap = str(spec.get("opponent_handicap") or spec.get("handicap") or "HANDICAP_PRINCE").strip().upper()
    if not handicap.startswith("HANDICAP_"):
        handicap = f"HANDICAP_{handicap}"
    handicap_pct = int(
        spec.get("opponent_handicap_pct")
        if spec.get("opponent_handicap_pct") is not None
        else spec.get("handicap_pct", 100)
    )
    start_era = str(spec.get("start_era") or spec.get("era") or "")
    num_civs = int(spec.get("players") or spec.get("num_civs") or 6)
    sharp_opp_arch = str(spec.get("sharp_opp_archetype")) if spec.get("sharp_opp_archetype") else None
    fork_group_id = str(spec["fork_group_id"]) if spec.get("fork_group_id") else None
    fork_k = int(spec.get("fork_k") or 0)
    root_id = str(spec["root_id"]) if spec.get("root_id") else None
    save_turn = int(spec.get("save_turn") or 0)
    true_victory_rollout = bool(spec.get("true_victory_rollout", False))
    spec_turns_val = int(spec.get("turns") or 0)
    eval_only = bool(spec.get("eval_only", False))
    eval_round_id = str(spec["eval_round_id"]) if spec.get("eval_round_id") else None
    eval_suite = str(spec["eval_suite"]) if spec.get("eval_suite") else None

    major_spec = spec.get("major_policy") or {}
    major_opp_spec = spec.get("major_opp_policy") or {}
    cs_spec = spec.get("cs_policy") or {}
    barb_spec = spec.get("barb_policy") or {}
    tact_spec = spec.get("tact_policy") or {}
    diplo_spec = spec.get("diplo_policy") or {}
    civics_spec = spec.get("civics_policy") or {}
    econ_spec = spec.get("econ_policy") or {}

    major_pid = str(major_spec.get("id") or "major_v0")
    major_ver = int(major_spec.get("version", 0))
    major_mask = int(major_spec.get("mask", -1))
    major_opp_pid = str(major_opp_spec.get("id")) if major_opp_spec.get("id") else None
    cs_pid = str(cs_spec.get("id") or "cs_v0")
    cs_ver = int(cs_spec.get("version", 0))
    barb_pid = str(barb_spec.get("id") or "barb_v0")
    barb_ver = int(barb_spec.get("version", 0))
    tact_pid = str(tact_spec.get("id") or "tact_v0")
    tact_ver = int(tact_spec.get("version", -1))
    diplo_pid = str(diplo_spec.get("id") or "diplo_v0")
    diplo_ver = int(diplo_spec.get("version", -1))
    civics_pid = str(civics_spec.get("id") or "civics_v0")
    civics_ver = int(civics_spec.get("version", -1))
    econ_pid = str(econ_spec.get("id") or spec.get("econ_id") or "econ_v0")
    econ_ver = int(econ_spec.get("version", -1))

    # 1. Parse shared game outcomes from summary.csv / wars.csv / events.csv in RAM
    major_game: Optional[ParsedGame] = None
    traj_bytes = members.get("traj_v2.cvtraj")
    if traj_bytes is None:
        traj_bytes = members.get("traj.cvtraj")
    summary_bytes = members.get("summary.csv")
    wars_bytes = members.get("wars.csv")
    events_bytes = members.get("events.csv")
    stdout_bytes = members.get("stdout.txt")
    job_bytes = members.get("job.json")

    outcomes = None
    player_r_win: Dict[int, float] = {}
    cities_captured: Dict[int, int] = {}
    cities_lost: Dict[int, int] = {}
    nn_won: Optional[bool] = None
    winner_player: int = -1
    eff_term_r_win: Dict[int, float] = {}
    is_asym_game = (bucket in ("hard_scenario", "boss_raid")) or (
        bucket == "save_fork_grpo"
        and str(handicap or "HANDICAP_PRINCE") != "HANDICAP_PRINCE"
        and int(handicap_pct or 0) > 0
    )
    if summary_bytes:
        try:
            outcomes = parse_game_outcomes_v2(
                summary_bytes,
                wars_csv=wars_bytes,
                events_csv=events_bytes,
                stdout_txt=stdout_bytes,
            )
            _eff_rw_fn = getattr(ds_mod, "compute_effective_terminal_r_win", None)
            if callable(_eff_rw_fn):
                eff_term_r_win = _eff_rw_fn(
                    outcomes,
                    is_asymmetric=is_asym_game,
                    v_true_weights=v_true_adjudicator_path,
                    summary_csv=summary_bytes,
                    wars_csv=wars_bytes,
                    events_csv=events_bytes,
                    victory_focus=bool(spec.get("victory_focus", False)),
                )
            else:
                eff_term_r_win = outcomes.terminal_r_win
            player_r_win = {int(k): float(v) for k, v in eff_term_r_win.items()}
            cities_captured = {int(k): int(v) for k, v in outcomes.cities_captured.items()}
            cities_lost = {int(k): int(v) for k, v in outcomes.cities_lost.items()}
            winner_player = int(outcomes.winner_player)
            if v_true_adjudicator_path is not None and (not outcomes.true_victory) and eff_term_r_win:
                alive_ps = [p for p in outcomes.players if outcomes.alive_at_end.get(p, True)]
                if alive_ps:
                    winner_player = int(max(alive_ps, key=lambda p: eff_term_r_win.get(p, -1e9)))
            if winner_player >= 0:
                if major_mask > 0:
                    nn_won = bool((major_mask >> int(winner_player)) & 1)
                else:
                    nn_won = True
        except Exception:
            outcomes = None

    if traj_bytes is not None and outcomes is not None:
        traj = read_cvtraj_v2_bytes(traj_bytes, source=f"{match_id}/traj_v2.cvtraj")
        if len(traj) > 0:
            r_win, r_shape = compute_decomposed_returns_v2(
                traj,
                outcomes,
                gamma=major_gamma,
                gamma_win=major_gamma,
                gamma_shape=major_gamma_shape,
                is_asymmetric=is_asym_game,
                v_true_weights=v_true_adjudicator_path,
                summary_csv=summary_bytes,
                wars_csv=wars_bytes,
                events_csv=events_bytes,
                victory_focus=bool(spec.get("victory_focus", False)),
            )
            term_r_win = np.array(
                [float(eff_term_r_win.get(int(pid), 0.0)) for pid in traj.player_id],
                dtype=np.float32,
            )
            spec_turns = int(spec.get("turns") or outcomes.max_turn or 150)
            player_stats = _extract_game_asi_stats(
                None,
                summary_bytes,
                wars_bytes,
                events_bytes,
                target_turn=min(outcomes.max_turn, spec_turns),
                major_mask=major_mask,
                job_bytes=job_bytes,
            )
            if compute_aux:
                aux_h_t, aux_h_m, aux_d_t, aux_d_m = compute_aux_targets_v3(traj, outcomes)
            else:
                aux_h_t = aux_h_m = aux_d_t = aux_d_m = None
            scen_ctx = _build_scenario_ctx(
                bucket, start_era, spec_turns, handicap=handicap, handicap_pct=handicap_pct
            )
            major_game = CoEvParsedGame(
                traj=traj,
                r_win=r_win,
                r_shape=r_shape,
                player_stats=player_stats,
                received_at=now,
                true_victory=outcomes.true_victory,
                alive_at_end=outcomes.alive_at_end,
                max_turn=outcomes.max_turn,
                terminal_r_win=term_r_win,
                bucket=bucket,
                aux_horizon_targets=aux_h_t,
                aux_horizon_mask=aux_h_m,
                aux_next_delta=aux_d_t,
                aux_next_delta_mask=aux_d_m,
                scenario_ctx=scen_ctx,
                policy_version=major_ver,
                fork_group_id=fork_group_id,
                fork_k=fork_k,
                root_id=root_id,
                save_turn=save_turn,
                true_victory_rollout=true_victory_rollout,
                spec_turns=spec_turns_val,
            )

    # 2. City-State trajectory stream (derive true survival from summary.csv / events.csv in RAM)
    cs_stream: Optional[ParsedRoleStream] = None
    cs_bytes = members.get("traj_cs.mtr1")
    if cs_bytes:
        cs_recs = read_minor_traj_bytes(cs_bytes, episode_id=match_id)
        cs_recs = [r for r in cs_recs if r.role == ROLE_CITY_STATE]
        if cs_recs:
            cs_alive_map, max_game_turn = parse_cs_survival_from_csvs(
                summary_bytes,
                events_bytes,
            )
            ordered_cs, ret_cs = compute_role_returns(
                cs_recs,
                role=ROLE_CITY_STATE,
                gamma=minor_gamma,
                alive_at_end=cs_alive_map,
                max_game_turn=max_game_turn,
            )
            if ordered_cs:
                cs_stream = ParsedRoleStream(
                    role_name="citystate",
                    policy_id=cs_pid,
                    policy_version=cs_ver,
                    records=ordered_cs,
                    returns=ret_cs,
                    received_at=now,
                )

    # 3. Barbarian trajectory stream
    barb_stream: Optional[ParsedRoleStream] = None
    barb_bytes = members.get("traj_barb.mtr1")
    if barb_bytes:
        barb_recs = read_minor_traj_bytes(barb_bytes, episode_id=match_id)
        barb_recs = [r for r in barb_recs if r.role == ROLE_BARBARIAN]
        if barb_recs:
            ordered_b, ret_b = compute_role_returns(barb_recs, role=ROLE_BARBARIAN, gamma=minor_gamma)
            if ordered_b:
                barb_stream = ParsedRoleStream(
                    role_name="barbarian",
                    policy_id=barb_pid,
                    policy_version=barb_ver,
                    records=ordered_b,
                    returns=ret_b,
                    received_at=now,
                )

    # 4. Tactical Combat Micro trajectory stream (lazy raw_bytes + fast header count)
    tact_stream: Optional[ParsedTacticalStream] = None
    tact_bytes = members.get("traj_tact.ttraj") or members.get("tact.ttraj")
    if tact_bytes:
        try:
            tact_count = _count_packed_traj_records(
                tact_bytes,
                expected_magic=TTR1_MAGIC,
                max_cands=TACT_MAX_CANDS,
                fixed_floats=TACT_D_S + TACT_D_OUTCOME,
                cand_stride_floats=1 + TACT_D_C,
            )
            if tact_count > 0:
                tact_stream = ParsedTacticalStream(
                    policy_id=tact_pid,
                    policy_version=tact_ver,
                    raw_bytes=tact_bytes,
                    num_records=tact_count,
                    received_at=now,
                    match_id=match_id,
                    player_r_win=dict(player_r_win),
                    cities_captured=dict(cities_captured),
                    cities_lost=dict(cities_lost),
                    major_mask=major_mask,
                )
        except Exception:
            tact_stream = None

    # 5. Diplomacy & Alliance Collaboration trajectory stream (lazy raw_bytes + fast header count)
    diplo_stream: Optional[ParsedDiploStream] = None
    diplo_bytes = members.get("traj_diplo.dtraj") or members.get("diplo.dtraj")
    if diplo_bytes:
        try:
            diplo_count = _count_packed_traj_records(
                diplo_bytes,
                expected_magic=DTR1_MAGIC,
                max_cands=DIPLO_MAX_CANDS,
                fixed_floats=DIPLO_D_S + DIPLO_D_Z + DIPLO_D_OUTCOME,
                cand_stride_floats=1 + DIPLO_D_C,
            )
            if diplo_count > 0:
                diplo_stream = ParsedDiploStream(
                    policy_id=diplo_pid,
                    policy_version=diplo_ver,
                    raw_bytes=diplo_bytes,
                    num_records=diplo_count,
                    received_at=now,
                    match_id=match_id,
                    player_r_win=dict(player_r_win),
                    cities_captured=dict(cities_captured),
                    cities_lost=dict(cities_lost),
                    major_mask=major_mask,
                )
        except Exception:
            diplo_stream = None

    # 6. Civics, Faith & World Congress trajectory stream (lazy raw_bytes + fast header count)
    civics_stream: Optional[ParsedCivicsStream] = None
    civics_bytes = None
    for _cname in ("traj_civics.ctraj", "civics.ctraj", "traj_civics.cfr1", "civics.cfr1"):
        _cand_b = members.get(_cname)
        if _cand_b:
            civics_bytes = _cand_b
            break
    if civics_bytes:
        try:
            civics_count = _count_packed_traj_records(
                civics_bytes,
                expected_magic=CFR1_MAGIC,
                max_cands=CIVICS_MAX_CANDS,
                fixed_floats=CIVICS_D_S + CIVICS_D_Z + CIVICS_D_OUTCOME,
                cand_stride_floats=1 + CIVICS_D_C,
            )
            if civics_count > 0:
                civics_stream = ParsedCivicsStream(
                    policy_id=civics_pid,
                    policy_version=civics_ver,
                    raw_bytes=civics_bytes,
                    num_records=civics_count,
                    received_at=now,
                    match_id=match_id,
                    player_r_win=dict(player_r_win),
                    major_mask=major_mask,
                )
        except Exception:
            civics_stream = None

    # 7. Economic & Great Person Reranker trajectory stream (lazy raw_bytes + fast header count)
    econ_stream: Optional[ParsedEconStream] = None
    econ_bytes = None
    for _ename in ("econ.cvtraj", "traj_econ.etraj", "econ.etraj", "traj_econ.etr1", "econ.etr1"):
        _cand_e = members.get(_ename)
        if _cand_e:
            econ_bytes = _cand_e
            break
    if econ_bytes:
        try:
            econ_count = _count_packed_traj_records(
                econ_bytes,
                expected_magic=ETR1_MAGIC,
                max_cands=ECON_MAX_CANDS,
                fixed_floats=ECON_D_S + ECON_D_Z + ECON_D_OUTCOME,
                cand_stride_floats=1 + ECON_D_C,
            )
            if econ_count > 0:
                econ_stream = ParsedEconStream(
                    policy_id=econ_pid,
                    policy_version=econ_ver,
                    raw_bytes=econ_bytes,
                    num_records=econ_count,
                    received_at=now,
                    match_id=match_id,
                    player_r_win=dict(player_r_win),
                    major_mask=major_mask,
                )
        except Exception:
            econ_stream = None

    if (
        not (eval_only and outcomes is not None)
        and major_game is None
        and cs_stream is None
        and barb_stream is None
        and tact_stream is None
        and diplo_stream is None
        and civics_stream is None
        and econ_stream is None
    ):
        return None

    return ParsedCoEvEpisode(
        match_id=match_id,
        bucket=bucket,
        major_policy_id=major_pid,
        major_policy_version=major_ver,
        major_game=major_game,
        cs_stream=cs_stream,
        barb_stream=barb_stream,
        received_at=now,
        tact_stream=tact_stream,
        diplo_stream=diplo_stream,
        civics_stream=civics_stream,
        econ_stream=econ_stream,
        handicap=handicap,
        handicap_pct=handicap_pct,
        major_mask=major_mask,
        nn_won=nn_won,
        major_opp_policy_id=major_opp_pid,
        num_civs=num_civs,
        sharp_opp_archetype=sharp_opp_arch,
        winner_player=winner_player,
        fork_group_id=fork_group_id,
        fork_k=fork_k,
        root_id=root_id,
        save_turn=save_turn,
        true_victory_rollout=true_victory_rollout,
        spec_turns=spec_turns_val,
        eval_only=eval_only,
        eval_round_id=eval_round_id,
        eval_suite=eval_suite,
    )


# ---------------------------------------------------------------------------
# Immutable League Pool (Per Role) — Sparse Curated League + Decaying Rectified-PFSP
# ---------------------------------------------------------------------------
@dataclass
class LeagueEntry:
    policy_id: str
    role: str
    version: int           # >= 0 for trainable checkpoints, -1 for seed/baseline
    sha256: str
    num_bytes: int
    is_baseline: bool = False
    is_seed: bool = False
    path: Optional[Path] = None
    is_pinned: bool = False
    in_league: bool = True

    def to_spec_dict(self, mode: str = "sample", mask: int = -1) -> Dict[str, Any]:
        return {
            "id": self.policy_id,
            "role": self.role,
            "version": self.version,
            "sha256": self.sha256,
            "bytes": self.num_bytes,
            "mode": "off" if self.is_baseline else mode,
            "mask": mask,
            "is_baseline": self.is_baseline,
        }


class ImmutableLeaguePool:
    """Thread-safe immutable checkpoint registry with Sparse Curated League & Decaying Rectified-PFSP."""

    def __init__(self, role: str, league_dir: Path, ram_cache_limit: int = 32) -> None:
        self.role = role
        self.league_dir = league_dir / role
        self.league_dir.mkdir(parents=True, exist_ok=True)
        self.ram_cache_limit = max(4, int(ram_cache_limit))

        self._lock = threading.Lock()
        self._entries: Dict[str, LeagueEntry] = {}
        self._order: List[str] = []
        self._ram_cache: "collections.OrderedDict[str, bytes]" = collections.OrderedDict()
        self._latest_id: Optional[str] = None
        self._latest_version: int = -1
        # Decaying EMA + Seat-Calibrated Bradley-Terry PFSP tracker:
        # opponent policy_id -> {"w_ema": float, "n_eff": float, "games": float, "bt_delta": float}
        self._pfsp_ema: Dict[str, Dict[str, float]] = {}

    def register_baseline(self, policy_id: str = R3_BASELINE_ID) -> LeagueEntry:
        with self._lock:
            entry = LeagueEntry(
                policy_id=policy_id,
                role=self.role,
                version=-1,
                sha256="",
                num_bytes=0,
                is_baseline=True,
                path=None,
                is_pinned=True,
                in_league=False,
            )
            self._entries[policy_id] = entry
            if policy_id not in self._order:
                self._order.append(policy_id)
            return entry

    def register_bytes(
        self,
        policy_id: str,
        data: bytes,
        version: int,
        is_seed: bool = False,
        set_latest: bool = False,
        is_pinned: Optional[bool] = None,
        in_league: bool = True,
    ) -> LeagueEntry:
        sha = _sha256_bytes(data)
        disk_path = self.league_dir / f"{policy_id}.cvnn"
        if not disk_path.exists():
            _atomic_write_bytes(disk_path, data)
        pinned_flag = bool(is_pinned) if is_pinned is not None else (bool(is_seed) or policy_id == "major_v0")
        entry = LeagueEntry(
            policy_id=policy_id,
            role=self.role,
            version=int(version),
            sha256=sha,
            num_bytes=len(data),
            is_baseline=False,
            is_seed=is_seed,
            path=disk_path,
            is_pinned=pinned_flag,
            in_league=True if pinned_flag else bool(in_league),
        )
        with self._lock:
            self._entries[policy_id] = entry
            if policy_id not in self._order:
                self._order.append(policy_id)
            self._ram_cache[policy_id] = data
            self._ram_cache.move_to_end(policy_id)
            while len(self._ram_cache) > self.ram_cache_limit:
                self._ram_cache.popitem(last=False)
            if set_latest:
                self._latest_id = policy_id
                self._latest_version = int(version)
        return entry

    def get_entry(self, policy_id: str) -> Optional[LeagueEntry]:
        with self._lock:
            return self._entries.get(policy_id)

    def get_latest(self) -> LeagueEntry:
        with self._lock:
            if self._latest_id is None or self._latest_id not in self._entries:
                raise RuntimeError(f"League pool for {self.role} has no latest checkpoint")
            return self._entries[self._latest_id]

    def get_latest_version(self) -> int:
        with self._lock:
            return self._latest_version

    def get_bytes(self, policy_id: str) -> Optional[Tuple[LeagueEntry, bytes]]:
        with self._lock:
            entry = self._entries.get(policy_id)
            if entry is None or entry.is_baseline:
                return None
            cached = self._ram_cache.get(policy_id)
            if cached is not None:
                self._ram_cache.move_to_end(policy_id)
                return entry, cached
            disk_path = entry.path

        if disk_path is not None and disk_path.exists():
            data = disk_path.read_bytes()
            with self._lock:
                self._ram_cache[policy_id] = data
                self._ram_cache.move_to_end(policy_id)
                while len(self._ram_cache) > self.ram_cache_limit:
                    self._ram_cache.popitem(last=False)
            return entry, data
        return None

    def record_match_outcome(
        self,
        opponent_policy_id: str,
        learner_won: bool,
        learner_seats: Optional[int] = None,
        total_seats: int = 6,
    ) -> None:
        """Record learner win/loss vs opponent `opponent_policy_id` with EMA + Bradley-Terry seat calibration."""
        pid = str(opponent_policy_id or "")
        if not pid:
            return
        y = 1.0 if learner_won else 0.0
        n_tot = max(2, int(total_seats))
        k_seats = (
            int(learner_seats)
            if (learner_seats is not None and 0 < int(learner_seats) < n_tot)
            else max(1, n_tot // 2)
        )
        asymmetric = (learner_seats is not None and 0 < int(learner_seats) < n_tot and (2 * k_seats != n_tot))
        seat_offset = math.log(float(k_seats) / float(max(1, n_tot - k_seats)))
        with self._lock:
            rec = self._pfsp_ema.get(pid)
            if rec is None:
                rec = {"w_ema": 0.5, "n_eff": 0.0, "games": 0.0, "bt_delta": 0.0}
                self._pfsp_ema[pid] = rec
            bt_d = float(rec["bt_delta"])
            p_pred = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, bt_d + seat_offset))))
            bt_d = max(-4.0, min(4.0, bt_d + 0.35 * (y - p_pred)))
            rec["bt_delta"] = bt_d
            obs_w = (1.0 / (1.0 + math.exp(-bt_d))) if asymmetric else y
            if rec["games"] <= 0.0:
                rec["w_ema"] = float(obs_w)
            else:
                rec["w_ema"] = 0.88 * float(rec["w_ema"]) + 0.12 * float(obs_w)
            rec["n_eff"] = float(rec["n_eff"]) + 1.0
            rec["games"] = float(rec["games"]) + 1.0

    def decay_pfsp(self, factor: float = 0.90) -> None:
        """Soft-decay effective PFSP sample counts on each major update so win-rates adapt cleanly."""
        f = max(0.0, min(1.0, float(factor)))
        with self._lock:
            for rec in self._pfsp_ema.values():
                rec["n_eff"] = float(rec["n_eff"]) * f

    def prune_active_league(self, max_active: int = 16) -> List[str]:
        """Cap active non-pinned PFSP roster at `max_active`, pruning easiest entries (w_ema > 0.75, n_eff >= 8) first."""
        cap = max(1, int(max_active))
        pruned: List[str] = []
        with self._lock:
            active_np = [
                self._entries[pid]
                for pid in self._order
                if (
                    not self._entries[pid].is_baseline
                    and not self._entries[pid].is_pinned
                    and self._entries[pid].in_league
                    and pid != self._latest_id
                )
            ]
            while len(active_np) > cap:
                easy = [
                    e for e in active_np
                    if (
                        e.policy_id in self._pfsp_ema
                        and float(self._pfsp_ema[e.policy_id]["w_ema"]) > 0.75
                        and float(self._pfsp_ema[e.policy_id]["n_eff"]) >= 8.0
                    )
                ]
                candidates = easy if easy else active_np
                victim = max(
                    candidates,
                    key=lambda e: (
                        float(self._pfsp_ema[e.policy_id]["w_ema"]) if e.policy_id in self._pfsp_ema else 0.5,
                        -int(e.version),
                    ),
                )
                victim.in_league = False
                active_np.remove(victim)
                pruned.append(victim.policy_id)
        return pruned

    def get_active_league_ids(self) -> List[str]:
        with self._lock:
            return [
                pid for pid in self._order
                if not self._entries[pid].is_baseline and self._entries[pid].in_league
            ]

    def get_min_pinned_wr(self, min_total_games: int = 32, min_entry_games: int = 8) -> Tuple[Optional[float], int]:
        """Return (min w_ema across pinned non-baseline entries, total pinned games) once enough games accrued."""
        with self._lock:
            pinned_ids = [
                pid for pid in self._order
                if not self._entries[pid].is_baseline and self._entries[pid].is_pinned
            ]
            total_g = 0
            wrs: List[float] = []
            for pid in pinned_ids:
                rec = self._pfsp_ema.get(pid)
                if rec is None:
                    continue
                g = int(round(float(rec["games"])))
                total_g += g
                if g >= min_entry_games:
                    bt_d = float(rec.get("bt_delta", 0.0))
                    if abs(bt_d) > 1e-6:
                        eff_wr = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, bt_d))))
                    else:
                        eff_wr = float(rec["w_ema"])
                    wrs.append(eff_wr)
            if total_g < min_total_games or not wrs:
                return None, total_g
            return min(wrs), total_g

    def get_pfsp_stats(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            out: Dict[str, Dict[str, Any]] = {}
            for pid, rec in self._pfsp_ema.items():
                g = int(round(float(rec["games"])))
                if g > 0:
                    bt_d = float(rec.get("bt_delta", 0.0))
                    elo_diff = bt_d * (400.0 / math.log(10.0))
                    out[pid] = {
                        "games": g,
                        "n_eff": round(float(rec["n_eff"]), 2),
                        "win_rate": round(float(rec["w_ema"]), 4),
                        "elo_diff": round(elo_diff, 1),
                    }
            return out

    @staticmethod
    def _rectified_pfsp_weight(rec: Optional[Dict[str, float]]) -> float:
        if rec is not None and float(rec["n_eff"]) >= 2.0:
            w = float(rec["w_ema"])
            return (max(0.0, 0.58 - w) ** 2.5) + 0.08 * ((1.0 - w) ** 2) + 0.02
        return 0.11

    def sample_historical(self, rng: random.Random) -> LeagueEntry:
        with self._lock:
            non_base = [self._entries[pid] for pid in self._order if not self._entries[pid].is_baseline]
            if not non_base:
                return self._entries[self._order[0]]
            # Prefer active in-league non-latest entries; fallback to any non-latest, then non_base
            active_hist = [e for e in non_base if e.policy_id != self._latest_id and e.in_league]
            if active_hist:
                pool = active_hist
            else:
                hist = [e for e in non_base if e.policy_id != self._latest_id]
                pool = hist if hist else non_base
            if len(pool) == 1:
                return pool[0]

            # 15% pinned-anchor floor (prevents forgetting vs major_v0 & seeded milestones)
            pinned_pool = [e for e in pool if e.is_pinned]
            if pinned_pool and len(pinned_pool) < len(pool) and rng.random() < 0.15:
                sub_pool = pinned_pool
            else:
                sub_pool = pool

            weights = [self._rectified_pfsp_weight(self._pfsp_ema.get(e.policy_id)) for e in sub_pool]
            total = sum(weights)
            if total <= 0.0:
                return rng.choice(sub_pool)
            r = rng.random() * total
            acc = 0.0
            for e, wt in zip(sub_pool, weights):
                acc += wt
                if r <= acc:
                    return e
            return sub_pool[-1]

    def list_ids(self) -> List[str]:
        with self._lock:
            return list(self._order)

    def to_metadata(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "latest_id": self._latest_id,
                "latest_version": self._latest_version,
                "entries": [
                    {
                        "policy_id": e.policy_id,
                        "version": e.version,
                        "sha256": e.sha256,
                        "num_bytes": e.num_bytes,
                        "is_baseline": e.is_baseline,
                        "is_seed": e.is_seed,
                        "is_pinned": e.is_pinned,
                        "in_league": e.in_league,
                    }
                    for pid in self._order
                    for e in (self._entries[pid],)
                ],
                "pfsp_ema": {
                    pid: {
                        "w_ema": float(rec["w_ema"]),
                        "n_eff": float(rec["n_eff"]),
                        "games": float(rec["games"]),
                        "bt_delta": float(rec.get("bt_delta", 0.0)),
                    }
                    for pid, rec in self._pfsp_ema.items()
                    if float(rec["games"]) > 0.0
                },
            }

    def restore_metadata(self, meta: Dict[str, Any]) -> None:
        with self._lock:
            for item in meta.get("entries", []):
                pid = str(item["policy_id"])
                is_base = bool(item.get("is_baseline", False))
                disk_path = None if is_base else (self.league_dir / f"{pid}.cvnn")
                if not is_base and (disk_path is None or not disk_path.exists()):
                    continue
                is_seed = bool(item.get("is_seed", False))
                is_pinned = bool(item.get("is_pinned", is_seed or pid == "major_v0" or is_base))
                in_league = bool(item.get("in_league", not is_base))
                entry = LeagueEntry(
                    policy_id=pid,
                    role=self.role,
                    version=int(item.get("version", -1)),
                    sha256=str(item.get("sha256", "")),
                    num_bytes=int(item.get("num_bytes", 0)),
                    is_baseline=is_base,
                    is_seed=is_seed,
                    path=disk_path,
                    is_pinned=is_pinned,
                    in_league=in_league,
                )
                self._entries[pid] = entry
                if pid not in self._order:
                    self._order.append(pid)
            lat = meta.get("latest_id")
            if lat and lat in self._entries:
                self._latest_id = lat
                self._latest_version = int(meta.get("latest_version", self._entries[lat].version))
            pfsp_ema_meta = meta.get("pfsp_ema")
            if isinstance(pfsp_ema_meta, dict):
                for pid, rec in pfsp_ema_meta.items():
                    if isinstance(rec, dict):
                        self._pfsp_ema[str(pid)] = {
                            "w_ema": float(rec.get("w_ema", 0.5)),
                            "n_eff": float(rec.get("n_eff", rec.get("games", 0.0))),
                            "games": float(rec.get("games", 0.0)),
                            "bt_delta": float(rec.get("bt_delta", 0.0)),
                        }
            # Backward-compat migration from Wave 5 deque-based `pfsp_outcomes`
            pfsp_meta = meta.get("pfsp_outcomes")
            if isinstance(pfsp_meta, dict) and not pfsp_ema_meta:
                for pid, outcomes in pfsp_meta.items():
                    if isinstance(outcomes, list) and outcomes:
                        w_e = 1.0 if outcomes[0] else 0.0
                        for w_b in outcomes[1:]:
                            w_e = 0.88 * w_e + 0.12 * (1.0 if w_b else 0.0)
                        self._pfsp_ema[str(pid)] = {
                            "w_ema": float(w_e),
                            "n_eff": float(len(outcomes)),
                            "games": float(len(outcomes)),
                            "bt_delta": 0.0,
                        }


# ---------------------------------------------------------------------------
# HTTP Server & Handler
# ---------------------------------------------------------------------------
class _CoEvHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 512

    def __init__(self, server_address: Tuple[str, int], handler_cls, learner: "CoEvLearnerServer"):
        self.learner = learner
        super().__init__(server_address, handler_cls)

    def get_request(self):
        sock, addr = super().get_request()
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        return sock, addr


class _CoEvRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: Dict[str, Any], close_conn: bool = False) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if close_conn:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        learner: CoEvLearnerServer = self.server.learner  # type: ignore[attr-defined]
        path = self.path.split("?", 1)[0]

        if path == "/match_spec":
            if learner.is_budget_exhausted():
                self._send_json(HTTPStatus.GONE, {"done": True, "reason": learner.done_reason()})
                return
            major_cap = learner.major_fresh_cap()
            if (
                learner._pending_parses >= max(1, int(learner.max_pending_parses * 0.85))
                or learner._major_fresh >= max(1, int(major_cap * 0.85))
            ):
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {
                        "status": "backpressure",
                        "pending_parses": learner._pending_parses,
                        "major_fresh": learner._major_fresh,
                        "major_fresh_cap": major_cap,
                    },
                    close_conn=True,
                )
                return
            self._send_json(HTTPStatus.OK, learner.sample_match_spec())
            return

        if path == "/match_spec_batch":
            if learner.is_budget_exhausted():
                self._send_json(HTTPStatus.GONE, {"done": True, "reason": learner.done_reason()})
                return
            major_cap = learner.major_fresh_cap()
            if (
                learner._pending_parses >= max(1, int(learner.max_pending_parses * 0.85))
                or learner._major_fresh >= max(1, int(major_cap * 0.85))
            ):
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {
                        "status": "backpressure",
                        "pending_parses": learner._pending_parses,
                        "major_fresh": learner._major_fresh,
                        "major_fresh_cap": major_cap,
                    },
                    close_conn=True,
                )
                return
            req_n = 16
            if "?" in self.path:
                qs = urllib.parse.parse_qs(self.path.split("?", 1)[1])
                raw_n = (qs.get("n") or ["16"])[0]
                try:
                    req_n = max(1, min(64, int(raw_n)))
                except (TypeError, ValueError):
                    req_n = 16
            specs = learner.sample_match_spec_batch(req_n)
            self._send_json(HTTPStatus.OK, {"specs": specs, "count": len(specs)})
            return

        if path == "/status":
            self._send_json(HTTPStatus.OK, learner.get_status())
            return

        if path == "/adjudicator":
            adj_bytes = learner.v_true_adjudicator_bytes
            adj_sha = learner.v_true_adjudicator_sha256
            if adj_bytes is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "No V_true adjudicator configured"})
                return
            inm = self.headers.get("If-None-Match", "").strip().strip('"')
            if inm and adj_sha and inm == adj_sha:
                self.send_response(HTTPStatus.NOT_MODIFIED)
                self.send_header("ETag", f'"{adj_sha}"')
                self.send_header("X-Adjudicator-Sha256", adj_sha)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(adj_bytes)))
            self.send_header("ETag", f'"{adj_sha}"')
            self.send_header("X-Adjudicator-Sha256", adj_sha)
            self.send_header("Cache-Control", "public, immutable, max-age=31536000")
            self.end_headers()
            self.wfile.write(adj_bytes)
            return

        if path.startswith("/save_snap/"):
            root_id = path[len("/save_snap/") :].strip("/")
            if not root_id or "/" in root_id:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Expected /save_snap/<root_id>"})
                return
            snap_res = learner.get_save_snap_bytes(root_id)
            if snap_res is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown save snapshot: {root_id}"})
                return
            snap_data, snap_sha = snap_res
            inm = self.headers.get("If-None-Match", "").strip().strip('"')
            if inm and snap_sha and inm == snap_sha:
                self.send_response(HTTPStatus.NOT_MODIFIED)
                self.send_header("ETag", f'"{snap_sha}"')
                self.send_header("X-Save-Sha256", snap_sha)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(snap_data)))
            if snap_sha:
                self.send_header("ETag", f'"{snap_sha}"')
                self.send_header("X-Save-Sha256", snap_sha)
            self.send_header("Cache-Control", "public, immutable, max-age=31536000")
            self.end_headers()
            self.wfile.write(snap_data)
            return

        if path.startswith("/weights/"):
            parts = path.strip("/").split("/")
            if len(parts) == 2:
                _, role = parts
                res = learner.get_latest_policy_bytes(role)
                is_immutable = False
            elif len(parts) == 3:
                _, role, policy_id = parts
                res = learner.get_policy_bytes(role, policy_id)
                is_immutable = True
            else:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Expected /weights/<role> or /weights/<role>/<policy_id>"})
                return
            if res is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"No published weights for {path}"})
                return
            entry, data = res
            inm = self.headers.get("If-None-Match", "").strip().strip('"')
            if inm and inm == entry.sha256:
                self.send_response(HTTPStatus.NOT_MODIFIED)
                self.send_header("ETag", f'"{entry.sha256}"')
                self.send_header("X-Policy-Id", entry.policy_id)
                self.send_header("X-Policy-Version", str(entry.version))
                self.send_header("X-Policy-Sha256", entry.sha256)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("ETag", f'"{entry.sha256}"')
            self.send_header("X-Policy-Id", entry.policy_id)
            self.send_header("X-Policy-Version", str(entry.version))
            self.send_header("X-Policy-Sha256", entry.sha256)
            self.send_header(
                "Cache-Control",
                "public, immutable, max-age=31536000" if is_immutable else "no-cache",
            )
            self.end_headers()
            self.wfile.write(data)
            return

        if path.startswith("/policy/"):
            parts = path.strip("/").split("/")
            if len(parts) != 3:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Expected /policy/<role>/<policy_id>"})
                return
            _, role, policy_id = parts
            res = learner.get_policy_bytes(role, policy_id)
            if res is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown policy {role}/{policy_id}"})
                return
            entry, data = res
            inm = self.headers.get("If-None-Match", "").strip().strip('"')
            if inm and inm == entry.sha256:
                self.send_response(HTTPStatus.NOT_MODIFIED)
                self.send_header("ETag", f'"{entry.sha256}"')
                self.send_header("X-Policy-Id", entry.policy_id)
                self.send_header("X-Policy-Version", str(entry.version))
                self.send_header("X-Policy-Sha256", entry.sha256)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("ETag", f'"{entry.sha256}"')
            self.send_header("X-Policy-Id", entry.policy_id)
            self.send_header("X-Policy-Version", str(entry.version))
            self.send_header("X-Policy-Sha256", entry.sha256)
            self.send_header("Cache-Control", "public, immutable, max-age=31536000")
            self.end_headers()
            self.wfile.write(data)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})

    def do_POST(self) -> None:
        learner: CoEvLearnerServer = self.server.learner  # type: ignore[attr-defined]
        path = self.path.split("?", 1)[0]

        if path not in ("/submit_episode", "/submit_parsed"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})
            return

        content_len_hdr = self.headers.get("Content-Length")
        if content_len_hdr is None:
            self._send_json(HTTPStatus.LENGTH_REQUIRED, {"error": "Missing Content-Length"})
            return
        try:
            content_len = int(content_len_hdr)
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
            return
        if content_len <= 0 or content_len > 256 * 1024 * 1024:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid payload size: {content_len}"})
            return

        def _drain_body(nbytes: int) -> None:
            rem = nbytes
            while rem > 0:
                chunk = self.rfile.read(min(65536, rem))
                if not chunk:
                    break
                rem -= len(chunk)

        if path == "/submit_parsed":
            # Fast zero-copy COEV1BIN path: bypasses ProcessPoolExecutor & pickle completely!
            if learner.is_budget_exhausted():
                _drain_body(content_len)
                self._send_json(
                    HTTPStatus.GONE,
                    {"done": True, "reason": learner.done_reason()},
                    close_conn=True,
                )
                return
            major_cap = learner.major_fresh_cap()
            if learner._major_fresh >= major_cap:
                _drain_body(content_len)
                with learner._global_lock:
                    learner._dropped_backpressure += 1
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {
                        "accepted": False,
                        "overloaded": True,
                        "major_fresh": learner._major_fresh,
                        "major_fresh_cap": major_cap,
                        "status": int(HTTPStatus.SERVICE_UNAVAILABLE),
                    },
                    close_conn=True,
                )
                return
            raw = self.rfile.read(content_len)
            if len(raw) != content_len:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Incomplete request body"})
                return
            accepted, info = learner.submit_parsed_episode_payload(raw)
            if not accepted:
                status_code = int(info.get("status", HTTPStatus.BAD_REQUEST))
                self._send_json(
                    status_code,
                    info,
                    close_conn=(status_code in (HTTPStatus.SERVICE_UNAVAILABLE, HTTPStatus.GONE)),
                )
                return
            self._send_json(HTTPStatus.ACCEPTED, info)
            return

        # Wave 6 Fast HTTP Backpressure: check BEFORE allocating payload; drain in 64 KB chunks
        # (0 large RAM allocation, 0 Linux TCP RST on urllib) before returning 503/410 with Connection: close.
        can_accept, reject_info = learner.check_accept_backpressure()
        if not can_accept:
            _drain_body(content_len)
            status_code = int(reject_info.get("status", HTTPStatus.SERVICE_UNAVAILABLE))
            self._send_json(status_code, reject_info, close_conn=True)
            return

        raw = self.rfile.read(content_len)
        if len(raw) != content_len:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Incomplete request body"})
            return

        if learner.is_budget_exhausted():
            self._send_json(HTTPStatus.GONE, {"done": True, "reason": learner.done_reason()}, close_conn=True)
            return

        accepted, info = learner.submit_episode_payload(raw)
        if not accepted:
            status_code = int(info.get("status", HTTPStatus.GONE))
            self._send_json(status_code, info, close_conn=(status_code in (HTTPStatus.SERVICE_UNAVAILABLE, HTTPStatus.GONE)))
            return
        self._send_json(HTTPStatus.ACCEPTED, info)


# ---------------------------------------------------------------------------
# Wave 7 GPU Snapshot/Rollback, Zero-GIL Workers & Fast Zero-Sync PPO Helpers
# ---------------------------------------------------------------------------
def _foreach_copy_safe(dsts: List[torch.Tensor], srcs: List[torch.Tensor]) -> None:
    """Fast multi-tensor copy grouped by (device, dtype) via torch._foreach_copy_."""
    if not dsts:
        return
    if hasattr(torch, "_foreach_copy_"):
        by_key: Dict[Tuple[torch.device, torch.dtype], Tuple[List[torch.Tensor], List[torch.Tensor]]] = {}
        for d, s in zip(dsts, srcs):
            key = (d.device, d.dtype)
            pair = by_key.get(key)
            if pair is None:
                by_key[key] = ([d], [s])
            else:
                pair[0].append(d)
                pair[1].append(s)
        for d_grp, s_grp in by_key.values():
            torch._foreach_copy_(d_grp, s_grp)
    else:
        for d, s in zip(dsts, srcs):
            d.copy_(s)


def _snapshot_model_and_optimizers(
    params: Sequence[torch.nn.Parameter],
    optimizers: Sequence[torch.optim.Optimizer],
    buf: Optional[Tuple[List[torch.Tensor], List[Dict[torch.nn.Parameter, Dict[str, Any]]]]] = None,
) -> Tuple[List[torch.Tensor], List[Dict[torch.nn.Parameter, Dict[str, Any]]]]:
    """Fast GPU-side snapshot of model parameters & optimizer states for exact NaN rollback.

    When `buf` is provided, reuses pre-allocated buffers in-place via `torch._foreach_copy_` (zero GPU allocs).
    """
    with torch.no_grad():
        copy_dsts: List[torch.Tensor] = []
        copy_srcs: List[torch.Tensor] = []
        if buf is not None and len(buf[0]) == len(params) and len(buf[1]) == len(optimizers):
            p_snap, o_snaps = buf
            for i, p in enumerate(params):
                pd = p.detach()
                dst = p_snap[i]
                if dst.shape == pd.shape and dst.device == pd.device and dst.dtype == pd.dtype:
                    copy_dsts.append(dst)
                    copy_srcs.append(pd)
                else:
                    p_snap[i] = pd.clone()
            for opt, st_snap in zip(optimizers, o_snaps):
                for p in list(st_snap.keys()):
                    if p not in opt.state or not opt.state[p]:
                        del st_snap[p]
                for p, s in opt.state.items():
                    if not s:
                        continue
                    dst_dict = st_snap.get(p)
                    if dst_dict is None:
                        st_snap[p] = {
                            k: (v.detach().clone() if isinstance(v, torch.Tensor) else v)
                            for k, v in s.items()
                        }
                    else:
                        for dk in list(dst_dict.keys()):
                            if dk not in s:
                                del dst_dict[dk]
                        for k, v in s.items():
                            if isinstance(v, torch.Tensor):
                                vd = v.detach()
                                cur = dst_dict.get(k)
                                if (
                                    isinstance(cur, torch.Tensor)
                                    and cur.shape == vd.shape
                                    and cur.device == vd.device
                                    and cur.dtype == vd.dtype
                                ):
                                    copy_dsts.append(cur)
                                    copy_srcs.append(vd)
                                else:
                                    dst_dict[k] = vd.clone()
                            else:
                                dst_dict[k] = v
            _foreach_copy_safe(copy_dsts, copy_srcs)
            return p_snap, o_snaps

        p_snap = [p.detach().clone() for p in params]
        o_snaps: List[Dict[torch.nn.Parameter, Dict[str, Any]]] = []
        for opt in optimizers:
            st_snap: Dict[torch.nn.Parameter, Dict[str, Any]] = {}
            for p, s in opt.state.items():
                if s:
                    st_snap[p] = {
                        k: (v.detach().clone() if isinstance(v, torch.Tensor) else v)
                        for k, v in s.items()
                    }
            o_snaps.append(st_snap)
        return p_snap, o_snaps


def _restore_model_and_optimizers(
    params: Sequence[torch.nn.Parameter],
    optimizers: Sequence[torch.optim.Optimizer],
    snap: Tuple[List[torch.Tensor], List[Dict[torch.nn.Parameter, Dict[str, Any]]]],
) -> None:
    """Restore model parameters & optimizer states cleanly via `_foreach_copy_` (including empty step-0 states)."""
    p_snap, o_snaps = snap
    with torch.no_grad():
        copy_dsts: List[torch.Tensor] = []
        copy_srcs: List[torch.Tensor] = []
        for p, s_p in zip(params, p_snap):
            copy_dsts.append(p.detach())
            copy_srcs.append(s_p)
        for opt, st_snap in zip(optimizers, o_snaps):
            for p in list(opt.state.keys()):
                if p not in st_snap:
                    del opt.state[p]
            for p, s_dict in st_snap.items():
                dst = opt.state.get(p)
                if dst is None:
                    opt.state[p] = {
                        k: (v.detach().clone() if isinstance(v, torch.Tensor) else v)
                        for k, v in s_dict.items()
                    }
                else:
                    for dk in list(dst.keys()):
                        if dk not in s_dict:
                            del dst[dk]
                    for k, v in s_dict.items():
                        if isinstance(v, torch.Tensor):
                            cur = dst.get(k)
                            if (
                                isinstance(cur, torch.Tensor)
                                and cur.shape == v.shape
                                and cur.device == v.device
                                and cur.dtype == v.dtype
                            ):
                                copy_dsts.append(cur)
                                copy_srcs.append(v)
                            else:
                                dst[k] = v.detach().clone()
                        else:
                            dst[k] = v
        _foreach_copy_safe(copy_dsts, copy_srcs)


def _cpu_clone_state(obj: Any) -> Any:
    """Recursively detach and copy tensors to CPU so async torch.save never touches live GPU state."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to(device="cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _cpu_clone_state(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cpu_clone_state(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_cpu_clone_state(v) for v in obj)
    return obj


def _pack_epoch_minibatches(
    traj_groups: Sequence[Tuple[int, int, np.ndarray]],
    traj_turn_slots: Sequence[Tuple[np.ndarray, np.ndarray]],
    hook_np: np.ndarray,
    num_hooks: int,
    bs: int,
    device: torch.device,
    need_hook_dispatch: bool,
    pad_to_bs: bool = False,
    num_cands_np: Optional[np.ndarray] = None,
    return_pad_meta: bool = False,
):
    """Pack one shuffled epoch of trajectories into GPU-resident minibatches with batched H2D transfers.

    Trajectories inside each minibatch are sorted by turn count descending so cuDNN's
    `pack_padded_sequence(..., enforce_sorted=True)` runs with zero H2D sort transfers.
    When `pad_to_bs=True` (used with `--torch-compile`), pads each bin with `mb_len < bs` to exact
    static length `bs` (emitting a float32 `valid_mb` mask) and computes `k_eff = 8 if max_k <= 8 else 16`
    so CUDA graphs see at most 2 static shapes: `(bs, 8)` and `(bs, 16)`.
    """
    n_traj = len(traj_groups)
    if n_traj == 0:
        return []
    group_order = list(range(n_traj))
    random.shuffle(group_order)

    raw_bins: List[List[int]] = []
    cur_bin: List[int] = []
    cur_len = 0
    for g_ord in group_order:
        seg_len = int(traj_groups[g_ord][2].shape[0])
        if cur_len > 0 and cur_len + seg_len > bs:
            raw_bins.append(cur_bin)
            cur_bin = []
            cur_len = 0
        cur_bin.append(g_ord)
        cur_len += seg_len
    if cur_bin:
        raw_bins.append(cur_bin)

    idx_parts: List[np.ndarray] = []
    traj_parts: List[np.ndarray] = []
    turn_parts: List[np.ndarray] = []
    sidx_parts: List[np.ndarray] = []
    valid_parts: List[np.ndarray] = []
    order_parts: List[np.ndarray] = []
    inv_parts: List[np.ndarray] = []
    valid_mb_parts: List[np.ndarray] = []
    meta: List[Tuple[int, int, int, int, Optional[torch.Tensor], Optional[List[int]], bool, int]] = []
    emit_meta = bool(pad_to_bs or return_pad_meta)

    for g_bin in raw_bins:
        # Sort trajectories within this minibatch by turn-length descending for enforce_sorted=True!
        g_bin.sort(key=lambda g_o: int(traj_turn_slots[g_o][0].shape[0]), reverse=True)
        cur_idxs = [traj_groups[g_o][2] for g_o in g_bin]
        cur_lens = [int(p.shape[0]) for p in cur_idxs]
        cur_firsts = [traj_turn_slots[g_o][0] for g_o in g_bin]
        cur_slots = [traj_turn_slots[g_o][1] for g_o in g_bin]

        mb_cat = np.concatenate(cur_idxs, axis=0)
        real_len = int(mb_cat.shape[0])
        pad_n = (bs - real_len) if (pad_to_bs and real_len < bs) else 0
        eff_len = real_len + pad_n
        has_pad = pad_n > 0

        if has_pad:
            mb_cat_eff = np.concatenate([mb_cat, np.repeat(mb_cat[-1:], pad_n)], axis=0)
            v_mb_np = np.empty(eff_len, dtype=np.float32)
            v_mb_np[:real_len] = 1.0
            v_mb_np[real_len:] = 0.0
            valid_mb_parts.append(v_mb_np)
        else:
            mb_cat_eff = mb_cat
            if pad_to_bs:
                valid_mb_parts.append(np.ones(eff_len, dtype=np.float32))
        idx_parts.append(mb_cat_eff)

        if pad_to_bs and num_cands_np is not None and real_len > 0:
            max_k = int(num_cands_np[mb_cat].max())
            k_eff = 8 if max_k <= 8 else MAJOR_MAX_CANDS
        else:
            k_eff = MAJOR_MAX_CANDS

        num_b = len(cur_lens)
        seq_lens = [int(f.shape[0]) for f in cur_firsts]
        max_len = max(seq_lens) if seq_lens else 0
        min_len = min(seq_lens) if seq_lens else 0
        if max_len > 0:
            step_idx_np = np.zeros((num_b, max_len), dtype=np.int64)
            valid_np = np.zeros((num_b, max_len), dtype=bool)
            offset = 0
            for b_idx in range(num_b):
                f_off = cur_firsts[b_idx]
                sl = int(f_off.shape[0])
                step_idx_np[b_idx, :sl] = f_off + offset
                valid_np[b_idx, :sl] = True
                offset += cur_lens[b_idx]
            step_traj_np = np.repeat(np.arange(num_b, dtype=np.int64), np.asarray(cur_lens, dtype=np.int64))
            step_turn_np = np.concatenate(cur_slots, axis=0)
            if has_pad:
                step_traj_np = np.concatenate([step_traj_np, np.repeat(step_traj_np[-1:], pad_n)], axis=0)
                step_turn_np = np.concatenate([step_turn_np, np.repeat(step_turn_np[-1:], pad_n)], axis=0)
            sidx_parts.append(step_idx_np.reshape(-1))
            valid_parts.append(valid_np.reshape(-1))
            traj_parts.append(step_traj_np)
            turn_parts.append(step_turn_np)
            seq_lens_t: Optional[torch.Tensor] = torch.tensor(seq_lens, dtype=torch.int64)
        else:
            seq_lens_t = None

        counts_mb: Optional[List[int]] = None
        if need_hook_dispatch:
            h_mb = hook_np[mb_cat_eff]
            counts_mb = np.bincount(h_mb, minlength=num_hooks).tolist()
            ord_np = np.argsort(h_mb, kind="stable").astype(np.int64, copy=False)
            inv_np = np.empty_like(ord_np)
            inv_np[ord_np] = np.arange(eff_len, dtype=np.int64)
            order_parts.append(ord_np)
            inv_parts.append(inv_np)

        meta.append((eff_len, num_b, max_len, min_len, seq_lens_t, counts_mb, has_pad, k_eff))

    # Single batched H2D transfer per index buffer for the whole epoch
    all_idx_t = _to_dev(torch.from_numpy(np.concatenate(idx_parts, axis=0)), device)
    all_traj_t = _to_dev(torch.from_numpy(np.concatenate(traj_parts, axis=0)), device) if traj_parts else None
    all_turn_t = _to_dev(torch.from_numpy(np.concatenate(turn_parts, axis=0)), device) if turn_parts else None
    all_sidx_t = _to_dev(torch.from_numpy(np.concatenate(sidx_parts, axis=0)), device) if sidx_parts else None
    all_valid_t = _to_dev(torch.from_numpy(np.concatenate(valid_parts, axis=0)), device) if valid_parts else None
    all_ord_t = _to_dev(torch.from_numpy(np.concatenate(order_parts, axis=0)), device) if order_parts else None
    all_inv_t = _to_dev(torch.from_numpy(np.concatenate(inv_parts, axis=0)), device) if inv_parts else None
    all_valid_mb_t = (
        _to_dev(torch.from_numpy(np.concatenate(valid_mb_parts, axis=0)), device)
        if valid_mb_parts
        else None
    )

    out: List[Any] = []
    step_off = 0
    grid_off = 0
    for eff_len, num_b, max_len, min_len, seq_lens_t, counts_mb, has_pad, k_eff in meta:
        idx_sl = all_idx_t[step_off : step_off + eff_len]
        if max_len > 0 and all_sidx_t is not None and all_valid_t is not None and all_traj_t is not None and all_turn_t is not None:
            g_elems = num_b * max_len
            mb_grp: Optional[PlanMemoryGroup] = PlanMemoryGroup(
                num_steps=eff_len,
                num_traj=num_b,
                max_len=max_len,
                min_len=min_len,
                step_idx=all_sidx_t[grid_off : grid_off + g_elems].view(num_b, max_len),
                valid_mask=all_valid_t[grid_off : grid_off + g_elems].view(num_b, max_len),
                step_traj_idx=all_traj_t[step_off : step_off + eff_len],
                step_turn_slot=all_turn_t[step_off : step_off + eff_len],
                step_src_idx=None,
                seq_lens=seq_lens_t,
            )
            grid_off += g_elems
        else:
            mb_grp = None

        if need_hook_dispatch and all_ord_t is not None and all_inv_t is not None and counts_mb is not None:
            mb_hd: Optional[Tuple[torch.Tensor, torch.Tensor, List[int]]] = (
                all_ord_t[step_off : step_off + eff_len],
                all_inv_t[step_off : step_off + eff_len],
                counts_mb,
            )
        else:
            mb_hd = None

        if emit_meta:
            valid_mb_sl = (
                all_valid_mb_t[step_off : step_off + eff_len]
                if (all_valid_mb_t is not None and (has_pad or pad_to_bs))
                else None
            )
            out.append((idx_sl, mb_grp, mb_hd, valid_mb_sl, k_eff))
        else:
            out.append((idx_sl, mb_grp, mb_hd))
        step_off += eff_len
    return out


# ---------------------------------------------------------------------------
# Role PPO Helper for City-State & Barbarian Independent Learners
# ---------------------------------------------------------------------------
def _pack_role_records_np(
    records: Sequence[MinorTrajRecord],
    returns_list: Sequence[np.ndarray],
) -> Dict[str, np.ndarray]:
    bsz = len(records)
    hook_id = np.zeros(bsz, dtype=np.int64)
    s = np.zeros((bsz, MINOR_D_S), dtype=np.float32)
    base_scores = np.full((bsz, MINOR_MAX_CANDS), -1e9, dtype=np.float32)
    cands = np.zeros((bsz, MINOR_MAX_CANDS, MINOR_D_C), dtype=np.float32)
    cand_mask = np.zeros((bsz, MINOR_MAX_CANDS), dtype=bool)
    chosen_idx = np.zeros(bsz, dtype=np.int64)
    behav_lp = np.zeros(bsz, dtype=np.float32)
    temps = np.ones(bsz, dtype=np.float32)

    for i, r in enumerate(records):
        k = min(r.num_cands, MINOR_MAX_CANDS)
        hook_id[i] = r.hook_id
        s[i] = r.s
        base_scores[i, :k] = r.base_scores[:k]
        cands[i, :k] = r.cands[:k]
        cand_mask[i, :k] = True
        chosen_idx[i] = min(r.chosen_idx, k - 1)
        behav_lp[i] = r.log_prob
        temps[i] = max(r.temp, 1e-4)

    returns_np = (
        np.concatenate(returns_list, axis=0).astype(np.float32, copy=False)
        if returns_list
        else np.empty(0, dtype=np.float32)
    )
    return {
        "hook_id": hook_id,
        "s": s,
        "base_scores": base_scores,
        "cands": cands,
        "cand_mask": cand_mask,
        "chosen_idx": chosen_idx,
        "behav_log_prob": behav_lp,
        "temp": temps,
        "returns": returns_np,
    }


def _parse_and_collate_role_streams_worker(
    raw_specs: Sequence[Tuple[int, str, bytes, str, Optional[Dict[int, bool]], int, float]],
) -> Tuple[Dict[str, np.ndarray], List[Tuple[int, str]]]:
    """ProcessPool worker: decode MTR1 raw_bytes + compute_role_returns + pack NumPy arrays (zero main GIL!)."""
    records: List[MinorTrajRecord] = []
    returns_list: List[np.ndarray] = []
    failed: List[Tuple[int, str]] = []
    for orig_idx, role_name, raw_bytes, match_id, alive_at_end, max_game_turn, minor_gamma in raw_specs:
        role_int = ROLE_CITY_STATE if role_name == "citystate" else ROLE_BARBARIAN
        try:
            raw_recs = read_minor_traj_bytes(raw_bytes, episode_id=match_id)
            raw_recs = [r for r in raw_recs if r.role == role_int]
            if raw_recs:
                if role_int == ROLE_CITY_STATE:
                    ordered, rets = compute_role_returns(
                        raw_recs,
                        role=ROLE_CITY_STATE,
                        gamma=minor_gamma,
                        alive_at_end=alive_at_end,
                        max_game_turn=max_game_turn,
                    )
                else:
                    ordered, rets = compute_role_returns(
                        raw_recs,
                        role=ROLE_BARBARIAN,
                        gamma=minor_gamma,
                    )
                if ordered:
                    records.extend(ordered)
                    returns_list.append(rets)
        except Exception as exc:
            failed.append((orig_idx, f"{type(exc).__name__}: {exc}"))
            continue
    return _pack_role_records_np(records, returns_list), failed


def _collate_role_streams_np(
    streams: Sequence[ParsedRoleStream],
    parse_pool: Optional[concurrent.futures.ProcessPoolExecutor] = None,
) -> Dict[str, np.ndarray]:
    """Decode & collate role streams into contiguous CPU NumPy arrays without mutating ring streams.

    Never writes decoded `st.records` / `st.returns` back onto `ParsedRoleStream` (keeps ring RAM tiny!).
    When `parse_pool` is supplied, offloads `raw_bytes` decoding + return calculation to a worker process
    (zero main-process GIL contention!). On corrupt stream decode, logs once and clears `st.raw_bytes = None`.
    """
    pre_records: List[MinorTrajRecord] = []
    pre_returns: List[np.ndarray] = []
    raw_specs: List[Tuple[int, str, bytes, str, Optional[Dict[int, bool]], int, float]] = []
    for idx, st in enumerate(streams):
        if st.records:
            pre_records.extend(st.records)
            pre_returns.append(st.returns)
        elif st.raw_bytes:
            raw_specs.append((
                idx,
                st.role_name,
                st.raw_bytes,
                st.match_id,
                dict(st.alive_at_end) if st.alive_at_end is not None else None,
                int(st.max_game_turn),
                float(st.minor_gamma),
            ))

    raw_np: Optional[Dict[str, np.ndarray]] = None
    failed: List[Tuple[int, str]] = []
    if raw_specs:
        if parse_pool is not None:
            try:
                max_w = max(1, int(getattr(parse_pool, "_max_workers", 4) or 4))
                n_chunks = min(len(raw_specs), max_w)
                if n_chunks > 1:
                    chunk_sz = (len(raw_specs) + n_chunks - 1) // n_chunks
                    futs = [
                        parse_pool.submit(_parse_and_collate_role_streams_worker, raw_specs[i : i + chunk_sz])
                        for i in range(0, len(raw_specs), chunk_sz)
                    ]
                    parts_np: List[Dict[str, np.ndarray]] = []
                    for fut in futs:
                        p_np, p_fail = fut.result()
                        if p_fail:
                            failed.extend(p_fail)
                        if p_np is not None and int(p_np["hook_id"].shape[0]) > 0:
                            parts_np.append(p_np)
                    if len(parts_np) == 1:
                        raw_np = parts_np[0]
                    elif parts_np:
                        raw_np = {k: np.concatenate([p[k] for p in parts_np], axis=0) for k in parts_np[0]}
                    else:
                        raw_np = _pack_role_records_np([], [])
                else:
                    raw_np, failed = parse_pool.submit(_parse_and_collate_role_streams_worker, raw_specs).result()
            except RuntimeError:
                raw_np, failed = _parse_and_collate_role_streams_worker(raw_specs)
        else:
            raw_np, failed = _parse_and_collate_role_streams_worker(raw_specs)

    for orig_idx, err_msg in failed:
        st_bad = streams[orig_idx]
        _log(f"[{st_bad.role_name}] warning: dropping corrupt minor stream {st_bad.match_id}: {err_msg}")
        st_bad.raw_bytes = None

    if pre_records and raw_np is not None and raw_np["hook_id"].shape[0] > 0:
        pre_np = _pack_role_records_np(pre_records, pre_returns)
        return {k: np.concatenate([pre_np[k], raw_np[k]], axis=0) for k in pre_np}
    if pre_records:
        return _pack_role_records_np(pre_records, pre_returns)
    if raw_np is not None:
        return raw_np
    return _pack_role_records_np([], [])


def _collate_role_streams(
    streams: Sequence[ParsedRoleStream],
    device: torch.device,
    parse_pool: Optional[concurrent.futures.ProcessPoolExecutor] = None,
) -> Dict[str, torch.Tensor]:
    arrs = _collate_role_streams_np(streams, parse_pool=parse_pool)
    return {k: _to_dev(torch.from_numpy(v), device) for k, v in arrs.items()}


def _parse_and_collate_tactical_worker(
    stream_specs: Sequence[Tuple[Any, ...]],
    max_recs: int = 16384,
) -> Optional[Dict[str, np.ndarray]]:
    """ProcessPool worker: decode TTR1/TTR2 bytes + compute blended rewards + stride + pack NumPy arrays (zero main GIL!)."""
    records: List[TacticalTrajRecord] = []
    rew_list: List[float] = []
    for sp_item in stream_specs:
        raw_bytes, player_r_win, cities_captured, cities_lost = sp_item[:4]
        major_mask = int(sp_item[4]) if len(sp_item) > 4 else -1
        if not raw_bytes:
            continue
        try:
            st_records = load_ttr1_bytes(raw_bytes)
        except Exception:
            continue
        if major_mask >= 0:
            st_records = [r for r in st_records if (major_mask >> int(r.player_id)) & 1]
        if not st_records:
            continue
        has_win = bool(player_r_win)
        for rec in st_records:
            local_battle = compute_tactical_reward(rec)
            if int(rec.hook_id) == TH3_POSITION_RERANK and rec.cands.shape[0] > 0:
                c_pos = rec.cands[min(int(rec.chosen_idx), int(rec.cands.shape[0]) - 1)]
                pos_bonus = (
                    0.35 * float(c_pos[TACT_CAND_IDX["terrain_def_norm"]])
                    + 0.25 * float(c_pos[TACT_CAND_IDX["flank_friendly_adj"]])
                    + 0.30 * max(
                        0.0,
                        float(rec.s[TACT_CTX_IDX["cur_plot_danger_norm"]])
                        - float(c_pos[TACT_CAND_IDX["next_turn_danger_norm"]]),
                    )
                )
                local_battle = float(np.clip(local_battle + pos_bonus, -6.0, 6.0))
            if has_win:
                pid = int(rec.player_id)
                r_win_p = float(player_r_win.get(pid, 0.0))
                caps_p = int(cities_captured.get(pid, 0))
                lost_p = int(cities_lost.get(pid, 0))
                game_win_term = float(np.clip(
                    2.0 * r_win_p + 0.40 * min(caps_p, 5) - 0.65 * min(lost_p, 5),
                    -6.0,
                    6.0,
                ))
                blended = 0.50 * local_battle + 0.50 * game_win_term
            else:
                blended = local_battle
            records.append(rec)
            rew_list.append(blended)
    if not records:
        return None
    rewards_arr = np.asarray(rew_list, dtype=np.float32)
    if len(records) > max_recs:
        stride = np.linspace(0, len(records) - 1, num=max_recs, dtype=np.int64)
        records = [records[int(i)] for i in stride]
        rewards_arr = rewards_arr[stride]

    n = len(records)
    max_k = min(TACT_MAX_CANDS, max(r.cands.shape[0] for r in records))
    s_arr = np.zeros((n, TACT_D_S), dtype=np.float32)
    c_arr = np.zeros((n, max_k, TACT_D_C), dtype=np.float32)
    base_arr = np.zeros((n, max_k), dtype=np.float32)
    mask_arr = np.zeros((n, max_k), dtype=np.bool_)
    hook_arr = np.zeros((n,), dtype=np.int64)
    act_arr = np.zeros((n,), dtype=np.int64)
    old_lp_arr = np.zeros((n,), dtype=np.float32)
    temp_arr = np.ones((n,), dtype=np.float32)

    strat_dim = 0
    for r in records:
        if r.strat_m is not None:
            strat_dim = int(r.strat_m.shape[0])
            break
    strat_arr: Optional[np.ndarray] = (
        np.zeros((n, strat_dim), dtype=np.float32) if strat_dim > 0 else None
    )

    for i, r in enumerate(records):
        k = min(max_k, r.cands.shape[0])
        s_arr[i] = r.s
        c_arr[i, :k] = r.cands[:k]
        base_arr[i, :k] = r.base_scores[:k]
        mask_arr[i, :k] = True
        hook_arr[i] = max(0, min(TACT_NUM_HOOKS - 1, int(r.hook_id)))
        act_arr[i] = min(r.chosen_idx, k - 1)
        old_lp_arr[i] = r.log_prob
        temp_arr[i] = max(1e-3, r.temp)
        if strat_arr is not None and r.strat_m is not None:
            strat_arr[i] = r.strat_m

    out: Dict[str, np.ndarray] = {
        "s": s_arr,
        "cands": c_arr,
        "base_scores": base_arr,
        "mask": mask_arr,
        "hook_ids": hook_arr,
        "actions": act_arr,
        "old_log_probs": old_lp_arr,
        "temps": temp_arr,
        "rewards": rewards_arr.astype(np.float32, copy=False),
    }
    if strat_arr is not None:
        out["strat_m"] = strat_arr
    return out


def _pack_bucketed_diplo_or_civics_np(
    records: Sequence[Any],
    rewards: np.ndarray,
) -> Dict[str, Any]:
    """Pack Diplo/Civics records + GAE trajectories + (hook_id, num_cands) buckets into compact NumPy arrays."""
    s_all = np.stack([r.s for r in records]).astype(np.float32, copy=False)
    z_all = np.stack([r.z for r in records]).astype(np.float32, copy=False)
    h_all = np.asarray([r.hook_id for r in records], dtype=np.int64)
    old_lp_all = np.asarray([r.log_prob for r in records], dtype=np.float32)
    chosen_all = np.asarray([r.chosen_idx for r in records], dtype=np.int64)
    temp_all = np.asarray([max(1e-4, r.temp) for r in records], dtype=np.float32)

    strat_dim = 0
    for r in records:
        sm = getattr(r, "strat_m", None)
        if sm is not None:
            strat_dim = int(sm.shape[0])
            break
    strat_all: Optional[np.ndarray] = None
    if strat_dim > 0:
        strat_all = np.zeros((len(records), strat_dim), dtype=np.float32)
        for idx, r in enumerate(records):
            sm = getattr(r, "strat_m", None)
            if sm is not None:
                strat_all[idx] = sm

    by_ep_player: Dict[Tuple[str, int], List[int]] = collections.defaultdict(list)
    buckets_raw: Dict[Tuple[int, int], List[int]] = collections.defaultdict(list)
    for idx, r in enumerate(records):
        by_ep_player[(r.episode_id, r.player_id)].append(idx)
        buckets_raw[(int(r.hook_id), int(r.num_cands))].append(idx)

    gae_groups: List[Tuple[np.ndarray, np.ndarray]] = []
    for idxs in by_ep_player.values():
        idxs.sort(key=lambda i: records[i].turn)
        idxs_arr = np.asarray(idxs, dtype=np.int64)
        if len(idxs) > 1:
            turns = np.asarray([int(records[i].turn) for i in idxs], dtype=np.int64)
            dt_arr = np.maximum(0, turns[1:] - turns[:-1])
        else:
            dt_arr = np.empty(0, dtype=np.int64)
        gae_groups.append((idxs_arr, dt_arr))

    buckets: List[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
    for (hook_id, num_cands), idxs in buckets_raw.items():
        b_arr = np.stack([records[i].base_scores for i in idxs]).astype(np.float32, copy=False)
        c_arr = np.stack([records[i].cands for i in idxs]).astype(np.float32, copy=False)
        buckets.append((hook_id, num_cands, np.asarray(idxs, dtype=np.int64), b_arr, c_arr))

    out: Dict[str, Any] = {
        "s": s_all,
        "z": z_all,
        "hook_id": h_all,
        "old_lp": old_lp_all,
        "chosen": chosen_all,
        "temp": temp_all,
        "rewards": rewards.astype(np.float32, copy=False),
        "gae_groups": gae_groups,
        "buckets": buckets,
    }
    if strat_all is not None:
        out["strat_m"] = strat_all
    return out


def _merge_tactical_parts_np(
    parts: Sequence[Optional[Dict[str, np.ndarray]]],
    max_recs: int = 16384,
) -> Optional[Dict[str, np.ndarray]]:
    valid = [p for p in parts if p is not None and int(p["hook_ids"].shape[0]) > 0]
    if not valid:
        return None
    if len(valid) == 1:
        out = valid[0]
        n_tot = int(out["hook_ids"].shape[0])
        if n_tot > max_recs:
            stride = np.linspace(0, n_tot - 1, num=max_recs, dtype=np.int64)
            return {k: v[stride] for k, v in out.items()}
        return out
    n_tot = sum(int(p["hook_ids"].shape[0]) for p in valid)
    max_k = max(int(p["cands"].shape[1]) for p in valid)
    c_arr = np.zeros((n_tot, max_k, TACT_D_C), dtype=np.float32)
    b_arr = np.zeros((n_tot, max_k), dtype=np.float32)
    m_arr = np.zeros((n_tot, max_k), dtype=np.bool_)
    strat_dim = 0
    for p in valid:
        sm = p.get("strat_m")
        if sm is not None:
            strat_dim = int(sm.shape[1])
            break
    strat_arr: Optional[np.ndarray] = (
        np.zeros((n_tot, strat_dim), dtype=np.float32) if strat_dim > 0 else None
    )
    cur = 0
    for p in valid:
        m_p = int(p["hook_ids"].shape[0])
        k_p = int(p["cands"].shape[1])
        c_arr[cur : cur + m_p, :k_p] = p["cands"]
        b_arr[cur : cur + m_p, :k_p] = p["base_scores"]
        m_arr[cur : cur + m_p, :k_p] = p["mask"]
        if strat_arr is not None:
            sm_p = p.get("strat_m")
            if sm_p is not None:
                strat_arr[cur : cur + m_p] = sm_p
        cur += m_p
    merged: Dict[str, np.ndarray] = {
        "s": np.concatenate([p["s"] for p in valid], axis=0),
        "cands": c_arr,
        "base_scores": b_arr,
        "mask": m_arr,
        "hook_ids": np.concatenate([p["hook_ids"] for p in valid], axis=0),
        "actions": np.concatenate([p["actions"] for p in valid], axis=0),
        "old_log_probs": np.concatenate([p["old_log_probs"] for p in valid], axis=0),
        "temps": np.concatenate([p["temps"] for p in valid], axis=0),
        "rewards": np.concatenate([p["rewards"] for p in valid], axis=0),
    }
    if strat_arr is not None:
        merged["strat_m"] = strat_arr
    if n_tot > max_recs:
        stride = np.linspace(0, n_tot - 1, num=max_recs, dtype=np.int64)
        merged = {k: v[stride] for k, v in merged.items()}
    return merged


def _merge_bucketed_diplo_or_civics_parts(
    parts: Sequence[Optional[Dict[str, Any]]],
) -> Optional[Dict[str, Any]]:
    valid = [p for p in parts if p is not None and int(p["hook_id"].shape[0]) > 0]
    if not valid:
        return None
    if len(valid) == 1:
        return valid[0]
    gae_groups: List[Tuple[np.ndarray, np.ndarray]] = []
    bucket_map: Dict[Tuple[int, int], Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]] = {}
    offset = 0
    strat_dim = 0
    for p in valid:
        n_p = int(p["hook_id"].shape[0])
        if strat_dim == 0:
            sm = p.get("strat_m")
            if sm is not None:
                strat_dim = int(sm.shape[1])
        for idxs_arr, dt_arr in p["gae_groups"]:
            gae_groups.append((idxs_arr + offset, dt_arr))
        for hook_id, num_cands, idxs_arr, b_arr, c_arr in p["buckets"]:
            key = (int(hook_id), int(num_cands))
            if key not in bucket_map:
                bucket_map[key] = ([], [], [])
            bucket_map[key][0].append(idxs_arr + offset)
            bucket_map[key][1].append(b_arr)
            bucket_map[key][2].append(c_arr)
        offset += n_p
    buckets: List[Tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
    for (hook_id, num_cands), (idx_parts, b_parts, c_parts) in bucket_map.items():
        buckets.append((
            hook_id,
            num_cands,
            np.concatenate(idx_parts, axis=0),
            np.concatenate(b_parts, axis=0),
            np.concatenate(c_parts, axis=0),
        ))
    merged: Dict[str, Any] = {
        "s": np.concatenate([p["s"] for p in valid], axis=0),
        "z": np.concatenate([p["z"] for p in valid], axis=0),
        "hook_id": np.concatenate([p["hook_id"] for p in valid], axis=0),
        "old_lp": np.concatenate([p["old_lp"] for p in valid], axis=0),
        "chosen": np.concatenate([p["chosen"] for p in valid], axis=0),
        "temp": np.concatenate([p["temp"] for p in valid], axis=0),
        "rewards": np.concatenate([p["rewards"] for p in valid], axis=0),
        "gae_groups": gae_groups,
        "buckets": buckets,
    }
    if strat_dim > 0:
        merged["strat_m"] = np.concatenate(
            [
                p["strat_m"]
                if p.get("strat_m") is not None
                else np.zeros((int(p["hook_id"].shape[0]), strat_dim), dtype=np.float32)
                for p in valid
            ],
            axis=0,
        )
    return merged


def _parse_and_collate_diplo_worker(
    stream_specs: Sequence[Tuple[Any, ...]],
    horizon_turns: int = 25,
) -> Optional[Dict[str, Any]]:
    """ProcessPool worker: decode DTR1/DTR2 bytes + compute_diplo_rewards + pack NumPy arrays (zero main GIL!)."""
    records: List[DiploTrajRecord] = []
    rew_parts: List[np.ndarray] = []
    for sp_item in stream_specs:
        raw_bytes, match_id, player_r_win = sp_item[:3]
        major_mask = int(sp_item[3]) if len(sp_item) > 3 else -1
        try:
            st_recs = load_dtr1_bytes(raw_bytes, base_ep=match_id or "<bytes>")
        except Exception:
            continue
        if major_mask >= 0:
            st_recs = [r for r in st_recs if (major_mask >> int(r.player_id)) & 1]
        if not st_recs:
            continue
        st_rews = compute_diplo_rewards(
            st_recs,
            terminal_win_bonus=player_r_win if player_r_win else None,
            horizon_turns=horizon_turns,
        )
        records.extend(st_recs)
        rew_parts.append(st_rews)
    if not records:
        return None
    rewards = np.concatenate(rew_parts, axis=0).astype(np.float32, copy=False)
    return _pack_bucketed_diplo_or_civics_np(records, rewards)


def _parse_and_collate_civics_worker(
    stream_specs: Sequence[Tuple[Any, ...]],
    horizon_turns: int = 30,
) -> Optional[Dict[str, Any]]:
    """ProcessPool worker: decode CFR1 bytes + compute_civics_rewards + pack NumPy arrays (zero main GIL!)."""
    records: List[CivicsTrajRecord] = []
    rew_parts: List[np.ndarray] = []
    for sp_item in stream_specs:
        raw_bytes, match_id, player_r_win = sp_item[:3]
        major_mask = int(sp_item[3]) if len(sp_item) > 3 else -1
        try:
            st_recs = load_cfr1_bytes(raw_bytes, base_ep=match_id or "<bytes>")
        except Exception:
            continue
        if major_mask >= 0:
            st_recs = [r for r in st_recs if (major_mask >> int(r.player_id)) & 1]
        if not st_recs:
            continue
        if match_id:
            for _r in st_recs:
                _r.episode_id = match_id
        st_rews = compute_civics_rewards(
            st_recs,
            terminal_win_bonus=player_r_win if player_r_win else None,
            horizon_turns=horizon_turns,
        )
        records.extend(st_recs)
        rew_parts.append(st_rews)
    if not records:
        return None
    rewards = np.concatenate(rew_parts, axis=0).astype(np.float32, copy=False)
    return _pack_bucketed_diplo_or_civics_np(records, rewards)


def _parse_and_collate_econ_worker(
    stream_specs: Sequence[Tuple[Any, ...]],
    horizon_turns: int = 25,
) -> Optional[Dict[str, Any]]:
    """ProcessPool worker: decode ETR1 bytes + compute_econ_rewards + pack NumPy arrays (zero main GIL!)."""
    records: List[EconTrajRecord] = []
    rew_parts: List[np.ndarray] = []
    for sp_item in stream_specs:
        raw_bytes, match_id, player_r_win = sp_item[:3]
        major_mask = int(sp_item[3]) if len(sp_item) > 3 else -1
        try:
            st_recs = load_etr1_bytes(raw_bytes, base_ep=match_id or "<bytes>")
        except Exception:
            continue
        if major_mask >= 0:
            st_recs = [r for r in st_recs if (major_mask >> int(r.player_id)) & 1]
        if not st_recs:
            continue
        if match_id:
            for _r in st_recs:
                _r.episode_id = match_id
        st_rews = compute_econ_rewards(
            st_recs,
            terminal_win_bonus=player_r_win if player_r_win else None,
            horizon_turns=horizon_turns,
        )
        records.extend(st_recs)
        rew_parts.append(st_rews)
    if not records:
        return None
    rewards = np.concatenate(rew_parts, axis=0).astype(np.float32, copy=False)
    return _pack_bucketed_diplo_or_civics_np(records, rewards)


def _compute_gae_from_groups_np(
    gae_groups: Sequence[Tuple[np.ndarray, np.ndarray]],
    rewards: np.ndarray,
    values: np.ndarray,
    n: int,
    gamma: float,
    gae_lambda: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact bit-identical GAE computation on pre-sorted `(idxs_arr, dt_arr)` groups (no Python record objects)."""
    advantages = np.zeros(n, dtype=np.float32)
    returns = np.zeros(n, dtype=np.float32)
    gl = gamma * gae_lambda
    for idxs_arr, dt_arr in gae_groups:
        m = int(idxs_arr.shape[0])
        gae = 0.0
        for pos in range(m - 1, -1, -1):
            i = int(idxs_arr[pos])
            vi = float(values[i])
            if pos + 1 < m:
                dt = int(dt_arr[pos])
                disc = gamma ** dt
                next_v = float(values[int(idxs_arr[pos + 1])])
                lam_disc = gl ** dt
            else:
                disc = 0.0
                next_v = 0.0
                lam_disc = 0.0
            delta = float(rewards[i]) + disc * next_v - vi
            gae = delta + lam_disc * gae
            advantages[i] = gae
            returns[i] = gae + vi
    adv_std = float(advantages.std())
    if adv_std > 1e-6:
        advantages = (advantages - float(advantages.mean())) / (adv_std + 1e-8)
    return advantages, returns


def _ppo_update_tactical_fast(
    model: TacticalMicroNet,
    batch_np: Dict[str, np.ndarray],
    opt_actor: torch.optim.Optimizer,
    opt_critic: torch.optim.Optimizer,
    cfg: TacticalPPOConfig,
    device: torch.device,
    unscaled_kl_ent: bool = False,
    use_amp: bool = False,
    clip_rho: float = 1.5,
) -> Dict[str, float]:
    """Zero-sync fast PPO update for TacticalMicroNet with off-policy start_lp + rho_pg IS correction."""
    n = int(batch_np["hook_ids"].shape[0])
    if n == 0:
        return {"num_records": 0.0}

    s_all = _to_dev(torch.from_numpy(batch_np["s"]), device)
    c_all = _to_dev(torch.from_numpy(batch_np["cands"]), device)
    base_all = _to_dev(torch.from_numpy(batch_np["base_scores"]), device)
    mask_all = _to_dev(torch.from_numpy(batch_np["mask"]), device)
    hook_np = batch_np["hook_ids"]
    hook_all = _to_dev(torch.from_numpy(hook_np), device)
    act_all = _to_dev(torch.from_numpy(batch_np["actions"]), device)
    behav_lp_all = _to_dev(torch.from_numpy(batch_np["old_log_probs"]), device)
    temp_col = _to_dev(torch.from_numpy(batch_np["temps"]), device).unsqueeze(-1)
    rew_all = _to_dev(torch.from_numpy(batch_np["rewards"]), device)
    strat_np = batch_np.get("strat_m")
    strat_all: Optional[torch.Tensor] = (
        _to_dev(torch.from_numpy(strat_np), device)
        if (strat_np is not None and int(getattr(model, "d_strat", 0)) > 0)
        else None
    )

    bs = max(1, int(cfg.batch_size))
    num_hooks = int(model.num_hooks)
    clip_rho_v = float(clip_rho)
    use_hl_scale = bool(getattr(model, "use_hl_gauss", False))
    hl_scale = 3.0 if use_hl_scale else 1.0
    model.eval()
    with torch.no_grad():
        init_values = model.value_head(s_all, hook_all) * hl_scale
        advantages = rew_all - init_values
        if n > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-6)
        if unscaled_kl_ent:
            # Anchor r3 baseline log-probs on unscaled T=1.0 logits (never temp-inflated!)
            base_lp_all = F.log_softmax(base_all.masked_fill(~mask_all, -1e9), dim=-1)
        else:
            base_lp_all = F.log_softmax((base_all / temp_col).masked_fill(~mask_all, -1e9), dim=-1)
        # Precompute current-policy start_lp before PPO epochs so PPO ratio & approx_kl are measured
        # against start_lp and off-policy replay drift is weighted by clipped rho_pg!
        start_lp_all = torch.empty(n, dtype=torch.float32, device=device)
        eval_bs = max(bs, 4096)
        for st_e in range(0, n, eval_bs):
            en_e = min(st_e + eval_bs, n)
            ord_e, inv_e, cnt_e = build_hook_dispatch(hook_np[st_e:en_e], num_hooks, device=device)
            if strat_all is not None:
                h_se = model.encode_state(s_all[st_e:en_e], strat_m=strat_all[st_e:en_e])
            else:
                h_se = model.encode_state(s_all[st_e:en_e])
            h_ses = h_se[ord_e]
            c_es = c_all[st_e:en_e][ord_e]
            base_es = base_all[st_e:en_e][ord_e]
            lp_parts: List[torch.Tensor] = []
            off_e = 0
            for h_idx, cnt in enumerate(cnt_e):
                if cnt == 0:
                    continue
                raw_de = model.hooks[h_idx](h_ses[off_e : off_e + cnt], c_es[off_e : off_e + cnt])
                lp_parts.append(base_es[off_e : off_e + cnt] + model.beta[h_idx] * raw_de)
                off_e += cnt
            logits_es = lp_parts[0] if len(lp_parts) == 1 else torch.cat(lp_parts, dim=0)
            logits_e = logits_es[inv_e].float().masked_fill(~mask_all[st_e:en_e], -1e9)
            behav_lp_e = F.log_softmax((logits_e / temp_col[st_e:en_e]).masked_fill(~mask_all[st_e:en_e], -1e9), dim=-1)
            start_lp_all[st_e:en_e] = behav_lp_e.gather(1, act_all[st_e:en_e].unsqueeze(1)).squeeze(1)
        rho_pg_all = torch.clamp(torch.exp(torch.clamp(start_lp_all - behav_lp_all, -10.0, 10.0)), max=clip_rho_v)
    model.train()

    actor_params = [p for name, p in model.named_parameters() if not name.startswith("value_head.")]
    critic_params = list(model.value_head.parameters())
    all_params = actor_params + critic_params
    opts = (opt_actor, opt_critic)

    # Precompute HL-Gauss target distributions ONCE before PPO epochs (zero redundant erf per mb!)
    v_target_hl_probs: Optional[torch.Tensor] = None
    if (
        use_hl_scale
        and hasattr(model, "value_head")
        and getattr(model.value_head, "use_hl_gauss", False)
        and hasattr(model.value_head, "hl_head")
    ):
        with torch.no_grad():
            v_target_hl_probs = model.value_head.hl_head.target_probs((rew_all / hl_scale).clamp(-2.0, 2.0))

    tot_pi_t = torch.zeros((), dtype=torch.float32, device=device)
    tot_vf_t = torch.zeros((), dtype=torch.float32, device=device)
    tot_ent_t = torch.zeros((), dtype=torch.float32, device=device)
    tot_kl_t = torch.zeros((), dtype=torch.float32, device=device)
    tot_akl_t = torch.zeros((), dtype=torch.float32, device=device)
    steps = 0
    bs = max(1, int(cfg.batch_size))
    num_hooks = int(model.num_hooks)
    ep_snap: Optional[Tuple[List[torch.Tensor], List[Dict[torch.nn.Parameter, Dict[str, Any]]]]] = None
    ep_nonfinite_t = torch.zeros((), dtype=torch.bool, device=device)

    for _ in range(cfg.ppo_epochs):
        ep_snap = _snapshot_model_and_optimizers(all_params, opts, buf=ep_snap)
        ep_nonfinite_t.zero_()
        ep_pi_t = torch.zeros((), dtype=torch.float32, device=device)
        ep_vf_t = torch.zeros((), dtype=torch.float32, device=device)
        ep_ent_t = torch.zeros((), dtype=torch.float32, device=device)
        ep_kl_t = torch.zeros((), dtype=torch.float32, device=device)
        epoch_akl_t = torch.zeros((), dtype=torch.float32, device=device)
        epoch_steps = 0
        perm_np = (
            np.arange(n, dtype=np.int64)
            if n <= bs
            else np.random.permutation(n).astype(np.int64, copy=False)
        )
        perm_t = _to_dev(torch.from_numpy(perm_np), device)

        # Precompute CPU hook dispatches for the whole epoch (eliminates nonzero() GPU syncs!)
        mb_plans: List[Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, List[int]]]] = []
        for start in range(0, n, bs):
            end = min(start + bs, n)
            hd = build_hook_dispatch(hook_np[perm_np[start:end]], num_hooks, device=device)
            mb_plans.append((perm_t[start:end], hd))

        for idx, (order, inv_order, counts) in mb_plans:
            s_b = s_all[idx]
            c_b = c_all[idx]
            base_b = base_all[idx]
            mask_b = mask_all[idx]
            hook_b = hook_all[idx]
            act_b = act_all[idx]
            start_lp_b = start_lp_all[idx]
            rho_pg_b = rho_pg_all[idx]
            temp_b = temp_col[idx]
            rew_b = rew_all[idx]
            adv_b = advantages[idx]
            base_lp_b = base_lp_all[idx]

            amp_ctx_sp = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if (use_amp and device.type == "cuda")
                else contextlib.nullcontext()
            )
            with amp_ctx_sp:
                # Exact equivalent of model.forward_mixed with zero nonzero() GPU syncs
                if strat_all is not None:
                    h_s = model.encode_state(s_b, strat_m=strat_all[idx])
                else:
                    h_s = model.encode_state(s_b)
                h_s_s = h_s[order]
                c_s = c_b[order]
                base_s = base_b[order]
                logit_parts: List[torch.Tensor] = []
                off = 0
                for h_idx, cnt in enumerate(counts):
                    if cnt == 0:
                        continue
                    raw_d = model.hooks[h_idx](h_s_s[off : off + cnt], c_s[off : off + cnt])
                    logit_parts.append(base_s[off : off + cnt] + model.beta[h_idx] * raw_d)
                    off += cnt
                logits_s = logit_parts[0] if len(logit_parts) == 1 else torch.cat(logit_parts, dim=0)
                logits = logits_s[inv_order].float().masked_fill(~mask_b, -1e9)

                scaled_logits = (logits / temp_b).masked_fill(~mask_b, -1e9)
                behav_log_probs = F.log_softmax(scaled_logits, dim=-1)
                new_lp = behav_log_probs.gather(1, act_b.unsqueeze(1)).squeeze(1)

                if unscaled_kl_ent:
                    reg_log_probs = F.log_softmax(logits.masked_fill(~mask_b, -1e9), dim=-1)
                else:
                    reg_log_probs = behav_log_probs
                reg_probs = reg_log_probs.exp()
                log_ratio = (new_lp - start_lp_b).clamp(-4.0, 4.0)
                ratio = log_ratio.exp()
                surr1 = ratio * adv_b
                surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_b
                pi_loss = -(rho_pg_b * torch.min(surr1, surr2)).mean()
                ent = -(reg_probs * reg_log_probs.masked_fill(~mask_b, 0.0)).sum(dim=-1).mean()
                kl_r3 = (reg_probs * (reg_log_probs - base_lp_b).masked_fill(~mask_b, 0.0)).sum(dim=-1).mean()

                actor_loss = pi_loss - cfg.ent_coef * ent + cfg.kl_r3_coef * kl_r3
                huber_beta = float(getattr(cfg, "critic_huber_beta", 1.0))
                if v_target_hl_probs is not None:
                    v_logits = model.value_head.value_logits(s_b, hook_b)
                    with torch.amp.autocast(device_type=device.type, enabled=False):
                        vf_loss = -(v_target_hl_probs[idx] * F.log_softmax(v_logits.float(), dim=-1)).sum(dim=-1).mean()
                elif use_hl_scale and hasattr(model, "value_loss"):
                    vf_loss = model.value_loss(s_b, hook_b, (rew_b / hl_scale).clamp(-2.0, 2.0), huber_beta=huber_beta)
                else:
                    values = model.value_head(s_b, hook_b).float()
                    if hasattr(model, "value_loss"):
                        vf_loss = F.smooth_l1_loss(values, rew_b, beta=huber_beta)
                    else:
                        vf_loss = F.mse_loss(values, rew_b)

                total_loss = actor_loss + cfg.vf_coef * vf_loss
            opt_actor.zero_grad(set_to_none=True)
            opt_critic.zero_grad(set_to_none=True)
            # Strictly disjoint actor/critic parameters -> single backward is 100% identical
            total_loss.backward()
            critic_clip = float(getattr(cfg, "critic_max_grad_norm", cfg.max_grad_norm))
            gn_a = torch.nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm)
            gn_c = torch.nn.utils.clip_grad_norm_(critic_params, critic_clip)
            with torch.no_grad():
                ep_nonfinite_t |= ~(
                    torch.isfinite(total_loss.detach().float())
                    & torch.isfinite(torch.as_tensor(gn_a, dtype=torch.float32, device=device))
                    & torch.isfinite(torch.as_tensor(gn_c, dtype=torch.float32, device=device))
                )
            opt_actor.step()
            opt_critic.step()

            with torch.no_grad():
                model.beta.clamp_(cfg.beta_min, cfg.beta_max)
                akl_mb = ((ratio - 1.0) - log_ratio).mean().detach().float()
                ep_pi_t += pi_loss.detach().float()
                ep_vf_t += vf_loss.detach().float()
                ep_ent_t += ent.detach().float()
                ep_kl_t += kl_r3.detach().float()
                epoch_akl_t += akl_mb
            epoch_steps += 1

        ep_akl_v, ep_nf_v = torch.stack([epoch_akl_t, ep_nonfinite_t.float()]).cpu().tolist()
        if ep_nf_v > 0.0:
            _restore_model_and_optimizers(all_params, opts, ep_snap)
            opt_actor.zero_grad(set_to_none=True)
            opt_critic.zero_grad(set_to_none=True)
            _log("[tactical] warning: detected non-finite loss/grad; rolled back epoch weights+optimizer cleanly")
            break
        tot_pi_t += ep_pi_t
        tot_vf_t += ep_vf_t
        tot_ent_t += ep_ent_t
        tot_kl_t += ep_kl_t
        tot_akl_t += epoch_akl_t
        steps += epoch_steps

        if cfg.target_kl > 0.0 and epoch_steps > 0 and (ep_akl_v / epoch_steps) > cfg.target_kl * 1.5:
            break

    denom = max(1, steps)
    pi_v, vf_v, ent_v, kl_v, akl_v, mean_rew_v = torch.stack([
        tot_pi_t / denom,
        tot_vf_t / denom,
        tot_ent_t / denom,
        tot_kl_t / denom,
        tot_akl_t / denom,
        rew_all.mean().float(),
    ]).cpu().tolist()
    return {
        "num_records": float(n),
        "mean_reward": float(mean_rew_v),
        "pi_loss": float(pi_v),
        "vf_loss": float(vf_v),
        "entropy": float(ent_v),
        "kl_r3": float(kl_v),
        "approx_kl": float(akl_v),
    }


def _ppo_update_diplo_or_civics_fast(
    model: torch.nn.Module,
    batch_np: Dict[str, Any],
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    cfg: Any,
    device: torch.device,
    anchor: Optional[torch.nn.Module] = None,
    kl_coef: float = 0.0,
    unscaled_kl_ent: bool = False,
    use_amp: bool = False,
    clip_rho: float = 1.5,
) -> Dict[str, float]:
    """Zero-sync fast PPO update for DiploCollabNet & CivicsFaithNet with off-policy start_lp + rho_pg IS."""
    n = int(batch_np["hook_id"].shape[0])
    if n == 0:
        return {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "kl_anchor": 0.0}

    s_all = _to_dev(torch.from_numpy(batch_np["s"]), device)
    z_all = _to_dev(torch.from_numpy(batch_np["z"]), device)
    h_all = _to_dev(torch.from_numpy(batch_np["hook_id"]), device)
    behav_lp_all = _to_dev(torch.from_numpy(batch_np["old_lp"]), device)
    chosen_all = _to_dev(torch.from_numpy(batch_np["chosen"]), device)
    temp_col = _to_dev(torch.from_numpy(batch_np["temp"]), device).unsqueeze(-1)
    rewards_np = batch_np["rewards"]
    clip_rho_v = float(clip_rho)

    use_hl_scale = bool(getattr(model, "use_hl_gauss", False))
    hl_scale = 5.0 if use_hl_scale else 1.0
    model.eval()
    with torch.no_grad():
        values_np = (model.value(s_all, z_all, h_all) * hl_scale).cpu().numpy()

    adv_np, ret_np = _compute_gae_from_groups_np(
        batch_np["gae_groups"], rewards_np, values_np, n, float(cfg.gamma), float(cfg.gae_lambda)
    )
    adv_all = _to_dev(torch.from_numpy(adv_np), device)
    ret_all = _to_dev(torch.from_numpy(ret_np), device)

    # Precompute HL-Gauss target distributions ONCE before PPO epochs (zero redundant erf per mb!)
    ret_hl_probs: Optional[torch.Tensor] = None
    if (
        use_hl_scale
        and hasattr(model, "value_head")
        and getattr(model.value_head, "use_hl_gauss", False)
        and hasattr(model.value_head, "hl_head")
    ):
        with torch.no_grad():
            ret_hl_probs = model.value_head.hl_head.target_probs((ret_all / hl_scale).clamp(-2.0, 2.0))

    # Pre-upload buckets & precompute start_lp + frozen anchor log-probs ONCE before epochs!
    bucket_gpu: List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = []
    start_lp_all = torch.empty(n, dtype=torch.float32, device=device)
    use_anc = anchor is not None and float(kl_coef) > 0.0
    strat_np = batch_np.get("strat_m")
    use_strat = (strat_np is not None) and (int(getattr(model, "d_strat", 0)) > 0)
    use_anc_strat = use_anc and (strat_np is not None) and (int(getattr(anchor, "d_strat", 0)) > 0)
    strat_all: Optional[torch.Tensor] = (
        _to_dev(torch.from_numpy(strat_np), device)
        if (use_strat or use_anc_strat)
        else None
    )
    with torch.no_grad():
        for hook_id, _num_cands, idxs_np, b_arr, c_arr in batch_np["buckets"]:
            idxs_t = _to_dev(torch.from_numpy(idxs_np), device)
            b_t = _to_dev(torch.from_numpy(b_arr), device)
            c_t = _to_dev(torch.from_numpy(c_arr), device)
            if use_strat and strat_all is not None:
                st_l = model.score_hook(hook_id, s_all[idxs_t], z_all[idxs_t], b_t, c_t, strat_m=strat_all[idxs_t]).float()
            else:
                st_l = model.score_hook(hook_id, s_all[idxs_t], z_all[idxs_t], b_t, c_t).float()
            st_behav_lp = F.log_softmax(st_l / temp_col[idxs_t], dim=-1)
            start_lp_all[idxs_t] = st_behav_lp.gather(-1, chosen_all[idxs_t].unsqueeze(-1)).squeeze(-1)
            anc_lp_t: Optional[torch.Tensor] = None
            if use_anc and anchor is not None:
                if use_anc_strat and strat_all is not None:
                    anc_l = anchor.score_hook(hook_id, s_all[idxs_t], z_all[idxs_t], b_t, c_t, strat_m=strat_all[idxs_t])
                else:
                    anc_l = anchor.score_hook(hook_id, s_all[idxs_t], z_all[idxs_t], b_t, c_t)
                anc_lp_t = F.log_softmax(anc_l if unscaled_kl_ent else (anc_l / temp_col[idxs_t]), dim=-1)
            bucket_gpu.append((hook_id, idxs_t, b_t, c_t, anc_lp_t))
        rho_pg_all = torch.clamp(torch.exp(torch.clamp(start_lp_all - behav_lp_all, -10.0, 10.0)), max=clip_rho_v)
    model.train()

    actor_params = list(model.actor_parameters())
    critic_params = list(model.critic_parameters())
    all_params = actor_params + critic_params
    opts = (actor_opt, critic_opt)
    mb_size = max(1, int(cfg.minibatch_size))
    kl_c = float(kl_coef)

    tot_actor_t = torch.zeros((), dtype=torch.float32, device=device)
    tot_critic_t = torch.zeros((), dtype=torch.float32, device=device)
    tot_ent_t = torch.zeros((), dtype=torch.float32, device=device)
    tot_kl_t = torch.zeros((), dtype=torch.float32, device=device)
    tot_kl_anc_t = torch.zeros((), dtype=torch.float32, device=device)
    steps = 0
    ep_snap: Optional[Tuple[List[torch.Tensor], List[Dict[torch.nn.Parameter, Dict[str, Any]]]]] = None
    ep_nonfinite_t = torch.zeros((), dtype=torch.bool, device=device)

    for _epoch in range(int(cfg.ppo_epochs)):
        ep_snap = _snapshot_model_and_optimizers(all_params, opts, buf=ep_snap)
        ep_nonfinite_t.zero_()
        ep_actor_t = torch.zeros((), dtype=torch.float32, device=device)
        ep_critic_t = torch.zeros((), dtype=torch.float32, device=device)
        ep_ent_t = torch.zeros((), dtype=torch.float32, device=device)
        ep_kl_anc_t = torch.zeros((), dtype=torch.float32, device=device)
        epoch_kl_t = torch.zeros((), dtype=torch.float32, device=device)
        epoch_steps = 0
        for hook_id, idxs_t, b_t, c_t, anc_lp_t in bucket_gpu:
            m = int(idxs_t.shape[0])
            perm_t = torch.randperm(m, device=device)
            for start in range(0, m, mb_size):
                sub_t = perm_t[start : start + mb_size]
                g_idx = idxs_t[sub_t]

                s_mb = s_all[g_idx]
                z_mb = z_all[g_idx]
                h_mb = h_all[g_idx]
                b_mb = b_t[sub_t]
                c_mb = c_t[sub_t]
                act_mb = chosen_all[g_idx]
                start_lp_mb = start_lp_all[g_idx]
                rho_pg_mb = rho_pg_all[g_idx]
                adv_mb = adv_all[g_idx]
                ret_mb = ret_all[g_idx]
                temp_mb = temp_col[g_idx]

                amp_ctx_sp = (
                    torch.amp.autocast("cuda", dtype=torch.bfloat16)
                    if (use_amp and device.type == "cuda")
                    else contextlib.nullcontext()
                )
                with amp_ctx_sp:
                    if use_strat and strat_all is not None:
                        logits = model.score_hook(hook_id, s_mb, z_mb, b_mb, c_mb, strat_m=strat_all[g_idx]).float()
                    else:
                        logits = model.score_hook(hook_id, s_mb, z_mb, b_mb, c_mb).float()
                    behav_log_probs = F.log_softmax(logits / temp_mb, dim=-1)
                    new_lp = behav_log_probs.gather(-1, act_mb.unsqueeze(-1)).squeeze(-1)
                    reg_log_probs = F.log_softmax(logits, dim=-1) if unscaled_kl_ent else behav_log_probs
                    reg_probs = reg_log_probs.exp()
                    entropy = -(reg_probs * reg_log_probs).sum(dim=-1).mean()

                    log_ratio = (new_lp - start_lp_mb).clamp(-4.0, 4.0)
                    ratio = log_ratio.exp()
                    surr1 = ratio * adv_mb
                    surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_mb
                    pi_loss = -(rho_pg_mb * torch.min(surr1, surr2)).mean()

                    if anc_lp_t is not None:
                        kl_anchor = (reg_probs * (reg_log_probs - anc_lp_t[sub_t])).sum(dim=-1).mean()
                        actor_loss = pi_loss - cfg.entropy_coef * entropy + kl_c * kl_anchor
                    else:
                        kl_anchor = torch.zeros((), dtype=torch.float32, device=device)
                        actor_loss = pi_loss - cfg.entropy_coef * entropy

                    if ret_hl_probs is not None:
                        v_logits = model.value_head.value_logits(s_mb, z_mb, h_mb)
                        with torch.amp.autocast(device_type=device.type, enabled=False):
                            critic_loss = cfg.value_coef * (
                                -(ret_hl_probs[g_idx] * F.log_softmax(v_logits.float(), dim=-1)).sum(dim=-1).mean()
                            )
                    elif hasattr(model, "value_loss"):
                        huber_beta = float(getattr(cfg, "critic_huber_beta", 1.0))
                        ret_target = (ret_mb / hl_scale).clamp(-2.0, 2.0) if use_hl_scale else ret_mb
                        critic_loss = cfg.value_coef * model.value_loss(s_mb, z_mb, h_mb, ret_target, huber_beta=huber_beta)
                    else:
                        v_pred = model.value(s_mb, z_mb, h_mb).float()
                        critic_loss = cfg.value_coef * F.mse_loss(v_pred, ret_mb)

                    total_loss = actor_loss + critic_loss
                actor_opt.zero_grad(set_to_none=True)
                critic_opt.zero_grad(set_to_none=True)
                # Strictly disjoint actor/critic parameters -> single backward is 100% identical
                total_loss.backward()
                critic_clip = float(getattr(cfg, "critic_max_grad_norm", cfg.max_grad_norm))
                gn_a = torch.nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm)
                gn_c = torch.nn.utils.clip_grad_norm_(critic_params, critic_clip)
                with torch.no_grad():
                    ep_nonfinite_t |= ~(
                        torch.isfinite(total_loss.detach().float())
                        & torch.isfinite(torch.as_tensor(gn_a, dtype=torch.float32, device=device))
                        & torch.isfinite(torch.as_tensor(gn_c, dtype=torch.float32, device=device))
                    )
                actor_opt.step()
                critic_opt.step()

                with torch.no_grad():
                    kl_mb = ((ratio - 1.0) - log_ratio).mean().detach().float()
                    ep_actor_t += actor_loss.detach().float()
                    ep_critic_t += critic_loss.detach().float()
                    ep_ent_t += entropy.detach().float()
                    ep_kl_anc_t += kl_anchor.detach().float()
                    epoch_kl_t += kl_mb
                epoch_steps += 1

        ep_kl_v, ep_nf_v = torch.stack([epoch_kl_t, ep_nonfinite_t.float()]).cpu().tolist()
        if ep_nf_v > 0.0:
            _restore_model_and_optimizers(all_params, opts, ep_snap)
            actor_opt.zero_grad(set_to_none=True)
            critic_opt.zero_grad(set_to_none=True)
            _log("[diplo/civics] warning: detected non-finite loss/grad; rolled back epoch weights+optimizer cleanly")
            break
        tot_actor_t += ep_actor_t
        tot_critic_t += ep_critic_t
        tot_ent_t += ep_ent_t
        tot_kl_t += epoch_kl_t
        tot_kl_anc_t += ep_kl_anc_t
        steps += epoch_steps

        if epoch_steps > 0 and (ep_kl_v / epoch_steps) > float(cfg.target_kl) * 1.5:
            break

    denom = max(1, steps)
    a_v, c_v, e_v, kl_v, kla_v = torch.stack([
        tot_actor_t / denom,
        tot_critic_t / denom,
        tot_ent_t / denom,
        tot_kl_t / denom,
        tot_kl_anc_t / denom,
    ]).cpu().tolist()
    return {
        "actor_loss": float(a_v),
        "critic_loss": float(c_v),
        "entropy": float(e_v),
        "approx_kl": float(kl_v),
        "kl_anchor": float(kla_v),
        "mean_reward": float(rewards_np.mean()),
        "num_records": float(n),
    }


def _ppo_update_econ_fast(
    model: EconPolicyNet,
    batch_np: Dict[str, Any],
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    cfg: EconTrainConfig,
    device: torch.device,
    anchor: Optional[EconPolicyNet] = None,
    kl_coef: float = 0.0,
    unscaled_kl_ent: bool = True,
    use_amp: bool = False,
    clip_rho: float = 1.5,
) -> Dict[str, float]:
    """Zero-sync fast SPO/PPO + HL-Gauss update for EconPolicyNet (7th Brain) with start_lp + rho_pg IS."""
    n = int(batch_np["hook_id"].shape[0])
    if n == 0:
        return {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "kl_anchor": 0.0}

    s_all = _to_dev(torch.from_numpy(batch_np["s"]), device)
    z_all = _to_dev(torch.from_numpy(batch_np["z"]), device)
    h_all = _to_dev(torch.from_numpy(batch_np["hook_id"]), device)
    behav_lp_all = _to_dev(torch.from_numpy(batch_np["old_lp"]), device)
    chosen_all = _to_dev(torch.from_numpy(batch_np["chosen"]), device)
    temp_col = _to_dev(torch.from_numpy(batch_np["temp"]), device).unsqueeze(-1)
    rewards_np = batch_np["rewards"]
    clip_rho_v = float(clip_rho)

    model.eval()
    with torch.no_grad():
        values_np = model.value(s_all, z_all, h_all).cpu().numpy()

    adv_np, ret_np = _compute_gae_from_groups_np(
        batch_np["gae_groups"], rewards_np, values_np, n, float(cfg.gamma), float(cfg.gae_lambda)
    )
    adv_all = _to_dev(torch.from_numpy(adv_np), device)
    ret_all = _to_dev(torch.from_numpy(ret_np), device)

    bucket_gpu: List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = []
    start_lp_all = torch.empty(n, dtype=torch.float32, device=device)
    use_anc = anchor is not None and float(kl_coef) > 0.0
    with torch.no_grad():
        for hook_id, _num_cands, idxs_np, b_arr, c_arr in batch_np["buckets"]:
            idxs_t = _to_dev(torch.from_numpy(idxs_np), device)
            b_t = _to_dev(torch.from_numpy(b_arr), device)
            c_t = _to_dev(torch.from_numpy(c_arr), device)
            st_l = model.score_hook(hook_id, s_all[idxs_t], z_all[idxs_t], b_t, c_t).float()
            st_behav_lp = F.log_softmax(st_l / temp_col[idxs_t], dim=-1)
            start_lp_all[idxs_t] = st_behav_lp.gather(-1, chosen_all[idxs_t].unsqueeze(-1)).squeeze(-1)
            anc_lp_t: Optional[torch.Tensor] = None
            if use_anc and anchor is not None:
                anc_l = anchor.score_hook(hook_id, s_all[idxs_t], z_all[idxs_t], b_t, c_t)
                anc_lp_t = F.log_softmax(anc_l if unscaled_kl_ent else (anc_l / temp_col[idxs_t]), dim=-1)
            bucket_gpu.append((hook_id, idxs_t, b_t, c_t, anc_lp_t))
        rho_pg_all = torch.clamp(torch.exp(torch.clamp(start_lp_all - behav_lp_all, -10.0, 10.0)), max=clip_rho_v)
    model.train()

    actor_params = list(model.actor_parameters())
    critic_params = list(model.critic_parameters())
    all_params = actor_params + critic_params
    opts = (actor_opt, critic_opt)
    mb_size = max(1, int(cfg.minibatch_size))
    kl_c = float(kl_coef)
    use_spo = bool(getattr(cfg, "use_spo", True))
    use_hl_gauss = bool(getattr(cfg, "use_hl_gauss", True))

    # Precompute HL-Gauss target distributions ONCE before PPO epochs (zero redundant erf per mb!)
    ret_hl_probs: Optional[torch.Tensor] = None
    if use_hl_gauss:
        with torch.no_grad():
            ret_hl_probs = econ_hl_gauss_targets(ret_all, model.value_head.supports, model.value_head.hl_sigma)

    tot_actor_t = torch.zeros((), dtype=torch.float32, device=device)
    tot_critic_t = torch.zeros((), dtype=torch.float32, device=device)
    tot_ent_t = torch.zeros((), dtype=torch.float32, device=device)
    tot_kl_t = torch.zeros((), dtype=torch.float32, device=device)
    tot_kl_anc_t = torch.zeros((), dtype=torch.float32, device=device)
    steps = 0
    ep_snap: Optional[Tuple[List[torch.Tensor], List[Dict[torch.nn.Parameter, Dict[str, Any]]]]] = None
    ep_nonfinite_t = torch.zeros((), dtype=torch.bool, device=device)

    for _epoch in range(int(cfg.ppo_epochs)):
        ep_snap = _snapshot_model_and_optimizers(all_params, opts, buf=ep_snap)
        ep_nonfinite_t.zero_()
        ep_actor_t = torch.zeros((), dtype=torch.float32, device=device)
        ep_critic_t = torch.zeros((), dtype=torch.float32, device=device)
        ep_ent_t = torch.zeros((), dtype=torch.float32, device=device)
        ep_kl_anc_t = torch.zeros((), dtype=torch.float32, device=device)
        epoch_kl_t = torch.zeros((), dtype=torch.float32, device=device)
        epoch_steps = 0
        for hook_id, idxs_t, b_t, c_t, anc_lp_t in bucket_gpu:
            m = int(idxs_t.shape[0])
            perm_t = torch.randperm(m, device=device)
            for start in range(0, m, mb_size):
                sub_t = perm_t[start : start + mb_size]
                g_idx = idxs_t[sub_t]

                s_mb = s_all[g_idx]
                z_mb = z_all[g_idx]
                h_mb = h_all[g_idx]
                b_mb = b_t[sub_t]
                c_mb = c_t[sub_t]
                act_mb = chosen_all[g_idx]
                start_lp_mb = start_lp_all[g_idx]
                rho_pg_mb = rho_pg_all[g_idx]
                adv_mb = adv_all[g_idx]
                ret_mb = ret_all[g_idx]
                temp_mb = temp_col[g_idx]

                amp_ctx_sp = (
                    torch.amp.autocast("cuda", dtype=torch.bfloat16)
                    if (use_amp and device.type == "cuda")
                    else contextlib.nullcontext()
                )
                with amp_ctx_sp:
                    logits = model.score_hook(hook_id, s_mb, z_mb, b_mb, c_mb).float()
                    behav_log_probs = F.log_softmax(logits / temp_mb, dim=-1)
                    new_lp = behav_log_probs.gather(-1, act_mb.unsqueeze(-1)).squeeze(-1)
                    reg_log_probs = F.log_softmax(logits, dim=-1) if unscaled_kl_ent else behav_log_probs
                    reg_probs = reg_log_probs.exp()
                    entropy = -(reg_probs * reg_log_probs).sum(dim=-1).mean()

                    log_ratio = (new_lp - start_lp_mb).clamp(-4.0, 4.0)
                    ratio = log_ratio.exp()
                    if use_spo:
                        spo_obj = ratio * adv_mb - (adv_mb.abs() / (2.0 * max(float(cfg.clip_eps), 1e-6))) * (ratio - 1.0).pow(2)
                        policy_loss = -(rho_pg_mb * spo_obj).mean()
                    else:
                        surr1 = ratio * adv_mb
                        surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_mb
                        policy_loss = -(rho_pg_mb * torch.min(surr1, surr2)).mean()

                    if anc_lp_t is not None:
                        kl_anchor = (reg_probs * (reg_log_probs - anc_lp_t[sub_t])).sum(dim=-1).mean()
                        actor_loss = policy_loss - cfg.entropy_coef * entropy + kl_c * kl_anchor
                    else:
                        kl_anchor = torch.zeros((), dtype=torch.float32, device=device)
                        actor_loss = policy_loss - cfg.entropy_coef * entropy

                    if ret_hl_probs is not None:
                        v_logits = model.value_head.forward_logits(s_mb, z_mb, h_mb)
                        with torch.amp.autocast(device_type=device.type, enabled=False):
                            critic_loss = cfg.value_coef * (
                                -(ret_hl_probs[g_idx] * F.log_softmax(v_logits.float(), dim=-1)).sum(dim=-1).mean()
                            )
                    else:
                        critic_loss = cfg.value_coef * model.value_head.loss(
                            s_mb, z_mb, h_mb, ret_mb, use_hl_gauss=False
                        )

                    total_loss = actor_loss + critic_loss
                actor_opt.zero_grad(set_to_none=True)
                critic_opt.zero_grad(set_to_none=True)
                total_loss.backward()
                gn_a = torch.nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm)
                gn_c = torch.nn.utils.clip_grad_norm_(critic_params, cfg.max_grad_norm)
                with torch.no_grad():
                    ep_nonfinite_t |= ~(
                        torch.isfinite(total_loss.detach().float())
                        & torch.isfinite(torch.as_tensor(gn_a, dtype=torch.float32, device=device))
                        & torch.isfinite(torch.as_tensor(gn_c, dtype=torch.float32, device=device))
                    )
                actor_opt.step()
                critic_opt.step()

                with torch.no_grad():
                    kl_mb = ((ratio - 1.0) - log_ratio).mean().detach().float()
                    ep_actor_t += actor_loss.detach().float()
                    ep_critic_t += critic_loss.detach().float()
                    ep_ent_t += entropy.detach().float()
                    ep_kl_anc_t += kl_anchor.detach().float()
                    epoch_kl_t += kl_mb
                epoch_steps += 1

        ep_kl_v, ep_nf_v = torch.stack([epoch_kl_t, ep_nonfinite_t.float()]).cpu().tolist()
        if ep_nf_v > 0.0:
            _restore_model_and_optimizers(all_params, opts, ep_snap)
            actor_opt.zero_grad(set_to_none=True)
            critic_opt.zero_grad(set_to_none=True)
            _log("[econ] warning: detected non-finite loss/grad; rolled back epoch weights+optimizer cleanly")
            break
        tot_actor_t += ep_actor_t
        tot_critic_t += ep_critic_t
        tot_ent_t += ep_ent_t
        tot_kl_t += epoch_kl_t
        tot_kl_anc_t += ep_kl_anc_t
        steps += epoch_steps

        if epoch_steps > 0 and (ep_kl_v / epoch_steps) > float(cfg.target_kl) * 1.5:
            break

    denom = max(1, steps)
    a_v, c_v, e_v, kl_v, kla_v = torch.stack([
        tot_actor_t / denom,
        tot_critic_t / denom,
        tot_ent_t / denom,
        tot_kl_t / denom,
        tot_kl_anc_t / denom,
    ]).cpu().tolist()
    return {
        "actor_loss": float(a_v),
        "critic_loss": float(c_v),
        "entropy": float(e_v),
        "approx_kl": float(kl_v),
        "kl_anchor": float(kla_v),
        "mean_reward": float(rewards_np.mean()),
        "num_records": float(n),
    }


# ---------------------------------------------------------------------------
# 3-Role Concurrent Multi-Agent League Co-Evolution Learner Server
# ---------------------------------------------------------------------------
class CoEvLearnerServer:
    """Concurrent 3-role learner server (`major`, `citystate`, `barbarian`)."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.work_dir = Path(args.work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = self.work_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.league_dir = self.work_dir / "league"
        self.league_dir.mkdir(parents=True, exist_ok=True)

        self.major_device, self.minor_device = _select_role_devices(args.device)
        if self.major_device.type == "cuda" or self.minor_device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        self.curriculum = parse_games_curriculum(args.curriculum)
        self.fallback_turns = int(args.fallback_turns)
        self.max_policy_lag = max(0, int(args.max_policy_lag))
        self.max_wall_seconds = max(0.0, float(args.max_wall_minutes) * 60.0)
        self.maps = [m.strip() for m in str(args.maps).split(",") if m.strip()] or list(DEFAULT_MAPS)
        self.hard_scenarios = _parse_hard_scenarios(getattr(args, "hard_scenarios", ",".join(DEFAULT_HARD_SCENARIOS)))
        self.boss_raid_rungs = _parse_hard_scenarios(getattr(args, "boss_raid_rungs", ",".join(DEFAULT_BOSS_RAID_RUNGS)))
        self.dynamic_handicap = bool(getattr(args, "dynamic_handicap", False))
        raw_hard_prob = getattr(args, "hard_prob", None)
        self._hard_prob_explicit = raw_hard_prob is not None
        self.hard_prob = max(0.0, min(1.0, float(raw_hard_prob if raw_hard_prob is not None else 0.20)))
        self.boss_raid_prob = max(0.0, min(1.0, float(getattr(args, "boss_raid_prob", 0.0))))
        self.aux_coef = max(0.0, float(getattr(args, "aux_coef", 0.0)))
        self.sharp_opp_z_prob = max(0.0, min(1.0, float(getattr(args, "sharp_opp_z_prob", 0.25))))
        self.sharp_temp_prob = max(0.0, min(1.0, float(getattr(args, "sharp_temp_prob", 0.30))))
        self.sharp_actor_temp = max(0.05, float(getattr(args, "sharp_actor_temp", 0.15)))
        self.era_shift_prob = max(0.0, min(1.0, float(getattr(args, "era_shift_prob", 0.0))))
        self.long_game_prob = max(0.0, min(1.0, float(getattr(args, "long_game_prob", 0.0))))
        self.long_game_turns = max(150, int(getattr(args, "long_game_turns", 250)))
        self.cramped_prob = max(0.0, min(1.0, float(getattr(args, "cramped_prob", 0.10))))
        self.cap_minor_cadence = bool(getattr(args, "cap_minor_cadence", True))
        self.h6_max_ratio = max(0.0, float(getattr(args, "h6_max_ratio", 0.15)))
        self.asym_cvar_weight = max(0.0, min(1.0, float(getattr(args, "asym_cvar_weight", 0.25))))
        self.league_snapshot_every = max(1, int(getattr(args, "league_snapshot_every", 8)))
        self.league_max_active = max(1, int(getattr(args, "league_max_active", 16)))
        self.replay_ratio = max(0.0, float(getattr(args, "replay_ratio", 1.0)))
        self.use_spo = bool(getattr(args, "use_spo", True))
        self.use_cispo = bool(getattr(args, "use_cispo", False))
        self.parseval_coef = max(0.0, float(getattr(args, "parseval_coef", 0.0)))
        raw_mht = getattr(args, "max_hard_total", None)
        self._max_hard_total_explicit = raw_mht is not None
        self.max_hard_total = max(0.0, min(0.50, float(raw_mht if raw_mht is not None else 0.18)))
        self.fair_health_min_updates = max(0, int(getattr(args, "fair_health_min_updates", 25)))
        self.reset_hooks: List[int] = _parse_reset_hooks(getattr(args, "reset_hooks", ""), num_hooks=7)
        self.upgo_coef = max(0.0, float(getattr(args, "upgo_coef", 0.10)))
        self.kl_fixed_coef = max(0.0, float(getattr(args, "kl_fixed_coef", 0.010)))
        self.kl_ema_coef = max(0.0, float(getattr(args, "kl_ema_coef", 0.025)))
        self.ema_anchor_refresh_every = max(0, int(getattr(args, "ema_anchor_refresh_every", 12)))
        gamma_w_arg = getattr(args, "gamma_win", None)
        self.gamma_win = float(gamma_w_arg if gamma_w_arg is not None else getattr(args, "gamma", 0.9985))
        self.gamma_shape = float(getattr(args, "gamma_shape", 0.992))
        self._handicap_rung_idx = _parse_start_rung_idx(getattr(args, "start_rung", "KING:50"))
        self._hard_outcomes: Deque[Tuple[str, int, bool]] = collections.deque(maxlen=64)
        self._boss_raid_outcomes: Deque[Tuple[str, int, bool]] = collections.deque(maxlen=64)
        self._rung_outcomes: Deque[bool] = collections.deque(maxlen=64)
        self._r3_outcomes: Deque[float] = collections.deque(maxlen=256)
        self._r3_bt_delta: float = 0.0
        self._fair_health_throttled: bool = False
        self._fair_health_throttled_at_upd: int = -1
        self._sharp_z_bandit: Dict[str, Dict[str, float]] = {
            name: {"w_ema": 0.5, "games": 0.0} for name in SHARP_ARCHETYPE_NAMES
        }
        self._rung_promotions = 0
        self._rung_demotions = 0

        # Anti-paranoia cap: whenever Boss Raid is enabled, enforce boss_raid_prob + hard_prob <= max_hard_total
        # (default 0.18 keeps anti-paranoia default intact; explicit --max-hard-total allows up to 0.50)
        if self.boss_raid_prob > 0.0:
            if self.boss_raid_prob > self.max_hard_total:
                _log(
                    f"[match] warning: clamping --boss-raid-prob {self.boss_raid_prob:.3f} -> "
                    f"{self.max_hard_total:.3f} (anti-paranoia cap --max-hard-total)"
                )
                self.boss_raid_prob = self.max_hard_total
            if self.boss_raid_prob + self.hard_prob > self.max_hard_total + 1e-9:
                clamped_hard = max(0.0, round(self.max_hard_total - self.boss_raid_prob, 6))
                _log(
                    f"[match] warning: anti-paranoia cap boss_raid_prob ({self.boss_raid_prob:.3f}) + "
                    f"hard_prob ({self.hard_prob:.3f}) > {self.max_hard_total:.3f} -> clamping hard_prob to {clamped_hard:.3f}"
                )
                self.hard_prob = clamped_hard

        # Normalize matchmaking mix probabilities (40 / 20 / 15 / 25 default; + optional boss_raid bucket)
        mix_raw = [
            max(0.0, float(args.mix_latest)),
            max(0.0, float(args.mix_historical)),
            max(0.0, float(args.mix_baseline)),
            max(0.0, float(args.mix_hard)),
        ]
        mix_sum = sum(mix_raw)
        if mix_sum <= 0.0:
            mix_raw = [0.40, 0.20, 0.15, 0.25]
            mix_sum = 1.0
        self._mix_norm_base = [x / mix_sum for x in mix_raw]
        self._base_mix_probs = self._compute_mix_probs(self.hard_prob)
        self.mix_probs = self._base_mix_probs
        self._match_rng = random.Random(int(args.seed) + 1337)
        self._match_lock = threading.Lock()
        self._match_counts: Dict[str, int] = {
            "latest_coev": 0,
            "historical_mix": 0,
            "r3_baseline": 0,
            "hard_scenario": 0,
            "boss_raid": 0,
            "save_fork_grpo": 0,
        }

        # Wave 9C: Promoted V_true Terminal Value Adjudicator (--v-true-adjudicator)
        self.v_true_adjudicator_path: Optional[Path] = None
        self.v_true_adjudicator_bytes: Optional[bytes] = None
        self.v_true_adjudicator_sha256: str = ""
        self.v_true_adjudicator_weights: Optional[AdjudicatorWeightsNP] = None
        raw_adj_path = str(getattr(args, "v_true_adjudicator", "") or "").strip()
        if raw_adj_path:
            adj_p = Path(raw_adj_path)
            if not adj_p.exists() or not adj_p.is_file():
                raise FileNotFoundError(f"--v-true-adjudicator file not found: {adj_p}")
            adj_w = load_adjudicator_npz(adj_p)
            if not bool(getattr(adj_w, "promoted", False)):
                raise ValueError(
                    f"Refusing to load unpromoted --v-true-adjudicator {adj_p}: "
                    f"weights.promoted={adj_w.promoted!r} (must beat VTS on held-out Brier & AUC)"
                )
            adj_raw = adj_p.read_bytes()
            self.v_true_adjudicator_path = adj_p.resolve()
            self.v_true_adjudicator_bytes = adj_raw
            self.v_true_adjudicator_sha256 = _sha256_bytes(adj_raw)
            self.v_true_adjudicator_weights = adj_w
            _log(
                f"[adjudicator] loaded promoted V_true {adj_p.name} "
                f"(type={adj_w.model_type}, params={adj_w.param_count()}, sha={self.v_true_adjudicator_sha256[:12]})"
            )

        # Wave 9C/10A/11: Paired-Seed Prioritized Save-Fork (T60-T380 + T180->T450) & Turn-0 Hard CRN GRPO
        self.save_fork_prob = max(0.0, min(1.0, float(getattr(args, "save_fork_prob", 0.0))))
        self.save_pool_manifest = str(getattr(args, "save_pool_manifest", "") or "").strip()
        self.fork_k = max(2, int(getattr(args, "fork_k", 4)))
        self.fork_horizon_turns = max(10, int(getattr(args, "fork_horizon_turns", 80)))
        self.fork_max_turns = max(100, int(getattr(args, "fork_max_turns", 450)))
        self.crn_hard_grpo_prob = max(0.0, min(1.0, float(getattr(args, "crn_hard_grpo_prob", 0.0))))
        default_fg_to = 240.0 if self.crn_hard_grpo_prob > 0.0 else 90.0
        self.fork_group_timeout_s = max(1.0, float(getattr(args, "fork_group_timeout_s", default_fg_to)))
        self.crn_hard_temp = max(0.10, float(getattr(args, "crn_hard_temp", 0.75)))
        self.crn_hard_turns = max(50, int(getattr(args, "crn_hard_turns", 220)))
        raw_crn_rungs = str(getattr(args, "crn_hard_rungs", "KING:100,EMPEROR:100,IMMORTAL:100,DEITY:100") or "").strip()
        self.crn_hard_rungs: List[Tuple[str, int]] = []
        for tok in raw_crn_rungs.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if ":" in tok:
                hc_s, pct_s = tok.split(":", 1)
                hc_s = hc_s.strip().upper()
                if not hc_s.startswith("HANDICAP_"):
                    hc_s = f"HANDICAP_{hc_s}"
                self.crn_hard_rungs.append((hc_s, max(0, min(100, int(pct_s.strip())))))
            else:
                hc_s = tok.upper()
                if not hc_s.startswith("HANDICAP_"):
                    hc_s = f"HANDICAP_{hc_s}"
                self.crn_hard_rungs.append((hc_s, 100))
        if not self.crn_hard_rungs:
            self.crn_hard_rungs = [("HANDICAP_KING", 100), ("HANDICAP_EMPEROR", 100), ("HANDICAP_IMMORTAL", 100), ("HANDICAP_DEITY", 100)]
        self._save_pool: List[Dict[str, Any]] = []
        self._save_pool_by_id: Dict[str, Tuple[Path, str]] = {}
        self._save_pool_stats: Dict[str, Dict[str, float]] = {}
        self._pending_fork_groups: Deque[Dict[str, Any]] = collections.deque()
        self._fork_group_buffer: Dict[str, Dict[str, Any]] = {}
        if self.save_pool_manifest:
            self._load_save_pool_manifest(self.save_pool_manifest)
        if self.crn_hard_grpo_prob > 0.0:
            _log(
                f"[crn-hard-grpo] enabled Turn-0 identical-map CRN GRPO: prob={self.crn_hard_grpo_prob:.2f}, "
                f"k={self.fork_k}, turns={self.crn_hard_turns}, temp={self.crn_hard_temp:.2f}, "
                f"rungs={[f'{h[9:]}:{p}' for h, p in self.crn_hard_rungs]}"
            )

        # Wave 11: In-Fleet Continuous Screening Eval (--screen-eval-every, default 0 = disabled)
        self.victory_focus = bool(getattr(args, "victory_focus", False))
        self.screen_eval_every = max(0, int(getattr(args, "screen_eval_every", 0)))
        self._screen_eval_lock = threading.Lock()
        self._screen_eval_queue: Deque[Dict[str, Any]] = collections.deque()
        self._screen_eval_poll_ctr: int = 0
        self._screen_eval_rounds_active: Dict[str, Dict[str, Any]] = {}
        self._screen_eval_latest: Optional[Dict[str, Any]] = None
        self._screen_eval_best_score: float = -1e9
        self._screen_eval_best_version: int = -1
        self._screen_eval_rounds: int = 0

        torch.manual_seed(int(args.seed))

        # AMP configuration per device (BF16 only; non-BF16 GPUs run FP32 to avoid unscaled FP16 underflow)
        self.use_amp = bool(args.amp)
        self.use_amp_major = bool(args.amp) and (
            self.major_device.type == "cpu"
            or (self.major_device.type == "cuda" and torch.cuda.is_bf16_supported())
        )
        self.use_amp_minor = bool(args.amp) and (
            self.minor_device.type == "cuda" and torch.cuda.is_bf16_supported()
        )
        self.amp_dtype_major = torch.bfloat16

        # ---- 1. Initialize All Models & Anchors ----
        self.arch = str(getattr(args, "arch", "v2"))
        if self.arch not in ("v2", "v3"):
            raise ValueError(f"Unsupported --arch {self.arch!r}; expected 'v2' or 'v3'")
        self.expected_major_bytes = EXPECTED_CVNN_V3_BYTES if self.arch == "v3" else EXPECTED_MAJOR_BYTES
        self.max_pending_parses = max(1, int(getattr(args, "max_pending_parses", 192)))
        self.torch_compile = bool(getattr(args, "torch_compile", False))
        self.use_hl_gauss = bool(getattr(args, "hl_gauss", True))
        self.enable_all5 = bool(getattr(args, "enable_all5", True))
        self.enable_civics = bool(getattr(args, "enable_civics", False))
        self.enable_econ = bool(getattr(args, "enable_econ", False))
        self.ema_tau = max(0.0, min(0.99999, float(getattr(args, "ema_tau", 0.96))))
        self._ema_lock = threading.Lock()
        self._ema_updates: Dict[str, int] = {
            "major": 0,
            "citystate": 0,
            "barbarian": 0,
            "tactical": 0,
            "diplo": 0,
            "civics": 0,
            "econ": 0,
        }
        self._major_ema: Optional[Dict[str, torch.Tensor]] = None
        self._cs_ema: Optional[Dict[str, torch.Tensor]] = None
        self._barb_ema: Optional[Dict[str, torch.Tensor]] = None
        self._tact_ema: Optional[Dict[str, torch.Tensor]] = None
        self._diplo_ema: Optional[Dict[str, torch.Tensor]] = None
        self._civics_ema: Optional[Dict[str, torch.Tensor]] = None
        self._econ_ema: Optional[Dict[str, torch.Tensor]] = None
        self._major_raw_model: torch.nn.Module = self._make_major_model().to(self.major_device)
        self.major_model: torch.nn.Module = self._major_raw_model
        self.cs_model = CityStatePolicyNet(
            init_beta=float(args.minor_init_beta),
            use_hl_gauss=self.use_hl_gauss,
        ).to(self.minor_device)
        self.barb_model = BarbarianPolicyNet(
            init_beta=float(args.minor_init_beta),
            use_hl_gauss=self.use_hl_gauss,
        ).to(self.minor_device)
        self.enable_strat_memory = bool(getattr(args, "enable_strat_memory", False))
        self.enable_new_hooks = bool(getattr(args, "enable_new_hooks", False))
        self._tact_d_strat = 32 if self.enable_strat_memory else 0
        self._diplo_d_strat = 32 if self.enable_strat_memory else 0
        self._tact_num_hooks = 5 if self.enable_new_hooks else 4
        self._diplo_num_hooks = 4 if self.enable_new_hooks else 3
        self.tact_model = TacticalMicroNet(
            num_hooks=self._tact_num_hooks,
            init_beta=float(args.tactical_init_beta),
            use_hl_gauss=self.use_hl_gauss,
            d_strat=self._tact_d_strat,
        ).to(self.minor_device)
        self.diplo_model = DiploCollabNet(
            num_hooks=self._diplo_num_hooks,
            init_beta=float(args.diplo_init_beta),
            use_hl_gauss=self.use_hl_gauss,
            d_strat=self._diplo_d_strat,
        ).to(self.minor_device)
        self.civics_model = CivicsFaithNet(
            init_beta=float(getattr(args, "civics_init_beta", 0.5)),
            use_hl_gauss=self.use_hl_gauss,
        ).to(self.minor_device)
        self.econ_model = EconPolicyNet(
            init_beta=float(getattr(args, "econ_init_beta", 0.5)),
        ).to(self.minor_device)

        # Initialize league pools
        self.pools: Dict[str, ImmutableLeaguePool] = {
            "major": ImmutableLeaguePool("major", self.league_dir),
            "citystate": ImmutableLeaguePool("citystate", self.league_dir),
            "barbarian": ImmutableLeaguePool("barbarian", self.league_dir),
            "tactical": ImmutableLeaguePool("tactical", self.league_dir),
            "diplo": ImmutableLeaguePool("diplo", self.league_dir),
            "civics": ImmutableLeaguePool("civics", self.league_dir),
            "econ": ImmutableLeaguePool("econ", self.league_dir),
        }
        for _r in self.pools:
            self.pools[_r].register_baseline(R3_BASELINE_ID)

        # Seed Major League Pool from existing checkpoints in civ/weights/v2_live/
        self._seed_major_league()

        # Warm-start models from --init-* weights (supports both .pt and .cvnn)
        init_major_path = self._resolve_initial_major_weights()
        if init_major_path is not None:
            self._load_major_weights(self._major_raw_model, str(init_major_path))
            if self.arch == "v3" and hasattr(self._major_raw_model, "bump_gamma_attn"):
                bumped_g = self._major_raw_model.bump_gamma_attn(0.05)
                _log(f"[major] bump_gamma_attn(0.05) after loading {init_major_path.name} -> gamma_attn={bumped_g:+.4f}")
        if self.reset_hooks:
            done_hooks = reset_major_hooks(self._major_raw_model, self.reset_hooks, beta_val=0.55)
            _log(f"[major] --reset-hooks surgically re-initialized hooks {done_hooks} (beta=0.55)")
        if args.init_cs_weights and Path(args.init_cs_weights).exists():
            _load_pt_or_cvnn(self.cs_model, args.init_cs_weights, self.minor_device, load_cvnn_role)
        if args.init_barb_weights and Path(args.init_barb_weights).exists():
            _load_pt_or_cvnn(self.barb_model, args.init_barb_weights, self.minor_device, load_cvnn_role)
        if args.init_tactical_weights and Path(args.init_tactical_weights).exists():
            _load_pt_or_cvnn(
                self.tact_model,
                args.init_tactical_weights,
                self.minor_device,
                lambda m, p: load_tactical_cvnn(p, model=m),
            )
        if args.init_diplo_weights and Path(args.init_diplo_weights).exists():
            _load_pt_or_cvnn(
                self.diplo_model,
                args.init_diplo_weights,
                self.minor_device,
                lambda m, p: load_diplo_cvnn(p, model=m),
            )
        init_civics_w = getattr(args, "init_civics_weights", None)
        if init_civics_w and Path(init_civics_w).exists():
            _load_pt_or_cvnn(
                self.civics_model,
                init_civics_w,
                self.minor_device,
                lambda m, p: load_civics_cvnn(p, model=m),
            )
        init_econ_w = getattr(args, "init_econ_weights", None)
        if init_econ_w and Path(init_econ_w).exists():
            _load_pt_or_cvnn(
                self.econ_model,
                init_econ_w,
                self.minor_device,
                lambda m, p: load_econ_cvnn(p, model=m),
            )

        # Initialize EMA (Polyak) shadow state dicts from warm-started weights (float tensors only)
        if self.ema_tau > 0.0:
            self._major_ema = self._clone_ema_state(self._major_raw_model)
            self._cs_ema = self._clone_ema_state(self.cs_model)
            self._barb_ema = self._clone_ema_state(self.barb_model)
            if self.enable_all5:
                self._tact_ema = self._clone_ema_state(self.tact_model)
                self._diplo_ema = self._clone_ema_state(self.diplo_model)
            if self.enable_civics:
                self._civics_ema = self._clone_ema_state(self.civics_model)
            if self.enable_econ:
                self._econ_ema = self._clone_ema_state(self.econ_model)

        # Dual-Magnet piKL / R-NaD Anchors:
        #   1. `self.major_anchor` (pi_0): STRICTLY IMMUTABLE initial anchor (NEVER overwritten!)
        #   2. `self.major_ema_anchor` (pi_EMA): moving EMA magnet refreshed every --ema-anchor-refresh-every updates
        # Keep frozen Major anchors on major_device (cuda:0) so they never contend with
        # minor_device (cuda:1) specialist threads or risk cross-GPU lock/event deadlocks.
        self.major_anchor_device = self.major_device
        self.major_anchor: Optional[torch.nn.Module] = None
        if self.kl_fixed_coef > 0.0:
            anchor_path = args.bc_anchor or (str(init_major_path) if init_major_path else None)
            self.major_anchor = self._make_major_model().to(self.major_anchor_device)
            if args.bc_anchor and Path(args.bc_anchor).exists():
                self._load_major_weights(self.major_anchor, args.bc_anchor, device=self.major_anchor_device)
            elif self.reset_hooks:
                # Copy post-reset weights so pi_0 anchors preserved trunk/heads to init_weights
                # without pulling surgically reset hooks back toward legacy Wonder-spam/DoW habits!
                self.major_anchor.load_state_dict(
                    {k: v.to(self.major_anchor_device) for k, v in self._major_raw_model.state_dict().items()}
                )
            elif anchor_path and Path(anchor_path).exists():
                self._load_major_weights(self.major_anchor, anchor_path, device=self.major_anchor_device)
            else:
                self.major_anchor.load_state_dict(
                    {k: v.to(self.major_anchor_device) for k, v in self._major_raw_model.state_dict().items()}
                )
            self.major_anchor.eval()
            for p in self.major_anchor.parameters():
                p.requires_grad_(False)

        self.major_ema_anchor: Optional[torch.nn.Module] = None
        if self.kl_ema_coef > 0.0:
            self.major_ema_anchor = self._make_major_model().to(self.major_anchor_device)
            self.major_ema_anchor.load_state_dict(
                {k: v.to(self.major_anchor_device) for k, v in self._major_raw_model.state_dict().items()}
            )
            self.major_ema_anchor.eval()
            for p in self.major_ema_anchor.parameters():
                p.requires_grad_(False)

        self.cs_anchor: Optional[CityStatePolicyNet] = None
        if float(args.minor_kl_coef) > 0.0:
            self.cs_anchor = CityStatePolicyNet(
                init_beta=float(args.minor_init_beta),
                use_hl_gauss=self.use_hl_gauss,
            ).to(self.minor_device)
            self.cs_anchor.load_state_dict(self.cs_model.state_dict())
            self.cs_anchor.eval()
            for p in self.cs_anchor.parameters():
                p.requires_grad_(False)

        self.barb_anchor: Optional[BarbarianPolicyNet] = None
        if max(float(args.minor_kl_coef), 0.03) > 0.0:
            self.barb_anchor = BarbarianPolicyNet(
                init_beta=float(args.minor_init_beta),
                use_hl_gauss=self.use_hl_gauss,
            ).to(self.minor_device)
            self.barb_anchor.load_state_dict(self.barb_model.state_dict())
            self.barb_anchor.eval()
            for p in self.barb_anchor.parameters():
                p.requires_grad_(False)

        self.diplo_anchor: Optional[DiploCollabNet] = None
        if self.enable_all5 and float(getattr(args, "diplo_kl_coef", 0.03)) > 0.0:
            self.diplo_anchor = DiploCollabNet(
                num_hooks=self._diplo_num_hooks,
                init_beta=float(args.diplo_init_beta),
                use_hl_gauss=self.use_hl_gauss,
                d_strat=self._diplo_d_strat,
            ).to(self.minor_device)
            self.diplo_anchor.load_state_dict(self.diplo_model.state_dict())
            self.diplo_anchor.eval()
            for p in self.diplo_anchor.parameters():
                p.requires_grad_(False)

        self.civics_anchor: Optional[CivicsFaithNet] = None
        if self.enable_civics and float(getattr(args, "civics_kl_coef", 0.02)) > 0.0:
            self.civics_anchor = CivicsFaithNet(
                init_beta=float(getattr(args, "civics_init_beta", 0.5)),
                use_hl_gauss=self.use_hl_gauss,
            ).to(self.minor_device)
            self.civics_anchor.load_state_dict(self.civics_model.state_dict())
            self.civics_anchor.eval()
            for p in self.civics_anchor.parameters():
                p.requires_grad_(False)

        self.econ_anchor: Optional[EconPolicyNet] = None
        if self.enable_econ and float(getattr(args, "econ_kl_coef", 0.02)) > 0.0:
            self.econ_anchor = EconPolicyNet(
                init_beta=float(getattr(args, "econ_init_beta", 0.5)),
            ).to(self.minor_device)
            self.econ_anchor.load_state_dict(self.econ_model.state_dict())
            self.econ_anchor.eval()
            for p in self.econ_anchor.parameters():
                p.requires_grad_(False)

        # ---- 2. Independent Decoupled SimBa-Exact Optimizers (Zero Actor/Critic Sharing) ----
        major_lr = float(args.lr)
        base_wd = float(args.weight_decay)

        raw_m = self._major_raw_model
        major_actor_groups: List[Dict[str, Any]] = []
        if self.arch == "v3":
            # SimBa weight decay wired from --weight-decay on 2D linear weights, 0.0 on norms/biases/beta/gamma_attn, 1e-4 on plan_gru
            simba_wd = base_wd
            trunk_mods = (raw_m.state_in, raw_m.state_blocks, raw_m.final_rms)
            state_w = [p for m in trunk_mods for _, p in m.named_parameters() if p.ndim >= 2]
            state_b = [p for m in trunk_mods for _, p in m.named_parameters() if p.ndim < 2]
            major_actor_groups.append({"params": state_w, "lr": major_lr, "weight_decay": simba_wd})
            major_actor_groups.append({"params": state_b, "lr": major_lr, "weight_decay": 0.0})

            film_w = [p for _, p in raw_m.film_proj.named_parameters() if p.ndim >= 2]
            film_b = [p for _, p in raw_m.film_proj.named_parameters() if p.ndim < 2]
            # Wave 8: 0.0 weight decay on film_proj prevents 10D personality shrinkage!
            major_actor_groups.append({"params": film_w, "lr": major_lr, "weight_decay": 0.0})
            major_actor_groups.append({"params": film_b, "lr": major_lr, "weight_decay": 0.0})

            gru_w = [p for _, p in raw_m.plan_gru.named_parameters() if p.ndim >= 2]
            gru_b = [p for _, p in raw_m.plan_gru.named_parameters() if p.ndim < 2]
            major_actor_groups.append({"params": gru_w, "lr": 2.0 * major_lr, "weight_decay": 1e-4})
            major_actor_groups.append({"params": gru_b, "lr": 2.0 * major_lr, "weight_decay": 0.0})

            attn_qkv_o = [
                raw_m.cand_attn.q_proj.weight,
                raw_m.cand_attn.k_proj.weight,
                raw_m.cand_attn.v_proj.weight,
                raw_m.cand_attn.state_q_proj.weight,
                raw_m.cand_attn.state_k_proj.weight,
                raw_m.cand_attn.o_proj.weight,
            ]
            major_actor_groups.append({"params": attn_qkv_o, "lr": major_lr, "weight_decay": simba_wd})
            major_actor_groups.append({"params": [raw_m.cand_attn.attn_rms], "lr": major_lr, "weight_decay": 0.0})
            major_actor_groups.append({"params": [raw_m.cand_attn.gamma_attn], "lr": 5.0 * major_lr, "weight_decay": 0.0})

            major_actor_groups.append({"params": [raw_m.beta], "lr": 2.0 * major_lr, "weight_decay": 0.0})
            major_actor_groups.append({"params": list(raw_m.civ_emb.parameters()), "lr": 2.0 * major_lr, "weight_decay": 0.0})

            rare_hook_w, rare_hook_b = [], []
            std_hook_w, std_hook_b = [], []
            for h_idx, head in enumerate(raw_m.hooks):
                is_rare = h_idx in (1, 2)
                for _, p in head.named_parameters():
                    if p.ndim >= 2:
                        (rare_hook_w if is_rare else std_hook_w).append(p)
                    else:
                        (rare_hook_b if is_rare else std_hook_b).append(p)
            major_actor_groups.append({"params": rare_hook_w, "lr": 1.5 * major_lr, "weight_decay": simba_wd})
            major_actor_groups.append({"params": rare_hook_b, "lr": 1.5 * major_lr, "weight_decay": 0.0})
            major_actor_groups.append({"params": std_hook_w, "lr": major_lr, "weight_decay": simba_wd})
            major_actor_groups.append({"params": std_hook_b, "lr": major_lr, "weight_decay": 0.0})

            if self.aux_coef > 0.0:
                aux_w = [p for _, p in raw_m.aux_head.named_parameters() if p.ndim >= 2]
                aux_b = [p for _, p in raw_m.aux_head.named_parameters() if p.ndim < 2]
                major_actor_groups.append({"params": aux_w, "lr": major_lr, "weight_decay": simba_wd})
                major_actor_groups.append({"params": aux_b, "lr": major_lr, "weight_decay": 0.0})

            regime_head_mod = getattr(raw_m, "regime_head", None)
            if regime_head_mod is not None:
                reg_w = [p for _, p in regime_head_mod.named_parameters() if p.ndim >= 2]
                reg_b = [p for _, p in regime_head_mod.named_parameters() if p.ndim < 2]
                if reg_w:
                    major_actor_groups.append({"params": reg_w, "lr": major_lr, "weight_decay": simba_wd})
                if reg_b:
                    major_actor_groups.append({"params": reg_b, "lr": major_lr, "weight_decay": 0.0})
        else:
            state_w = [p for m in (raw_m.state_proj1, raw_m.state_proj2) for _, p in m.named_parameters() if p.ndim >= 2]
            state_b = [p for m in (raw_m.state_proj1, raw_m.state_proj2) for _, p in m.named_parameters() if p.ndim < 2]
            major_actor_groups.append({"params": state_w, "lr": major_lr, "weight_decay": base_wd})
            major_actor_groups.append({"params": state_b, "lr": major_lr, "weight_decay": 0.0})

            film_w = [p for m in (raw_m.film_proj1, raw_m.film_proj2) for _, p in m.named_parameters() if p.ndim >= 2]
            film_b = [p for m in (raw_m.film_proj1, raw_m.film_proj2) for _, p in m.named_parameters() if p.ndim < 2]
            major_actor_groups.append({"params": film_w, "lr": major_lr, "weight_decay": 0.0})
            major_actor_groups.append({"params": film_b, "lr": major_lr, "weight_decay": 0.0})

            gru_w = [p for _, p in raw_m.plan_gru.named_parameters() if p.ndim >= 2]
            gru_b = [p for _, p in raw_m.plan_gru.named_parameters() if p.ndim < 2]
            major_actor_groups.append({"params": gru_w, "lr": 2.0 * major_lr, "weight_decay": 1e-4})
            major_actor_groups.append({"params": gru_b, "lr": 2.0 * major_lr, "weight_decay": 0.0})

            attn_qkv_o = [
                raw_m.cand_attn.q_proj.weight,
                raw_m.cand_attn.k_proj.weight,
                raw_m.cand_attn.v_proj.weight,
                raw_m.cand_attn.o_proj.weight,
            ]
            major_actor_groups.append({"params": attn_qkv_o, "lr": major_lr, "weight_decay": 5e-3})
            major_actor_groups.append({"params": [raw_m.cand_attn.attn_rms], "lr": major_lr, "weight_decay": 0.0})
            major_actor_groups.append({"params": [raw_m.cand_attn.gamma_attn], "lr": 5.0 * major_lr, "weight_decay": 0.0})

            major_actor_groups.append({"params": [raw_m.beta], "lr": 2.0 * major_lr, "weight_decay": 0.0})
            major_actor_groups.append({"params": list(raw_m.civ_emb.parameters()), "lr": 2.0 * major_lr, "weight_decay": 0.0})

            rare_hook_w, rare_hook_out_w, rare_hook_b = [], [], []
            std_hook_w, std_hook_out_w, std_hook_b = [], [], []
            for h_idx, head in enumerate(raw_m.hooks):
                is_rare = h_idx in (1, 2)
                for pname, p in head.named_parameters():
                    if pname == "out_proj.weight":
                        (rare_hook_out_w if is_rare else std_hook_out_w).append(p)
                    elif p.ndim >= 2:
                        (rare_hook_w if is_rare else std_hook_w).append(p)
                    else:
                        (rare_hook_b if is_rare else std_hook_b).append(p)
            major_actor_groups.append({"params": rare_hook_w, "lr": 1.5 * major_lr, "weight_decay": base_wd})
            major_actor_groups.append({"params": rare_hook_out_w, "lr": 1.5 * major_lr, "weight_decay": 3e-3})
            major_actor_groups.append({"params": rare_hook_b, "lr": 1.5 * major_lr, "weight_decay": 0.0})
            major_actor_groups.append({"params": std_hook_w, "lr": major_lr, "weight_decay": base_wd})
            major_actor_groups.append({"params": std_hook_out_w, "lr": major_lr, "weight_decay": 3e-3})
            major_actor_groups.append({"params": std_hook_b, "lr": major_lr, "weight_decay": 0.0})

        # Decoupled Major Critic Optimizer: 3.5x actor LR, wd=1e-2 on 2D weights, 0.0 on norms/biases
        critic_lr = 3.5 * major_lr
        major_critic_w = [p for _, p in raw_m.value_head.named_parameters() if p.ndim >= 2]
        major_critic_nb = [p for _, p in raw_m.value_head.named_parameters() if p.ndim < 2]
        major_critic_groups: List[Dict[str, Any]] = [
            {"params": major_critic_w, "lr": critic_lr, "weight_decay": 1e-2},
            {"params": major_critic_nb, "lr": critic_lr, "weight_decay": 0.0},
        ]

        self.major_critic_params = major_critic_w + major_critic_nb
        self.major_actor_params = [p for g in major_actor_groups for p in g["params"]]
        grouped_ids = [id(p) for p in self.major_actor_params] + [id(p) for p in self.major_critic_params]
        excluded_aux = len(list(raw_m.aux_head.parameters())) if (self.arch == "v3" and self.aux_coef <= 0.0) else 0
        expected_opt_params = len(list(raw_m.parameters())) - excluded_aux
        assert len(grouped_ids) == len(set(grouped_ids)) == expected_opt_params, (
            f"Major optimizer param group mismatch for arch={self.arch}: "
            f"{len(grouped_ids)}/{len(set(grouped_ids))} vs {expected_opt_params}"
        )
        adamw_kw: Dict[str, Any] = {"betas": (0.9, 0.98), "eps": 1e-5}
        if self.major_device.type == "cuda":
            adamw_kw["fused"] = True
        self.major_actor_optimizer = torch.optim.AdamW(major_actor_groups, **adamw_kw)
        self.major_critic_optimizer = torch.optim.AdamW(major_critic_groups, **adamw_kw)
        self._major_actor_base_lrs: List[float] = [float(pg["lr"]) for pg in self.major_actor_optimizer.param_groups]
        self._major_critic_base_lrs: List[float] = [float(pg["lr"]) for pg in self.major_critic_optimizer.param_groups]
        self.major_optimizer = self.major_actor_optimizer

        minor_adam_kw: Dict[str, Any] = {"fused": True} if self.minor_device.type == "cuda" else {}

        def _build_minor_optimizer(model: CoEvRolePolicyNet, lr_val: float) -> torch.optim.AdamW:
            actor_w, actor_out_w, actor_nb = [], [], [model.beta]
            for proj in (model.state_proj1, model.state_proj2):
                actor_w.append(proj.weight)
                actor_nb.append(proj.bias)
            for head in model.hooks:
                for pname, p in head.named_parameters():
                    if pname == "out_proj.weight":
                        actor_out_w.append(p)
                    elif p.ndim >= 2:
                        actor_w.append(p)
                    else:
                        actor_nb.append(p)
            crit_w = [p for _, p in model.value_head.named_parameters() if p.ndim >= 2]
            crit_nb = [p for _, p in model.value_head.named_parameters() if p.ndim < 2]
            return torch.optim.AdamW(
                [
                    {"params": actor_w, "lr": lr_val, "weight_decay": base_wd},
                    {"params": actor_out_w, "lr": lr_val, "weight_decay": 3e-3},
                    {"params": actor_nb, "lr": lr_val, "weight_decay": 0.0},
                    {"params": crit_w, "lr": 1.2 * lr_val, "weight_decay": 1e-2},
                    {"params": crit_nb, "lr": 1.2 * lr_val, "weight_decay": 0.0},
                ],
                **minor_adam_kw,
            )

        def _split_decay_groups(
            model: torch.nn.Module,
            params: Sequence[torch.nn.Parameter],
            lr_val: float,
            wd_val: float,
        ) -> List[Dict[str, Any]]:
            """Exclude embeddings, beta, gamma_attn, norms, and biases (`p.ndim < 2` or `Embedding`) from weight decay."""
            emb_ids = {
                id(p)
                for mod in model.modules()
                if isinstance(mod, torch.nn.Embedding)
                for p in mod.parameters(recurse=False)
            }
            decay_p = [p for p in params if p.ndim >= 2 and id(p) not in emb_ids]
            no_decay_p = [p for p in params if p.ndim < 2 or id(p) in emb_ids]
            groups: List[Dict[str, Any]] = []
            if decay_p:
                groups.append({"params": decay_p, "lr": lr_val, "weight_decay": wd_val})
            if no_decay_p:
                groups.append({"params": no_decay_p, "lr": lr_val, "weight_decay": 0.0})
            return groups

        minor_lr = float(args.minor_lr)
        self.cs_optimizer = _build_minor_optimizer(self.cs_model, minor_lr)
        self.barb_optimizer = _build_minor_optimizer(self.barb_model, 0.35 * minor_lr)
        self.tact_trainer = TacticalPPOTrainer(
            self.tact_model,
            cfg=TacticalPPOConfig(
                lr_actor=3e-4,
                lr_critic=1e-3,
                ppo_epochs=3,
                batch_size=1024,
                ent_coef=0.015,
                kl_r3_coef=0.15,
                target_kl=0.03,
                beta_max=0.85,
            ),
            device=self.minor_device,
        )
        tact_actor_params = [
            p for name, p in self.tact_model.named_parameters() if not name.startswith("value_head.")
        ]
        tact_critic_params = list(self.tact_model.value_head.parameters())
        self.tact_trainer.opt_actor = torch.optim.AdamW(
            _split_decay_groups(self.tact_model, tact_actor_params, 3e-4, 1e-2),
            **minor_adam_kw,
        )
        self.tact_trainer.opt_critic = torch.optim.AdamW(
            _split_decay_groups(self.tact_model, tact_critic_params, 1e-3, 1e-2),
            **minor_adam_kw,
        )
        self.diplo_actor_opt = torch.optim.AdamW(
            _split_decay_groups(self.diplo_model, self.diplo_model.actor_parameters(), 3e-4, 1e-4),
            **minor_adam_kw,
        )
        self.diplo_critic_opt = torch.optim.AdamW(
            _split_decay_groups(self.diplo_model, self.diplo_model.critic_parameters(), 1e-3, 1e-2),
            **minor_adam_kw,
        )
        self.diplo_ppo_cfg = DiploPPOConfig(ppo_epochs=3, minibatch_size=1024)
        self.civics_actor_opt = torch.optim.AdamW(
            _split_decay_groups(self.civics_model, self.civics_model.actor_parameters(), 3e-4, 1e-4),
            **minor_adam_kw,
        )
        self.civics_critic_opt = torch.optim.AdamW(
            _split_decay_groups(self.civics_model, self.civics_model.critic_parameters(), 1e-3, 1e-2),
            **minor_adam_kw,
        )
        self.civics_ppo_cfg = CivicsPPOConfig(ppo_epochs=3, minibatch_size=512)
        self.econ_actor_opt = torch.optim.AdamW(
            _split_decay_groups(self.econ_model, self.econ_model.actor_parameters(), 3e-4, 1e-4),
            **minor_adam_kw,
        )
        self.econ_critic_opt = torch.optim.AdamW(
            _split_decay_groups(self.econ_model, self.econ_model.critic_parameters(), 1e-3, 1e-2),
            **minor_adam_kw,
        )
        self.econ_ppo_cfg = EconTrainConfig(
            ppo_epochs=3,
            minibatch_size=512,
            use_spo=self.use_spo,
            use_hl_gauss=self.use_hl_gauss,
        )

        # Single-GPU thread safety: serialize all 5 learner threads cleanly when sharing 1 GPU (e.g., 1x L4)
        self._single_gpu_shared = (
            self.major_device == self.minor_device
            and (self.major_device.type != "cuda" or torch.cuda.device_count() == 1)
        )
        self._shared_gpu_lock = threading.RLock()
        self._major_gpu_lock: Any = self._shared_gpu_lock if self._single_gpu_shared else threading.RLock()
        self._minor_gpu_lock: Any = self._shared_gpu_lock if self._single_gpu_shared else threading.RLock()

        # ---- 3. Per-Role Replay Buffers & Counters ----
        gc.set_threshold(100000, 50, 50)
        max_buf = max(int(args.max_buffer_games), int(args.min_batch_games))
        major_max_buf = max(self.major_fresh_cap(), max_buf)
        self._major_lock = threading.Lock()
        self._major_cond = threading.Condition(self._major_lock)
        self._major_ring: Deque[ParsedGame] = collections.deque(maxlen=major_max_buf)
        self._major_fresh_queue: Deque[ParsedGame] = collections.deque(maxlen=major_max_buf)
        self._major_fresh = 0
        self._major_dropped_lag = 0

        self._cs_lock = threading.Lock()
        self._cs_cond = threading.Condition(self._cs_lock)
        self._cs_ring: Deque[ParsedRoleStream] = collections.deque(maxlen=max_buf)
        self._cs_fresh_queue: Deque[ParsedRoleStream] = collections.deque(maxlen=max_buf)
        self._cs_fresh = 0
        self._cs_dropped_lag = 0

        self._barb_lock = threading.Lock()
        self._barb_cond = threading.Condition(self._barb_lock)
        self._barb_ring: Deque[ParsedRoleStream] = collections.deque(maxlen=max_buf)
        self._barb_fresh_queue: Deque[ParsedRoleStream] = collections.deque(maxlen=max_buf)
        self._barb_fresh = 0
        self._barb_dropped_lag = 0

        self._tact_lock = threading.Lock()
        self._tact_cond = threading.Condition(self._tact_lock)
        self._tact_ring: Deque[ParsedTacticalStream] = collections.deque(maxlen=max_buf)
        self._tact_fresh = 0
        self._tact_dropped_lag = 0

        self._diplo_lock = threading.Lock()
        self._diplo_cond = threading.Condition(self._diplo_lock)
        self._diplo_ring: Deque[ParsedDiploStream] = collections.deque(maxlen=max_buf)
        self._diplo_fresh = 0
        self._diplo_dropped_lag = 0

        self._civics_lock = threading.Lock()
        self._civics_cond = threading.Condition(self._civics_lock)
        self._civics_ring: Deque[ParsedCivicsStream] = collections.deque(maxlen=max_buf)
        self._civics_fresh = 0
        self._civics_dropped_lag = 0

        self._econ_lock = threading.Lock()
        self._econ_cond = threading.Condition(self._econ_lock)
        self._econ_ring: Deque[ParsedEconStream] = collections.deque(maxlen=max_buf)
        self._econ_fresh = 0
        self._econ_dropped_lag = 0

        # Global ingestion & metrics state
        self._global_lock = threading.RLock()
        self._start_time = time.time()
        self._prior_elapsed_wall_s = 0.0
        self._adaptive_alpha_boost = 0.0
        self._games_accepted = 0
        self._games_received = 0
        self._parsed_fast_received = 0
        self._pending_parses = 0
        self._parse_errors = 0
        self._dropped_backpressure = 0
        self._arrival_times: Deque[float] = collections.deque(maxlen=512)

        self._metrics_lock = threading.Lock()
        self._role_metrics: Dict[str, Dict[str, Any]] = {
            "major": {"updates": 0, "steps": 0, "ev_win": 0.0, "ev_shp": 0.0, "kl": 0.0, "clip": 0.0, "asi": 0.0, "aux_loss": 0.0},
            "citystate": {"updates": 0, "steps": 0, "ev": 0.0, "kl": 0.0, "clip": 0.0, "mean_ret": 0.0},
            "barbarian": {"updates": 0, "steps": 0, "ev": 0.0, "kl": 0.0, "clip": 0.0, "mean_ret": 0.0},
            "tactical": {"updates": 0, "steps": 0, "mean_rew": 0.0, "kl_r3": 0.0, "entropy": 0.0},
            "diplo": {"updates": 0, "steps": 0, "mean_rew": 0.0, "approx_kl": 0.0, "kl_anchor": 0.0, "entropy": 0.0},
            "civics": {"updates": 0, "steps": 0, "mean_rew": 0.0, "approx_kl": 0.0, "kl_anchor": 0.0, "entropy": 0.0},
            "econ": {"updates": 0, "steps": 0, "mean_rew": 0.0, "approx_kl": 0.0, "kl_anchor": 0.0, "entropy": 0.0},
        }

        # ---- 4. Resume from Spot VM Checkpoint or Publish v0 ----
        resumed = False
        if bool(args.resume) and (self.work_dir / "coev_state.json").exists():
            resumed = self._restore_state()
        if not resumed:
            self._publish_role_weights("major", version=0)
            if self.major_anchor is not None:
                anc_pt = self.ckpt_dir / "major_anchor.pt"
                if not anc_pt.exists():
                    try:
                        tmp_anc = anc_pt.with_suffix(f".pt.{os.getpid()}.tmp")
                        torch.save(
                            {"arch": self.arch, "model": _cpu_clone_state(self.major_anchor.state_dict())},
                            tmp_anc,
                        )
                        os.replace(tmp_anc, anc_pt)
                    except Exception as exc:
                        _log(f"[major] warning: failed to save initial major_anchor.pt: {exc}")
            self._publish_role_weights("citystate", version=0)
            self._publish_role_weights("barbarian", version=0)
            if self.enable_all5:
                self._publish_role_weights("tactical", version=0)
                self._publish_role_weights("diplo", version=0)
            if self.enable_civics:
                self._publish_role_weights("civics", version=0)
            if self.enable_econ:
                self._publish_role_weights("econ", version=0)
        else:
            if self.enable_civics and self.pools["civics"].get_latest_version() < 0:
                self._publish_role_weights("civics", version=0)
            if self.enable_econ and self.pools["econ"].get_latest_version() < 0:
                self._publish_role_weights("econ", version=0)

        # Optional torch.compile: mode="reduce-overhead" (CUDA graphs on 2 static shapes (bs, 8)/(bs, 16)) on CUDA,
        # mode="default" on non-CUDA, with graceful fallback to eager on any compile error.
        if self.torch_compile and hasattr(torch, "compile"):
            compile_mode = "reduce-overhead" if self.major_device.type == "cuda" else "default"
            compile_dynamic = self.major_device.type != "cuda"
            try:
                self.major_model = torch.compile(
                    self._major_raw_model,
                    mode=compile_mode,
                    dynamic=compile_dynamic,
                )
                _log(
                    f"[major] enabled torch.compile(mode={compile_mode!r}, dynamic={compile_dynamic}) "
                    f"for arch={self.arch}"
                )
            except Exception as exc:
                _log(f"[major] warning: torch.compile failed ({exc}); staying in eager mode")
                self.major_model = self._major_raw_model
                self.torch_compile = False

        # ---- 5. Lifecycle, ProcessPoolExecutor(spawn), Async Ckpt, HTTP & Learner Threads ----
        self._stop_event = threading.Event()
        self._shutdown_lock = threading.Lock()
        self._ckpt_io_lock = threading.Lock()
        self._ckpt_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="coev_ckpt",
        )
        self._ckpt_future: Optional[concurrent.futures.Future] = None
        self._started = False
        self._stopped = False
        self._parse_pool = concurrent.futures.ProcessPoolExecutor(
            max_workers=max(1, int(args.parse_workers)),
            mp_context=multiprocessing.get_context("spawn"),
        )
        self._httpd = _CoEvHTTPServer((args.host, int(args.port)), _CoEvRequestHandler, self)
        self.host, self.port = self._httpd.server_address[0], int(self._httpd.server_address[1])
        self._threads: List[threading.Thread] = []

    def major_fresh_cap(self) -> int:
        return max(128, 4 * int(self.args.min_batch_games))

    # -- Matchmaking Mix & Fair-Health Auto-Throttle Helpers ----------------
    def _compute_mix_probs(self, hard_cap: float) -> Tuple[float, float, float, float, float]:
        mix_norm = list(self._mix_norm_base)
        h_cap = max(0.0, min(1.0, float(hard_cap)))
        p_boss = self.boss_raid_prob
        if self._fair_health_throttled and p_boss > 0.0:
            # Throttle Boss Raid FIRST (down to 0.03) before touching 3v3 hard_scenario
            p_boss = min(p_boss, 0.03)
        use_hard_direct = bool(self.dynamic_handicap or self._hard_prob_explicit)
        enforce_mht = bool(self.boss_raid_prob > 0.0 or self._max_hard_total_explicit)
        if p_boss > 0.0 or use_hard_direct:
            p_hard = h_cap if use_hard_direct else min(mix_norm[3], h_cap)
            if enforce_mht:
                p_hard = min(p_hard, max(0.0, self.max_hard_total - p_boss))
            rem = max(0.0, 1.0 - p_hard - p_boss)
            non_hard = mix_norm[0] + mix_norm[1] + mix_norm[2]
            if non_hard > 0.0:
                scale = rem / non_hard
                return (mix_norm[0] * scale, mix_norm[1] * scale, mix_norm[2] * scale, p_hard, p_boss)
            return (rem, 0.0, 0.0, p_hard, p_boss)
        if self._fair_health_throttled and mix_norm[3] > h_cap:
            non_hard = mix_norm[0] + mix_norm[1] + mix_norm[2]
            if non_hard > 0.0:
                scale = (1.0 - h_cap) / non_hard
                return (mix_norm[0] * scale, mix_norm[1] * scale, mix_norm[2] * scale, h_cap, 0.0)
            return (1.0 - h_cap, 0.0, 0.0, h_cap, 0.0)
        return (mix_norm[0], mix_norm[1], mix_norm[2], mix_norm[3], 0.0)

    def _refresh_fair_health_throttle(self) -> None:
        """Schmitt-Trigger Fair-Health Hysteresis calibrated for stochastic VTS:
        - Waits until `major` completes at least `--fair-health-min-updates` (default 25) so
          early warm-up / `--reset-hooks` settling never permanently throttles hard curriculum.
        - Throttle p_boss -> 0.03 first, hard_prob -> min_hard (0.15) ONLY when
          (r3_n >= 24 and r3_wr < 0.56) OR (min_pin_n >= 24 and min_pin_wr < 0.44).
        - Recover ONLY after a 10-update recovery cooldown AND when
          (r3_wr is None or r3_wr >= 0.63) AND (min_pin_wr is None or min_pin_wr >= 0.49).
        """
        with self._metrics_lock:
            major_updates = int(self._role_metrics["major"]["updates"])
        if self.fair_health_min_updates > 0 and major_updates < self.fair_health_min_updates:
            return
        min_pin_wr, min_pin_n = self.pools["major"].get_min_pinned_wr(min_total_games=24, min_entry_games=8)
        msg: Optional[str] = None
        with self._match_lock:
            r3_n = len(self._r3_outcomes)
            r3_wr = (sum(self._r3_outcomes) / float(r3_n)) if r3_n >= 24 else None
            trip_throttle = (
                (r3_n >= 24 and r3_wr is not None and r3_wr < 0.56)
                or (min_pin_n >= 24 and min_pin_wr is not None and min_pin_wr < 0.44)
            )
            cooldown_elapsed = (
                self._fair_health_throttled_at_upd < 0
                or (major_updates - self._fair_health_throttled_at_upd) >= 10
            )
            can_recover = (
                cooldown_elapsed
                and (r3_wr is None or r3_wr >= 0.63)
                and (min_pin_wr is None or min_pin_wr >= 0.49)
            )
            if trip_throttle and not self._fair_health_throttled:
                self._fair_health_throttled = True
                self._fair_health_throttled_at_upd = major_updates
                self.mix_probs = self._compute_mix_probs(min(self.hard_prob, 0.15))
                msg = (
                    f"[fair-health] THROTTLE hard_prob -> {self.mix_probs[3]:.3f}, boss_prob -> {self.mix_probs[4]:.3f} "
                    f"(r3_wr={r3_wr if r3_wr is not None else 'n/a'}, min_pinned_wr={min_pin_wr if min_pin_wr is not None else 'n/a'})"
                )
            elif can_recover and self._fair_health_throttled:
                self._fair_health_throttled = False
                self._fair_health_throttled_at_upd = -1
                self.mix_probs = self._base_mix_probs
                msg = (
                    f"[fair-health] RECOVERED hard_prob -> {self.mix_probs[3]:.3f}, boss_prob -> {self.mix_probs[4]:.3f} "
                    f"(r3_wr={r3_wr if r3_wr is not None else 'n/a'}, min_pinned_wr={min_pin_wr if min_pin_wr is not None else 'n/a'})"
                )
        if msg:
            _log(msg)

    def _sample_sharp_z_archetype(self) -> str:
        """Rectified-PFSP bandit over the 9 sharp-z archetypes (focuses on archetypes with lower learner WR)."""
        names = list(SHARP_ARCHETYPE_NAMES)
        weights: List[float] = []
        for nm in names:
            rec = self._sharp_z_bandit.get(nm)
            if rec is not None and float(rec["games"]) >= 2.0:
                w = float(rec["w_ema"])
                weights.append((max(0.0, 0.58 - w) ** 2.5) + 0.08 * ((1.0 - w) ** 2) + 0.04)
            else:
                weights.append(0.14)
        total = sum(weights)
        r = self._match_rng.random() * total
        acc = 0.0
        for nm, wt in zip(names, weights):
            acc += wt
            if r <= acc:
                return nm
        return names[-1]

    # -- Major Architecture Helpers (v2 / v3-SimBa) -------------------------
    def _make_major_model(self) -> torch.nn.Module:
        if self.arch == "v3":
            return CivNeuralPolicyNetV3(
                init_beta=float(self.args.init_beta),
                use_hl_gauss=self.use_hl_gauss,
                value_rank_classes=0,
            )
        return CivNeuralPolicyNetV2(
            init_beta=float(self.args.init_beta),
            use_hl_gauss=self.use_hl_gauss,
        )

    def _load_v3_state_dict_compat(
        self,
        raw_m: torch.nn.Module,
        sd: Dict[str, torch.Tensor],
        source_label: str = "checkpoint",
    ) -> Tuple[int, bool]:
        """Load v3 state_dict safely across Wave 5 -> Wave 6 checkpoints.

        Handles missing `value_head.scenario_proj.weight` AND mismatched HL-Gauss
        `shape_supports` / `win_supports` ranges (keeping new supports & re-initing
        the mismatched value head linearly instead of crashing or mis-scaling).
        Returns `(num_loaded_keys, supports_changed)`.
        """
        cur_sd = raw_m.state_dict()
        skip_keys = set()
        supports_changed = False
        for sup_key, head_attr, head_prefix in (
            ("value_head.shape_supports", "v_shape", "value_head.v_shape."),
            ("value_head.win_supports", "v_win", "value_head.v_win."),
        ):
            if sup_key in sd and sup_key in cur_sd:
                old_sup = sd[sup_key].detach().float().cpu()
                new_sup = cur_sd[sup_key].detach().float().cpu()
                if old_sup.shape != new_sup.shape or not bool(torch.allclose(old_sup, new_sup, atol=1e-4)):
                    skip_keys.add(sup_key)
                    skip_keys.add(f"{head_prefix}weight")
                    skip_keys.add(f"{head_prefix}bias")
                    supports_changed = True
                    vh = getattr(raw_m, "value_head", None)
                    head_mod = getattr(vh, head_attr, None) if vh is not None else None
                    if head_mod is not None:
                        with torch.no_grad():
                            torch.nn.init.orthogonal_(head_mod.weight, gain=0.1)
                            torch.nn.init.zeros_(head_mod.bias)
                    _log(
                        f"[major] {source_label}: {sup_key} range changed "
                        f"({float(old_sup[0]):.2f},{float(old_sup[-1]):.2f}) -> "
                        f"({float(new_sup[0]):.2f},{float(new_sup[-1]):.2f}); "
                        f"keeping new supports & re-initializing value_head.{head_attr}"
                    )
        filtered = {
            k: v for k, v in sd.items()
            if k not in skip_keys and k in cur_sd and cur_sd[k].shape == v.shape
        }
        raw_m.load_state_dict(filtered, strict=False)
        return len(filtered), supports_changed

    def _load_major_weights(
        self, model: torch.nn.Module, path: str, device: Optional[torch.device] = None
    ) -> None:
        raw_m = _unwrap_model(model)
        tgt_dev = device if device is not None else self.major_device
        if self.arch == "v3":
            p = Path(path)
            if p.suffix == ".cvnn":
                load_cvnn_v3(raw_m, p)
                raw_m.to(tgt_dev)
            else:
                ck = torch.load(p, map_location=tgt_dev, weights_only=False)
                sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
                self._load_v3_state_dict_compat(raw_m, sd, source_label=p.name)
                raw_m.to(tgt_dev)
        else:
            load_weights_into_v2(raw_m, path, tgt_dev)

    def _serialize_major_cvnn_bytes(self, model: Optional[torch.nn.Module] = None) -> bytes:
        raw_m = _unwrap_model(model if model is not None else self._major_raw_model)
        if self.arch == "v3":
            return serialize_cvnn_v3_bytes(raw_m)
        return serialize_cvnn_v2_bytes(raw_m)

    def _export_major_cvnn(self, path: Path, model: Optional[torch.nn.Module] = None) -> int:
        raw_m = _unwrap_model(model if model is not None else self._major_raw_model)
        if self.arch == "v3":
            return export_cvnn_v3(raw_m, path)
        return export_cvnn_v2(raw_m, path)

    # -- League Seeding & Warm-Start ----------------------------------------
    def _seed_major_league(self) -> None:
        if self.arch == "v3":
            seed_dir = Path(self.args.league_seed_dir) if self.args.league_seed_dir else (_REPO_ROOT / "weights" / "v3_live")
            if not seed_dir.exists():
                return
            loaded_paths = set()
            for path in sorted(seed_dir.rglob("*.cvnn")):
                if not path.is_file():
                    continue
                resolved = path.resolve()
                if resolved in loaded_paths:
                    continue
                if path.stat().st_size != self.expected_major_bytes:
                    continue
                raw = path.read_bytes()
                if len(raw) < 8:
                    continue
                magic, ver = struct.unpack_from("<2I", raw, 0)
                if magic != CVNN_V3_MAGIC or ver != CVNN_V3_VERSION:
                    continue
                if path.parent == seed_dir:
                    pid = path.stem
                else:
                    rel = path.relative_to(seed_dir).with_suffix("")
                    pid = "_".join(rel.parts)
                if pid == R3_BASELINE_ID:
                    continue
                self.pools["major"].register_bytes(
                    policy_id=pid,
                    data=raw,
                    version=-1,
                    is_seed=True,
                    set_latest=False,
                )
                loaded_paths.add(resolved)
            if loaded_paths:
                _log(f"[league] seeded {len(loaded_paths)} major (v3) opponent(s) from {seed_dir}: {sorted(self.pools['major'].list_ids())}")
            return

        seed_dir = Path(self.args.league_seed_dir) if self.args.league_seed_dir else (_REPO_ROOT / "weights" / "v2_live")
        candidates = [
            ("v2_iter5", seed_dir / "v2_gpu_run01_ppo_iter_5.cvnn"),
            ("async_v5", seed_dir / "async_run01" / "ckpt_v5.cvnn"),
            ("async_v10", seed_dir / "async_run01" / "ckpt_v10.cvnn"),
            ("async_v15", seed_dir / "async_run01" / "final.cvnn"),
        ]
        loaded_paths = set()
        for label, path in candidates:
            if path.exists() and path.stat().st_size == self.expected_major_bytes:
                self.pools["major"].register_bytes(
                    policy_id=label,
                    data=path.read_bytes(),
                    version=-1,
                    is_seed=True,
                    set_latest=False,
                )
                loaded_paths.add(path.resolve())
        if seed_dir.exists():
            for path in sorted(seed_dir.glob("*.cvnn")):
                if path.resolve() in loaded_paths:
                    continue
                if path.stat().st_size == self.expected_major_bytes:
                    self.pools["major"].register_bytes(
                        policy_id=path.stem,
                        data=path.read_bytes(),
                        version=-1,
                        is_seed=True,
                        set_latest=False,
                    )
                    loaded_paths.add(path.resolve())
        if loaded_paths:
            _log(f"[league] seeded {len(loaded_paths)} major ({self.arch}) opponent(s) from {seed_dir}: {sorted(self.pools['major']._entries.keys())}")

    def _resolve_initial_major_weights(self) -> Optional[Path]:
        if self.args.init_weights and Path(self.args.init_weights).exists():
            return Path(self.args.init_weights)
        if self.arch == "v3":
            if self.args.league_seed_dir:
                seed_dir = Path(self.args.league_seed_dir)
                for rel in ("policy_v3.cvnn", "policy_major_v3.cvnn", "policy_major_latest.cvnn"):
                    p = seed_dir / rel
                    if p.exists() and p.stat().st_size == self.expected_major_bytes:
                        return p
            return None
        seed_dir = Path(self.args.league_seed_dir) if self.args.league_seed_dir else (_REPO_ROOT / "weights" / "v2_live")
        for rel in ("async_run01/final.cvnn", "v2_gpu_run01_ppo_iter_5.cvnn", "policy_v2.cvnn"):
            p = seed_dir / rel
            if p.exists() and p.stat().st_size == self.expected_major_bytes:
                return p
        return None

    # -- EMA (Polyak) Shadow Weight Averaging -------------------------------
    @staticmethod
    def _clone_ema_state(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
        return {
            k: v.detach().clone()
            for k, v in model.state_dict().items()
            if v.is_floating_point()
        }

    def _update_ema(self, role: str, model: torch.nn.Module) -> None:
        if self.ema_tau <= 0.0:
            return
        attr = {
            "major": "_major_ema",
            "citystate": "_cs_ema",
            "barbarian": "_barb_ema",
            "tactical": "_tact_ema",
            "diplo": "_diplo_ema",
            "civics": "_civics_ema",
            "econ": "_econ_ema",
        }.get(role)
        if attr is None:
            return
        with self._ema_lock:
            ema_sd: Optional[Dict[str, torch.Tensor]] = getattr(self, attr)
            upd = self._ema_updates.get(role, 0) + 1
            self._ema_updates[role] = upd
            if ema_sd is None:
                setattr(self, attr, self._clone_ema_state(model))
                return
            tau_eff = min(self.ema_tau, (1.0 + upd) / (10.0 + upd))
            cur_sd = model.state_dict()
            with torch.no_grad():
                ema_list: List[torch.Tensor] = []
                cur_list: List[torch.Tensor] = []
                for k, ema_t in ema_sd.items():
                    cur_t = cur_sd.get(k)
                    if cur_t is not None and cur_t.is_floating_point():
                        ema_list.append(ema_t)
                        cur_list.append(cur_t.detach().to(device=ema_t.device, dtype=ema_t.dtype))
                if ema_list:
                    if hasattr(torch, "_foreach_mul_") and hasattr(torch, "_foreach_add_"):
                        by_key: Dict[Tuple[torch.device, torch.dtype], Tuple[List[torch.Tensor], List[torch.Tensor]]] = {}
                        for e_t, c_t in zip(ema_list, cur_list):
                            key = (e_t.device, e_t.dtype)
                            pair = by_key.get(key)
                            if pair is None:
                                by_key[key] = ([e_t], [c_t])
                            else:
                                pair[0].append(e_t)
                                pair[1].append(c_t)
                        one_minus_tau = 1.0 - tau_eff
                        for e_grp, c_grp in by_key.values():
                            torch._foreach_mul_(e_grp, tau_eff)
                            torch._foreach_add_(e_grp, c_grp, alpha=one_minus_tau)
                    else:
                        for e_t, c_t in zip(ema_list, cur_list):
                            e_t.mul_(tau_eff).add_(c_t, alpha=1.0 - tau_eff)

    @staticmethod
    def _export_ema_cvnn(
        ema_sd: Dict[str, torch.Tensor],
        live_model: torch.nn.Module,
        model_factory: Any,
        serializer: Any,
        out_path: Path,
    ) -> None:
        full_sd = {k: v.detach().cpu() for k, v in live_model.state_dict().items()}
        for k, v in ema_sd.items():
            full_sd[k] = v.detach().cpu()
        tmp_model = model_factory()
        tmp_model.load_state_dict(full_sd)
        tmp_model.eval()
        _atomic_write_bytes(out_path, serializer(tmp_model))

    # -- Atomic Immutable Weight Publication --------------------------------
    def _publish_role_weights(self, role: str, version: Optional[int] = None) -> LeagueEntry:
        role_model = {
            "major": self._major_raw_model,
            "citystate": self.cs_model,
            "barbarian": self.barb_model,
            "tactical": self.tact_model,
            "diplo": self.diplo_model,
            "civics": self.civics_model,
            "econ": self.econ_model,
        }.get(role)
        if role_model is None:
            raise ValueError(f"Unknown role: {role}")
        params_list = list(role_model.named_parameters())
        if params_list:
            all_finite = bool(
                torch.stack([torch.isfinite(p).all() for _, p in params_list]).all().item()
            )
            if not all_finite:
                for pname, param in params_list:
                    if not bool(torch.isfinite(param).all().item()):
                        raise RuntimeError(f"Refusing to publish non-finite {role} weights (param={pname})")

        pool = self.pools[role]
        next_ver = int(version) if version is not None else (pool.get_latest_version() + 1)
        if role == "major":
            data = self._serialize_major_cvnn_bytes()
            pid = f"major_v{next_ver}"
            _atomic_write_bytes(self.work_dir / "policy_major_latest.cvnn", data)
        elif role == "citystate":
            data = serialize_cvnn_role_bytes(self.cs_model)
            pid = f"cs_v{next_ver}"
            export_cvnn_role(self.cs_model, self.work_dir / "policy_citystate_latest.cvnn")
        elif role == "barbarian":
            data = serialize_cvnn_role_bytes(self.barb_model)
            pid = f"barb_v{next_ver}"
            export_cvnn_role(self.barb_model, self.work_dir / "policy_barbarian_latest.cvnn")
        elif role == "tactical":
            data = serialize_tactical_cvnn_bytes(self.tact_model)
            pid = f"tact_v{next_ver}"
            self.tact_model.export_cvnn(self.work_dir / "policy_tactical_latest.cvnn")
        elif role == "diplo":
            data = serialize_diplo_cvnn_bytes(self.diplo_model)
            pid = f"diplo_v{next_ver}"
            save_diplo_cvnn(self.diplo_model, self.work_dir / "policy_diplo_latest.cvnn")
        elif role == "civics":
            data = serialize_civics_cvnn_bytes(self.civics_model)
            pid = f"civics_v{next_ver}"
            save_civics_cvnn(self.civics_model, self.work_dir / "policy_civics_latest.cvnn")
            save_civics_cvnn(self.civics_model, self.work_dir / "policy_civics.cvnn")
        elif role == "econ":
            data = serialize_econ_cvnn_bytes(self.econ_model)
            pid = f"econ_v{next_ver}"
            save_econ_cvnn(self.econ_model, self.work_dir / "policy_econ_latest.cvnn")
            save_econ_cvnn(self.econ_model, self.work_dir / "policy_econ.cvnn")
        else:
            raise ValueError(f"Unknown role: {role}")
        if role == "major":
            is_pinned = (next_ver == 0)
            promote_to_league = is_pinned or (next_ver > 0 and (next_ver % self.league_snapshot_every == 0))
            entry = pool.register_bytes(
                policy_id=pid,
                data=data,
                version=next_ver,
                is_seed=False,
                set_latest=True,
                is_pinned=is_pinned,
                in_league=promote_to_league,
            )
            if promote_to_league and not is_pinned:
                pruned = pool.prune_active_league(max_active=self.league_max_active)
                if pruned:
                    _log(f"[league] pruned {len(pruned)} easy non-pinned opponent(s): {pruned}")
            return entry
        return pool.register_bytes(policy_id=pid, data=data, version=next_ver, is_seed=False, set_latest=True)

    def get_policy_bytes(self, role: str, policy_id: str) -> Optional[Tuple[LeagueEntry, bytes]]:
        pool = self.pools.get(role)
        if pool is None:
            return None
        return pool.get_bytes(policy_id)

    def get_latest_policy_bytes(self, role: str) -> Optional[Tuple[LeagueEntry, bytes]]:
        pool = self.pools.get(role)
        if pool is None or pool.get_latest_version() < 0:
            return None
        try:
            latest = pool.get_latest()
        except RuntimeError:
            return None
        return pool.get_bytes(latest.policy_id)

    def _load_save_pool_manifest(self, manifest_path: str) -> None:
        """Load RootSaveRecord entries from `--save-pool-manifest` JSON (compatible with save_fork_curriculum.py)."""
        mp = Path(manifest_path)
        if not mp.exists() or not mp.is_file():
            raise FileNotFoundError(f"--save-pool-manifest not found: {mp}")
        raw_obj = json.loads(mp.read_text(encoding="utf-8"))
        if isinstance(raw_obj, list):
            items = raw_obj
        elif isinstance(raw_obj, dict):
            items = raw_obj.get("roots") or raw_obj.get("saves") or raw_obj.get("records") or []
        else:
            raise ValueError(f"Unsupported save-pool manifest JSON root type: {type(raw_obj)!r}")

        loaded: List[Dict[str, Any]] = []
        by_id: Dict[str, Tuple[Path, str]] = {}
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            bucket_v = str(item.get("bucket") or "prewar")
            if bucket_v == "eliminated":
                continue
            snap_raw = str(item.get("snapshot_path") or item.get("load_save") or item.get("path") or "").strip()
            if not snap_raw:
                continue
            snap_p = Path(snap_raw)
            if not snap_p.is_absolute() and not snap_p.exists():
                cand_rel = mp.parent / snap_p
                if cand_rel.exists():
                    snap_p = cand_rel.resolve()
            if not snap_p.is_file() or snap_p.stat().st_size <= 0:
                continue
            root_id = str(item.get("root_id") or item.get("id") or snap_p.stem or f"root_{idx}")
            save_turn = int(
                item["save_turn"]
                if item.get("save_turn") is not None
                else item.get("turn", 60)
            )
            map_script = str(item.get("map_script") or item.get("map") or self.maps[0])
            seed_v = int(item.get("seed", 1))
            rec = RootSaveRecord(
                root_id=root_id,
                snapshot_path=str(snap_p),
                turn=save_turn,
                map_script=map_script,
                seed=seed_v,
                bucket=bucket_v,
                nn_cities=int(item.get("nn_cities", 1)),
                nn_military=int(item.get("nn_military", 0)),
                max_opp_military=int(item.get("max_opp_military", 0)),
                active_wars=int(item.get("active_wars", 0)),
            )
            sha = _sha256_bytes(snap_p.read_bytes()) if (snap_p.exists() and snap_p.is_file()) else ""
            by_id[root_id] = (snap_p, sha)
            entry_dict: Dict[str, Any] = {
                "record": rec,
                "root_id": root_id,
                "snapshot_path": str(snap_p),
                "save_turn": save_turn,
                "map_script": map_script,
                "seed": seed_v,
                "bucket": bucket_v,
                "sha256": sha,
            }
            for opt_k in (
                "handicap",
                "opponent_handicap",
                "handicap_pct",
                "opponent_handicap_pct",
                "players",
                "num_civs",
                "size",
                "speed",
                "nn_mask",
                "major_mask",
                "horizon_turns",
                "max_turns",
                "true_victory_rollout",
                "timeout",
                "tier",
                "priority_mult",
                "weight",
                "temp",
            ):
                if item.get(opt_k) is not None:
                    entry_dict[opt_k] = item[opt_k]
            loaded.append(entry_dict)
            self._save_pool_stats.setdefault(
                root_id,
                {"visits": 0.0, "spread_ema": 0.25, "td_err_ema": 0.25, "wr_ema": 0.50},
            )

        self._save_pool = loaded
        self._save_pool_by_id = by_id
        _log(
            f"[save-fork] loaded {len(loaded)} root saves from {mp.name} "
            f"(fork_k={self.fork_k}, prob={self.save_fork_prob:.2f}, "
            f"horizon={self.fork_horizon_turns}t, max_turns={self.fork_max_turns}t)"
        )

    def _root_priority_score_locked(self, root_entry: Dict[str, Any]) -> float:
        """Compute prioritized sampling weight for a mid-game root snapshot (must hold `self._match_lock`)."""
        root_id = str(root_entry["root_id"])
        st = self._save_pool_stats.get(root_id)
        if st is None:
            visits = 0.0
            spread_ema = 0.25
            td_err_ema = 0.25
            wr_ema = 0.50
        else:
            visits = max(0.0, float(st.get("visits", 0.0)))
            spread_ema = max(0.0, float(st.get("spread_ema", 0.25)))
            td_err_ema = max(0.0, float(st.get("td_err_ema", 0.25)))
            wr_ema = max(0.0, min(1.0, float(st.get("wr_ema", 0.50))))

        spread_term = min(spread_ema, 2.0)
        td_term = min(td_err_ema, 2.0)
        frontier_term = 4.0 * wr_ema * (1.0 - wr_ema)
        ucb_term = 0.5 / math.sqrt(visits + 1.0)
        base_score = 0.10 + 1.20 * spread_term + 0.80 * td_term + 0.60 * frontier_term + ucb_term

        save_turn = int(root_entry.get("save_turn", 60) or 60)
        is_tv = bool(root_entry.get("true_victory_rollout", False))
        tier_str = str(root_entry.get("tier") or "").strip().lower()
        if is_tv or tier_str == "true_victory":
            tier_mult = 1.40
        elif save_turn >= 260:
            tier_mult = 1.25
        elif save_turn >= 160:
            tier_mult = 1.15
        elif save_turn >= 100:
            tier_mult = 1.05
        else:
            tier_mult = 1.00

        bucket_v = str(root_entry.get("bucket") or "prewar").strip().lower()
        bucket_mult = {
            "crisis": 1.35,
            "active_war": 1.20,
            "endgame_race": 1.30,
            "victory_race": 1.30,
            "late_war": 1.25,
            "prewar": 0.90,
        }.get(bucket_v, 1.00)

        custom_mult = float(root_entry.get("priority_mult") or root_entry.get("weight") or 1.0)
        return max(1e-4, base_score * tier_mult * bucket_mult * max(0.05, custom_mult))

    def _sample_prioritized_root_locked(self) -> Dict[str, Any]:
        """Sample a root from `self._save_pool` proportional to `_root_priority_score_locked` (must hold `_match_lock`)."""
        if len(self._save_pool) == 1:
            return self._save_pool[0]
        weights = [self._root_priority_score_locked(e) for e in self._save_pool]
        total = sum(weights)
        if total <= 0.0:
            return self._match_rng.choice(self._save_pool)
        r = self._match_rng.random() * total
        acc = 0.0
        for entry, wt in zip(self._save_pool, weights):
            acc += wt
            if r <= acc:
                return entry
        return self._save_pool[-1]

    def _update_save_pool_root_stats(
        self,
        root_id: Optional[str],
        *,
        branch_spread: Optional[float] = None,
        td_err: Optional[float] = None,
        win_rate: Optional[float] = None,
        inc_visits: float = 0.0,
    ) -> None:
        """Thread-safe EMA update of `self._save_pool_stats[root_id]`."""
        if not root_id:
            return
        rid = str(root_id)
        with self._match_lock:
            rec = self._save_pool_stats.get(rid)
            if rec is None:
                rec = {"visits": 0.0, "spread_ema": 0.25, "td_err_ema": 0.25, "wr_ema": 0.50}
                self._save_pool_stats[rid] = rec
            prev_v = float(rec.get("visits", 0.0))
            if inc_visits > 0.0:
                rec["visits"] = prev_v + float(inc_visits)
            alpha_ema = 0.50 if prev_v <= 0.0 else 0.25
            if branch_spread is not None and math.isfinite(branch_spread):
                rec["spread_ema"] = (1.0 - alpha_ema) * float(rec["spread_ema"]) + alpha_ema * max(0.0, float(branch_spread))
            if td_err is not None and math.isfinite(td_err):
                rec["td_err_ema"] = (1.0 - alpha_ema) * float(rec["td_err_ema"]) + alpha_ema * max(0.0, float(td_err))
            if win_rate is not None and math.isfinite(win_rate):
                wr_c = max(0.0, min(1.0, float(win_rate)))
                rec["wr_ema"] = (1.0 - alpha_ema) * float(rec["wr_ema"]) + alpha_ema * wr_c

    def _record_fork_group_stats(
        self,
        root_id: Optional[str],
        games_list: Sequence[Any],
        nn_wons: Optional[Sequence[Optional[bool]]] = None,
    ) -> None:
        """Extract CRN branch spread & win-rate from a completed/flushed fork group and update `_save_pool_stats`."""
        if not root_id or not games_list:
            return
        branch_r: List[float] = []
        for g in games_list:
            trw = getattr(g, "terminal_r_win", None)
            if trw is None:
                trw = getattr(g, "r_win", None)
            if trw is not None and len(trw) > 0:
                branch_r.append(float(np.mean(trw)))
        spread = float(np.std(np.asarray(branch_r, dtype=np.float64))) if len(branch_r) >= 2 else None
        wr_vals = [1.0 if bool(w) else 0.0 for w in (nn_wons or ()) if w is not None]
        if wr_vals:
            wr_obs: Optional[float] = sum(wr_vals) / float(len(wr_vals))
        elif branch_r:
            wr_obs = sum(1.0 for r in branch_r if r > 0.0) / float(len(branch_r))
        else:
            wr_obs = None
        self._update_save_pool_root_stats(
            root_id,
            branch_spread=spread,
            win_rate=wr_obs,
            inc_visits=1.0,
        )

    def get_save_snap_bytes(self, root_id: str) -> Optional[Tuple[bytes, str]]:
        """Serve raw `.civ5snap` bytes for `GET /save_snap/<root_id>` so remote actor VMs cache snapshots once."""
        rec = self._save_pool_by_id.get(root_id)
        if rec is None:
            return None
        snap_p, sha = rec
        if not snap_p.exists() or not snap_p.is_file():
            return None
        data = snap_p.read_bytes()
        if not sha:
            sha = _sha256_bytes(data)
            self._save_pool_by_id[root_id] = (snap_p, sha)
        return data, sha

    def _flush_timed_out_fork_groups_locked(self, now: float) -> int:
        """Flush any partial fork groups older than their per-group timeout (must hold `self._major_cond`)."""
        if not self._fork_group_buffer:
            return 0
        expired = [
            gid
            for gid, entry in self._fork_group_buffer.items()
            if (now - float(entry.get("first_at", now))) >= float(entry.get("timeout_s", self.fork_group_timeout_s))
        ]
        if not expired:
            return 0
        flushed_games = 0
        stats_updates: List[Tuple[Optional[str], List[Any], List[Optional[bool]]]] = []
        for gid in expired:
            entry = self._fork_group_buffer.pop(gid, None)
            if not entry:
                continue
            games_list = entry.get("games") or []
            if entry.get("root_id") and len(games_list) >= 2:
                stats_updates.append((entry.get("root_id"), list(games_list), list(entry.get("nn_wons") or ())))
            for g in games_list:
                self._major_ring.append(g)
                self._major_fresh_queue.append(g)
                flushed_games += 1
        if flushed_games > 0:
            self._major_fresh = len(self._major_fresh_queue)
            self._major_cond.notify_all()
        for rid_u, gl_u, nw_u in stats_updates:
            self._record_fork_group_stats(rid_u, gl_u, nw_u)
        return flushed_games

    # -- Budget & Status ----------------------------------------------------
    def elapsed_wall_s(self) -> float:
        return float(self._prior_elapsed_wall_s + max(0.0, time.time() - self._start_time))

    def _compute_progress(self, upd_idx: Optional[int] = None) -> float:
        """Unified budget-aware progress clock in [0, 1]:
        games_accepted / target_games if target_games > 0,
        else elapsed_wall_s / max_wall_s if max_wall_s > 0,
        else upd / max(total_updates - 1, 1).
        """
        target_games = int(self.args.target_games)
        if target_games > 0:
            with self._global_lock:
                acc = int(self._games_accepted)
            prog = float(acc) / float(target_games)
        elif self.max_wall_seconds > 0.0:
            prog = self.elapsed_wall_s() / float(self.max_wall_seconds)
        else:
            if upd_idx is None:
                with self._metrics_lock:
                    upd_idx = int(self._role_metrics["major"]["updates"])
            total_upds = max(int(self.args.total_updates), 1)
            prog = float(upd_idx) / float(max(total_upds - 1, 1)) if total_upds > 1 else 0.0
        return min(1.0, max(0.0, prog))

    def done_reason(self) -> str:
        if self._stop_event.is_set():
            return "stopped"
        target = int(self.args.target_games)
        with self._global_lock:
            acc = self._games_accepted
        if target > 0 and acc >= target:
            return "target_games_reached"
        if self.max_wall_seconds > 0.0 and self.elapsed_wall_s() >= self.max_wall_seconds:
            return "max_wall_minutes_reached"
        return ""

    def is_budget_exhausted(self) -> bool:
        return bool(self.done_reason())

    def current_turns(self) -> int:
        with self._global_lock:
            games = self._games_received
        return turns_for_games(games, self.curriculum, self.fallback_turns)

    def get_status(self) -> Dict[str, Any]:
        now = time.time()
        with self._global_lock:
            games_recv = self._games_received
            games_acc = self._games_accepted
            parsed_fast = self._parsed_fast_received
            pending = self._pending_parses
            parse_errs = self._parse_errors
            dropped_bp = self._dropped_backpressure
            cutoff = now - 60.0
            recent = sum(1 for ts in self._arrival_times if ts >= cutoff)
            window_s = max(min(now - self._start_time, 60.0), 1e-3)
            gpm = recent * (60.0 / window_s) if recent > 0 else (games_recv * 60.0 / max(now - self._start_time, 1e-3))

        with self._major_lock:
            m_buf, m_fresh, m_drop = len(self._major_ring), self._major_fresh, self._major_dropped_lag
        with self._cs_lock:
            cs_buf, cs_fresh, cs_drop = len(self._cs_ring), self._cs_fresh, self._cs_dropped_lag
        with self._barb_lock:
            b_buf, b_fresh, b_drop = len(self._barb_ring), self._barb_fresh, self._barb_dropped_lag
        with self._tact_lock:
            t_buf, t_fresh, t_drop = len(self._tact_ring), self._tact_fresh, self._tact_dropped_lag
        with self._diplo_lock:
            d_buf, d_fresh, d_drop = len(self._diplo_ring), self._diplo_fresh, self._diplo_dropped_lag
        with self._civics_lock:
            cv_buf, cv_fresh, cv_drop = len(self._civics_ring), self._civics_fresh, self._civics_dropped_lag
        with self._econ_lock:
            ec_buf, ec_fresh, ec_drop = len(self._econ_ring), self._econ_fresh, self._econ_dropped_lag
        with self._match_lock:
            m_counts = dict(self._match_counts)
            cur_rung_idx = self._handicap_rung_idx
            hard_games = len(self._hard_outcomes)
            hard_wr = (sum(1 for _, _, w in self._hard_outcomes if w) / hard_games) if hard_games > 0 else None
            boss_games = len(self._boss_raid_outcomes)
            boss_wr = (sum(1 for _, _, w in self._boss_raid_outcomes if w) / boss_games) if boss_games > 0 else None
            rung_games = len(self._rung_outcomes)
            rung_wr = (sum(1 for w in self._rung_outcomes if w) / rung_games) if rung_games > 0 else None
            promotions = self._rung_promotions
            demotions = self._rung_demotions
            r3_games = len(self._r3_outcomes)
            r3_wr = (sum(self._r3_outcomes) / r3_games) if r3_games > 0 else None
            fh_throttled = self._fair_health_throttled
            eff_hard_prob = self.mix_probs[3]
        min_pin_wr, pin_games = self.pools["major"].get_min_pinned_wr(min_total_games=24, min_entry_games=8)
        with self._screen_eval_lock:
            scr_queued = len(self._screen_eval_queue)
            scr_active = len(self._screen_eval_rounds_active)
            scr_completed = int(self._screen_eval_rounds)
            scr_best_score = round(self._screen_eval_best_score, 4) if self._screen_eval_best_version >= 0 else None
            scr_best_ver = int(self._screen_eval_best_version)
            scr_latest = dict(self._screen_eval_latest) if self._screen_eval_latest is not None else None
        with self._metrics_lock:
            rm = {k: dict(v) for k, v in self._role_metrics.items()}

        cur_rung_lbl = (
            _format_handicap_rung(*DYNAMIC_HANDICAP_LADDER[cur_rung_idx])
            if self.dynamic_handicap
            else "static"
        )
        next_rung_lbl = (
            _format_handicap_rung(*DYNAMIC_HANDICAP_LADDER[min(cur_rung_idx + 1, len(DYNAMIC_HANDICAP_LADDER) - 1)])
            if self.dynamic_handicap
            else "static"
        )

        reason = self.done_reason()
        return {
            "arch": self.arch,
            "done": bool(reason),
            "done_reason": reason,
            "games_received": games_recv,
            "games_accepted": games_acc,
            "parsed_fast_received": parsed_fast,
            "target_games": int(self.args.target_games),
            "games_per_min": round(gpm, 2),
            "turns": turns_for_games(games_recv, self.curriculum, self.fallback_turns),
            "uptime_s": round(now - self._start_time, 1),
            "elapsed_wall_s": round(self.elapsed_wall_s(), 1),
            "prog": round(self._compute_progress(), 4),
            "max_wall_minutes": float(self.args.max_wall_minutes),
            "max_policy_lag": self.max_policy_lag,
            "pending_parses": pending,
            "max_pending_parses": self.max_pending_parses,
            "dropped_backpressure": dropped_bp,
            "parse_errors": parse_errs,
            "devices": {"major": str(self.major_device), "minor": str(self.minor_device)},
            "versions": {
                "major": self.pools["major"].get_latest_version(),
                "citystate": self.pools["citystate"].get_latest_version(),
                "barbarian": self.pools["barbarian"].get_latest_version(),
                "tactical": self.pools["tactical"].get_latest_version(),
                "diplo": self.pools["diplo"].get_latest_version(),
                "civics": self.pools["civics"].get_latest_version(),
                "econ": self.pools["econ"].get_latest_version(),
            },
            "league_sizes": {r: len(p.list_ids()) for r, p in self.pools.items()},
            "league_ids": {r: p.list_ids() for r, p in self.pools.items()},
            "active_major_league": self.pools["major"].get_active_league_ids(),
            "pfsp_major": self.pools["major"].get_pfsp_stats(),
            "fair_health": {
                "throttled": fh_throttled,
                "r3_games": r3_games,
                "r3_wr": round(r3_wr, 4) if r3_wr is not None else None,
                "min_pinned_wr": round(min_pin_wr, 4) if min_pin_wr is not None else None,
                "pinned_games": pin_games,
                "effective_hard_prob": round(eff_hard_prob, 4),
            },
            "buffers": {
                "major": {"len": m_buf, "fresh": m_fresh, "dropped_lag": m_drop},
                "citystate": {"len": cs_buf, "fresh": cs_fresh, "dropped_lag": cs_drop},
                "barbarian": {"len": b_buf, "fresh": b_fresh, "dropped_lag": b_drop},
                "tactical": {"len": t_buf, "fresh": t_fresh, "dropped_lag": t_drop},
                "diplo": {"len": d_buf, "fresh": d_fresh, "dropped_lag": d_drop},
                "civics": {"len": cv_buf, "fresh": cv_fresh, "dropped_lag": cv_drop},
                "econ": {"len": ec_buf, "fresh": ec_fresh, "dropped_lag": ec_drop},
            },
            "match_counts": m_counts,
            "handicap_ladder": {
                "dynamic": self.dynamic_handicap,
                "current_rung": cur_rung_lbl,
                "next_rung": next_rung_lbl,
                "rung_idx": cur_rung_idx if self.dynamic_handicap else -1,
                "rung_games": rung_games,
                "rung_wr": round(rung_wr, 4) if rung_wr is not None else None,
                "hard_games": hard_games,
                "hard_wr": round(hard_wr, 4) if hard_wr is not None else None,
                "promotions": promotions,
                "demotions": demotions,
            },
            "boss_raid_games": boss_games,
            "boss_raid_wr": round(boss_wr, 4) if boss_wr is not None else None,
            "boss_raid": {
                "prob": round(self.boss_raid_prob, 4),
                "games": boss_games,
                "wr": round(boss_wr, 4) if boss_wr is not None else None,
            },
            "v_true_adjudicator": {
                "enabled": self.v_true_adjudicator_bytes is not None,
                "sha256": self.v_true_adjudicator_sha256,
                "model_type": (
                    self.v_true_adjudicator_weights.model_type
                    if self.v_true_adjudicator_weights is not None
                    else None
                ),
            },
            "save_fork_grpo": {
                "prob": round(self.save_fork_prob, 4),
                "fork_k": int(self.fork_k),
                "horizon_turns": int(self.fork_horizon_turns),
                "max_turns": int(self.fork_max_turns),
                "save_pool_size": len(self._save_pool),
                "prioritized_roots_tracked": len(self._save_pool_stats),
                "pending_branches": len(self._pending_fork_groups),
                "staged_groups": len(self._fork_group_buffer),
            },
            "screening_eval": {
                "every": int(self.screen_eval_every),
                "queued": scr_queued,
                "active_rounds": scr_active,
                "completed_rounds": scr_completed,
                "best_score": scr_best_score,
                "best_version": scr_best_ver,
                "latest": scr_latest,
            },
            "roles": rm,
            "ema_tau": self.ema_tau,
            "ema_updates": dict(self._ema_updates),
        }

    # -- Matchmaking: League Mix (+ Optional Wave 6 Boss Raid, Multi-Era & 250t) --
    def _build_fork_group_specs_locked(self, root_entry: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Build K linked CRN save-fork match_specs sharing `fork_group_id`, `load_save`, `reseed=True`, `fork_k=K`."""
        k_branches = max(2, int(self.fork_k))
        fork_group_id = f"fg_{uuid.uuid4().hex[:12]}"
        root_id = str(root_entry["root_id"])
        snap_path = str(root_entry["snapshot_path"])
        snap_sha = str(root_entry.get("sha256") or "")
        save_turn = int(root_entry["save_turn"])
        is_tv_rollout = bool(root_entry.get("true_victory_rollout", False))
        default_horizon = (
            max(int(self.fork_horizon_turns), 270) if is_tv_rollout else int(self.fork_horizon_turns)
        )
        root_horizon = (
            max(10, int(root_entry["horizon_turns"]))
            if root_entry.get("horizon_turns") is not None
            else default_horizon
        )
        root_max_turns = (
            max(save_turn + 10, int(root_entry["max_turns"]))
            if root_entry.get("max_turns") is not None
            else int(self.fork_max_turns)
        )
        turns = min(root_max_turns, save_turn + root_horizon)
        map_script = str(root_entry.get("map_script") or self.maps[0])
        num_civs = int(root_entry.get("players") or root_entry.get("num_civs") or self.args.num_civs)
        size = str(root_entry.get("size") or self.args.size)
        speed = str(root_entry.get("speed") or self.args.speed)
        handicap = str(
            root_entry.get("opponent_handicap") or root_entry.get("handicap") or "HANDICAP_PRINCE"
        ).strip().upper()
        if not handicap.startswith("HANDICAP_"):
            handicap = f"HANDICAP_{handicap}"
        handicap_pct = int(
            root_entry["opponent_handicap_pct"]
            if root_entry.get("opponent_handicap_pct") is not None
            else root_entry.get("handicap_pct", 100)
        )
        raw_mask = root_entry.get("major_mask") if root_entry.get("major_mask") is not None else root_entry.get("nn_mask")
        if raw_mask is not None:
            major_mask = int(raw_mask, 0) if isinstance(raw_mask, str) else int(raw_mask)
        elif handicap != "HANDICAP_PRINCE":
            major_mask = 1
        else:
            major_mask = -1

        major_latest = self.pools["major"].get_latest()
        cs_latest = self.pools["citystate"].get_latest()
        barb_latest = self.pools["barbarian"].get_latest()
        tact_entry = self.pools["tactical"].get_latest() if self.enable_all5 else None
        diplo_entry = self.pools["diplo"].get_latest() if self.enable_all5 else None
        civics_entry = self.pools["civics"].get_latest() if self.enable_civics else None
        econ_entry = self.pools["econ"].get_latest() if self.enable_econ else None
        if root_entry.get("temp") is not None:
            match_temp = max(0.05, float(root_entry["temp"]))
        else:
            match_temp = min(float(self.args.actor_temp), 0.35)
        spec_timeout: Optional[int] = None
        if root_entry.get("timeout") is not None:
            spec_timeout = max(60, int(root_entry["timeout"]))
        elif turns >= 320 or is_tv_rollout:
            spec_timeout = max(600, int(turns * 2))

        used_seeds: set = set()
        group_z_seed = (
            int(root_entry["z_seed"])
            if root_entry.get("z_seed") is not None
            else self._match_rng.randint(1, 2_000_000_000)
        )
        specs: List[Dict[str, Any]] = []
        for b_idx in range(k_branches):
            seed_b = self._match_rng.randint(1, 2_000_000_000)
            while seed_b in used_seeds:
                seed_b = (seed_b % 2_000_000_000) + 1
            used_seeds.add(seed_b)
            spec_b: Dict[str, Any] = {
                "match_id": f"{fork_group_id}_b{b_idx}_{uuid.uuid4().hex[:6]}",
                "bucket": "save_fork_grpo",
                "fork_group_id": fork_group_id,
                "fork_k": k_branches,
                "fork_branch_idx": b_idx,
                "root_id": root_id,
                "load_save": snap_path,
                "save_snap_url": f"/save_snap/{root_id}",
                "save_snap_sha256": snap_sha,
                "save_turn": save_turn,
                "true_victory_rollout": is_tv_rollout,
                "reseed": True,
                "seed": seed_b,
                "z_seed": group_z_seed,
                "turns": turns,
                "map": map_script,
                "size": size,
                "speed": speed,
                "handicap": handicap,
                "handicap_pct": handicap_pct,
                "num_civs": num_civs,
                "sharp_opp_z": False,
                "temp": match_temp,
                "minor_temp": float(self.args.minor_temp),
                "major_policy": major_latest.to_spec_dict(mode="sample", mask=major_mask),
                "major_opp_policy": None,
                "cs_policy": cs_latest.to_spec_dict(mode="sample", mask=-1),
                "barb_policy": barb_latest.to_spec_dict(mode="sample", mask=-1),
                "tact_policy": tact_entry.to_spec_dict(mode="sample", mask=major_mask) if tact_entry is not None else None,
                "diplo_policy": diplo_entry.to_spec_dict(mode="sample", mask=major_mask) if diplo_entry is not None else None,
                "civics_policy": civics_entry.to_spec_dict(mode="sample", mask=major_mask) if civics_entry is not None else None,
                "econ_policy": (
                    dict(
                        econ_entry.to_spec_dict(mode="sample", mask=major_mask),
                        url=f"/weights/econ/{econ_entry.policy_id}",
                    )
                    if econ_entry is not None
                    else None
                ),
                "tact_temp": float(self.args.tact_temp),
                "diplo_temp": float(self.args.diplo_temp),
                "civics_temp": float(getattr(self.args, "civics_temp", 0.50)),
                "econ_temp": float(getattr(self.args, "econ_temp", 0.50)),
                "freeze_minors": bool(getattr(self.args, "freeze_minors", False)),
                "freeze_cs_barb": bool(getattr(self.args, "freeze_cs_barb", False)),
                "major_gamma": float(self.gamma_win),
                "major_gamma_shape": float(self.gamma_shape),
                "victory_focus": bool(self.victory_focus),
                "minor_gamma": float(self.args.minor_gamma),
                "compute_aux": bool(self.arch == "v3" and self.aux_coef > 0.0),
                "done": False,
            }
            if spec_timeout is not None:
                spec_b["timeout"] = spec_timeout
            if econ_entry is not None:
                spec_b["econ_id"] = econ_entry.policy_id
                spec_b["econ_weights"] = f"/weights/econ/{econ_entry.policy_id}"
            if handicap != "HANDICAP_PRINCE":
                spec_b["opponent_handicap"] = handicap
                spec_b["opponent_handicap_pct"] = handicap_pct
            if root_entry.get("players") is not None:
                spec_b["players"] = int(root_entry["players"])
            if self.v_true_adjudicator_bytes is not None:
                spec_b["v_true_adjudicator"] = {
                    "url": "/adjudicator",
                    "sha256": self.v_true_adjudicator_sha256,
                }
            specs.append(spec_b)
        return specs

    def _build_crn_hard_group_specs_locked(self) -> List[Dict[str, Any]]:
        """Build K Turn-0 CRN branches sharing identical map/civ seed & handicap with distinct NN seeds."""
        k_branches = max(2, int(self.fork_k))
        fork_group_id = f"crn_{uuid.uuid4().hex[:10]}"
        map_script = self._match_rng.choice(self.maps)
        handicap, handicap_pct = self._match_rng.choice(self.crn_hard_rungs)
        shared_map_seed = self._match_rng.randint(1, 2_000_000_000)
        num_civs = int(self.args.num_civs)
        turns = int(self.crn_hard_turns)
        if handicap == "HANDICAP_PRINCE" and self._match_rng.random() < 0.30:
            major_mask = 1 << self._match_rng.randrange(max(1, num_civs))
        else:
            major_mask = 0x7 if self._match_rng.random() < 0.5 else 0x38

        major_latest = self.pools["major"].get_latest()
        cs_latest = self.pools["citystate"].get_latest()
        barb_latest = self.pools["barbarian"].get_latest()
        tact_entry = self.pools["tactical"].get_latest() if self.enable_all5 else None
        diplo_entry = self.pools["diplo"].get_latest() if self.enable_all5 else None
        civics_entry = self.pools["civics"].get_latest() if self.enable_civics else None
        econ_entry = self.pools["econ"].get_latest() if self.enable_econ else None

        specs: List[Dict[str, Any]] = []
        for b_idx in range(k_branches):
            nn_seed_b = self._match_rng.randint(1, 2_000_000_000)
            spec_b: Dict[str, Any] = {
                "match_id": f"{fork_group_id}_b{b_idx}_{uuid.uuid4().hex[:6]}",
                "bucket": "save_fork_grpo",
                "fork_group_id": fork_group_id,
                "fork_k": k_branches,
                "fork_branch_idx": b_idx,
                "seed": shared_map_seed,
                "z_seed": shared_map_seed,
                "nn_seed": nn_seed_b,
                "turns": turns,
                "map": map_script,
                "size": str(self.args.size),
                "speed": str(self.args.speed),
                "handicap": handicap,
                "handicap_pct": handicap_pct,
                "opponent_handicap": handicap,
                "opponent_handicap_pct": handicap_pct,
                "num_civs": num_civs,
                "sharp_opp_z": False,
                "temp": float(self.crn_hard_temp),
                "minor_temp": float(self.args.minor_temp),
                "major_policy": major_latest.to_spec_dict(mode="sample", mask=major_mask),
                "major_opp_policy": None,
                "cs_policy": cs_latest.to_spec_dict(mode="sample", mask=-1),
                "barb_policy": barb_latest.to_spec_dict(mode="sample", mask=-1),
                "tact_policy": tact_entry.to_spec_dict(mode="sample", mask=major_mask) if tact_entry is not None else None,
                "diplo_policy": diplo_entry.to_spec_dict(mode="sample", mask=major_mask) if diplo_entry is not None else None,
                "civics_policy": civics_entry.to_spec_dict(mode="sample", mask=major_mask) if civics_entry is not None else None,
                "econ_policy": (
                    dict(econ_entry.to_spec_dict(mode="sample", mask=major_mask), url=f"/weights/econ/{econ_entry.policy_id}")
                    if econ_entry is not None
                    else None
                ),
                "tact_temp": float(self.args.tact_temp),
                "diplo_temp": float(self.args.diplo_temp),
                "civics_temp": float(getattr(self.args, "civics_temp", 0.50)),
                "econ_temp": float(getattr(self.args, "econ_temp", 0.50)),
                "freeze_minors": bool(getattr(self.args, "freeze_minors", False)),
                "freeze_cs_barb": bool(getattr(self.args, "freeze_cs_barb", False)),
                "major_gamma": float(self.gamma_win),
                "major_gamma_shape": float(self.gamma_shape),
                "victory_focus": bool(self.victory_focus),
                "minor_gamma": float(self.args.minor_gamma),
                "compute_aux": bool(self.arch == "v3" and self.aux_coef > 0.0),
                "done": False,
            }
            if econ_entry is not None:
                spec_b["econ_id"] = econ_entry.policy_id
                spec_b["econ_weights"] = f"/weights/econ/{econ_entry.policy_id}"
            if self.v_true_adjudicator_bytes is not None:
                spec_b["v_true_adjudicator"] = {
                    "url": "/adjudicator",
                    "sha256": self.v_true_adjudicator_sha256,
                }
            specs.append(spec_b)
        return specs

    # -- Wave 11: In-Fleet Continuous Screening Eval (36g Greedy Mirror) ----
    def _maybe_enqueue_screen_eval(self, major_entry: LeagueEntry, major_upd: int) -> int:
        """Enqueue 36 deterministic greedy mirror specs (12 Fair / 12 King:100 / 12 Emp:100) if queue empty."""
        if self.screen_eval_every <= 0 or major_upd <= 0 or (major_upd % self.screen_eval_every != 0):
            return 0
        with self._screen_eval_lock:
            if self._screen_eval_queue:
                return 0
            round_id = f"scr_u{int(major_upd)}_v{int(major_entry.version)}_{uuid.uuid4().hex[:6]}"
            cs_entry = self.pools["citystate"].get_latest()
            barb_entry = self.pools["barbarian"].get_latest()
            tact_entry = self.pools["tactical"].get_latest() if self.enable_all5 else None
            diplo_entry = self.pools["diplo"].get_latest() if self.enable_all5 else None
            civics_entry = self.pools["civics"].get_latest() if self.enable_civics else None
            econ_entry = self.pools["econ"].get_latest() if self.enable_econ else None

            num_civs = max(2, int(self.args.num_civs))
            even_mask = sum(1 << p for p in range(0, num_civs, 2))
            odd_mask = sum(1 << p for p in range(1, num_civs, 2))
            screen_maps = ("Continents.lua", "Pangaea.lua", "Archipelago.lua")
            map_seeds: List[Tuple[str, int]] = [
                (screen_maps[0], 10101),
                (screen_maps[0], 10102),
                (screen_maps[1], 10201),
                (screen_maps[1], 10202),
                (screen_maps[2], 10301),
                (screen_maps[2], 10302),
            ]
            suites: Tuple[Tuple[str, str, int], ...] = (
                ("fair", "HANDICAP_PRINCE", 100),
                ("king100", "HANDICAP_KING", 100),
                ("emp100", "HANDICAP_EMPEROR", 100),
            )
            eval_turns = 200
            specs: List[Dict[str, Any]] = []
            for suite_name, hc, hc_pct in suites:
                for m_script, base_seed in map_seeds:
                    for side_lbl, mask_v in (("e", even_mask), ("o", odd_mask)):
                        sp: Dict[str, Any] = {
                            "match_id": f"{round_id}_{suite_name}_{Path(m_script).stem[:4].lower()}_s{base_seed}_{side_lbl}",
                            "bucket": "eval_screen",
                            "eval_only": True,
                            "eval_round_id": round_id,
                            "eval_suite": suite_name,
                            "eval_upd": int(major_upd),
                            "eval_policy_id": major_entry.policy_id,
                            "eval_policy_version": int(major_entry.version),
                            "seed": int(base_seed),
                            "turns": eval_turns,
                            "map": m_script,
                            "size": str(self.args.size),
                            "speed": str(self.args.speed),
                            "handicap": hc,
                            "handicap_pct": hc_pct,
                            "num_civs": num_civs,
                            "sharp_opp_z": False,
                            "temp": 0.0,
                            "minor_temp": 0.0,
                            "major_policy": major_entry.to_spec_dict(mode="greedy", mask=mask_v),
                            "major_opp_policy": None,
                            "cs_policy": cs_entry.to_spec_dict(mode="greedy", mask=-1),
                            "barb_policy": barb_entry.to_spec_dict(mode="greedy", mask=-1),
                            "tact_policy": tact_entry.to_spec_dict(mode="greedy", mask=mask_v) if tact_entry is not None else None,
                            "diplo_policy": diplo_entry.to_spec_dict(mode="greedy", mask=mask_v) if diplo_entry is not None else None,
                            "civics_policy": civics_entry.to_spec_dict(mode="greedy", mask=mask_v) if civics_entry is not None else None,
                            "econ_policy": (
                                dict(
                                    econ_entry.to_spec_dict(mode="greedy", mask=mask_v),
                                    url=f"/weights/econ/{econ_entry.policy_id}",
                                )
                                if econ_entry is not None
                                else None
                            ),
                            "tact_temp": 0.0,
                            "diplo_temp": 0.0,
                            "civics_temp": 0.0,
                            "econ_temp": 0.0,
                            "freeze_minors": True,
                            "freeze_cs_barb": True,
                            "compute_aux": False,
                            "done": False,
                        }
                        if hc != "HANDICAP_PRINCE":
                            sp["opponent_handicap"] = hc
                            sp["opponent_handicap_pct"] = hc_pct
                        if econ_entry is not None:
                            sp["econ_id"] = econ_entry.policy_id
                            sp["econ_weights"] = f"/weights/econ/{econ_entry.policy_id}"
                        specs.append(sp)
            for sp in specs:
                self._screen_eval_queue.append(sp)
            self._screen_eval_rounds_active[round_id] = {
                "round_id": round_id,
                "upd": int(major_upd),
                "policy_id": major_entry.policy_id,
                "policy_version": int(major_entry.version),
                "expected_total": len(specs),
                "created_at": time.time(),
                "results": {"fair": [], "king100": [], "emp100": []},
                "seen_match_ids": set(),
            }
            # Trim stale incomplete rounds if > 3 accumulate
            while len(self._screen_eval_rounds_active) > 3:
                oldest_k = min(
                    self._screen_eval_rounds_active.keys(),
                    key=lambda k: float(self._screen_eval_rounds_active[k].get("created_at", 0.0)),
                )
                self._screen_eval_rounds_active.pop(oldest_k, None)
            _log(
                f"[screen-eval] enqueued {len(specs)} greedy mirror specs "
                f"(round={round_id}, policy={major_entry.policy_id}, upd={major_upd})"
            )
            return len(specs)

    def _record_screen_eval_episode(self, ep: ParsedCoEvEpisode) -> Optional[Dict[str, Any]]:
        """Aggregate an `eval_screen` episode without touching any training buffer/counter."""
        round_id = getattr(ep, "eval_round_id", None)
        suite = getattr(ep, "eval_suite", None)
        if not round_id or suite not in ("fair", "king100", "emp100"):
            return None
        summary: Optional[Dict[str, Any]] = None
        save_best_pid: Optional[str] = None
        with self._screen_eval_lock:
            r_st = self._screen_eval_rounds_active.get(str(round_id))
            if r_st is None:
                return None
            seen_ids: set = r_st["seen_match_ids"]
            if ep.match_id in seen_ids:
                return None
            seen_ids.add(ep.match_id)
            if ep.nn_won is None:
                r_st["failed"] = int(r_st.get("failed", 0)) + 1
            else:
                r_st["results"][str(suite)].append(1.0 if bool(ep.nn_won) else 0.0)
            # Finalize if all expected episodes accounted for OR round expired (>600s)
            n_done = sum(len(v) for v in r_st["results"].values())
            n_seen = n_done + int(r_st.get("failed", 0))
            expired = (time.time() - float(r_st["created_at"])) > 600.0
            if n_seen < int(r_st["expected_total"]) and not expired:
                return None

            self._screen_eval_rounds_active.pop(str(round_id), None)
            fair_res = r_st["results"]["fair"]
            king_res = r_st["results"]["king100"]
            emp_res = r_st["results"]["emp100"]
            fair_wr = (sum(fair_res) / float(len(fair_res))) if fair_res else 0.0
            king_wr = (sum(king_res) / float(len(king_res))) if king_res else 0.0
            emp_wr = (sum(emp_res) / float(len(emp_res))) if emp_res else 0.0
            mean_wr = (fair_wr + king_wr + emp_wr) / 3.0
            composite = 0.25 * fair_wr + 0.35 * king_wr + 0.40 * emp_wr
            is_best = composite > self._screen_eval_best_score
            if is_best:
                self._screen_eval_best_score = composite
                self._screen_eval_best_version = int(r_st["policy_version"])
                save_best_pid = str(r_st["policy_id"])
            summary = {
                "round_id": str(round_id),
                "timestamp": time.time(),
                "upd": int(r_st["upd"]),
                "policy_id": str(r_st["policy_id"]),
                "policy_version": int(r_st["policy_version"]),
                "games": int(n_done),
                "fair_n": len(fair_res),
                "fair_wr": round(fair_wr, 4),
                "king100_n": len(king_res),
                "king100_wr": round(king_wr, 4),
                "emp100_n": len(emp_res),
                "emp100_wr": round(emp_wr, 4),
                "mean_wr": round(mean_wr, 4),
                "composite_score": round(composite, 4),
                "is_best": bool(is_best),
                "best_score": round(self._screen_eval_best_score, 4),
                "best_version": int(self._screen_eval_best_version),
                "elapsed_s": round(time.time() - float(r_st["created_at"]), 1),
            }
            self._screen_eval_latest = summary
            self._screen_eval_rounds += 1

        if save_best_pid is not None:
            pol_res = self.pools["major"].get_bytes(save_best_pid)
            if pol_res is not None:
                _atomic_write_bytes(self.work_dir / "policy_major_best_screen.cvnn", pol_res[1])
        if summary is not None:
            jsonl_path = self.work_dir / "screening_eval.jsonl"
            with open(jsonl_path, "a", encoding="utf-8") as jf:
                jf.write(json.dumps(summary) + "\n")
                jf.flush()
            best_tag = " *NEW BEST -> policy_major_best_screen.cvnn*" if summary["is_best"] else ""
            _log(
                f"[screen-eval] DONE {summary['policy_id']} (upd={summary['upd']}, {summary['games']}g): "
                f"Fair={summary['fair_wr']*100:.1f}%, King100={summary['king100_wr']*100:.1f}%, "
                f"Emp100={summary['emp100_wr']*100:.1f}%, comp={summary['composite_score']:.4f}{best_tag}"
            )
        return summary

    def sample_match_spec(self) -> Dict[str, Any]:
        p_latest, p_hist, p_base, p_hard, p_boss = self.mix_probs
        turns = self.current_turns()
        num_civs = int(self.args.num_civs)

        with self._match_lock:
            # Wave 11: Dispense 1 in-fleet screening eval spec per 6 polls while queue is non-empty
            with self._screen_eval_lock:
                if self._screen_eval_queue:
                    self._screen_eval_poll_ctr += 1
                    if self._screen_eval_poll_ctr % 6 == 0:
                        spec_ev = self._screen_eval_queue.popleft()
                        self._match_counts["eval_screen"] = self._match_counts.get("eval_screen", 0) + 1
                        return spec_ev
            # Wave 9C/10A: Dispense queued CRN group branches first so all K branches share one map/root & policy!
            if self._pending_fork_groups:
                spec_fg = self._pending_fork_groups.popleft()
                self._match_counts["save_fork_grpo"] = self._match_counts.get("save_fork_grpo", 0) + 1
                return spec_fg
            if self.crn_hard_grpo_prob > 0.0:
                p_crn = self.crn_hard_grpo_prob
                q_crn = 1.0 if p_crn >= 1.0 else (p_crn / max(float(self.fork_k) * (1.0 - p_crn) + p_crn, 1e-9))
                if self._match_rng.random() < q_crn:
                    group_specs = self._build_crn_hard_group_specs_locked()
                    for extra_spec in group_specs[1:]:
                        self._pending_fork_groups.append(extra_spec)
                    self._match_counts["save_fork_grpo"] = self._match_counts.get("save_fork_grpo", 0) + 1
                    return group_specs[0]
            if self.save_fork_prob > 0.0 and self._save_pool:
                p_sf = self.save_fork_prob
                q_trig = (
                    1.0
                    if p_sf >= 1.0
                    else (p_sf / max(float(self.fork_k) * (1.0 - p_sf) + p_sf, 1e-9))
                )
                if self._match_rng.random() < q_trig:
                    root_entry = self._sample_prioritized_root_locked()
                    group_specs = self._build_fork_group_specs_locked(root_entry)
                    for extra_spec in group_specs[1:]:
                        self._pending_fork_groups.append(extra_spec)
                    self._match_counts["save_fork_grpo"] = self._match_counts.get("save_fork_grpo", 0) + 1
                    return group_specs[0]

            u = self._match_rng.random()
            if u < p_latest:
                bucket = "latest_coev"
            elif u < p_latest + p_hist:
                bucket = "historical_mix"
            elif u < p_latest + p_hist + p_base:
                bucket = "r3_baseline"
            elif u < p_latest + p_hist + p_base + p_hard or p_boss <= 0.0:
                bucket = "hard_scenario"
            else:
                bucket = "boss_raid"
            self._match_counts[bucket] = self._match_counts.get(bucket, 0) + 1

            major_latest = self.pools["major"].get_latest()
            cs_latest = self.pools["citystate"].get_latest()
            barb_latest = self.pools["barbarian"].get_latest()
            tact_entry = self.pools["tactical"].get_latest() if self.enable_all5 else None
            diplo_entry = self.pools["diplo"].get_latest() if self.enable_all5 else None
            civics_entry = self.pools["civics"].get_latest() if self.enable_civics else None
            econ_entry = self.pools["econ"].get_latest() if self.enable_econ else None

            map_script = self._match_rng.choice(self.maps)
            handicap = "HANDICAP_PRINCE"
            handicap_pct = 100
            major_mask = -1
            major_entry = major_latest
            major_opp_entry = None
            cs_entry = cs_latest
            barb_entry = barb_latest
            boss_seat: Optional[int] = None

            if bucket == "latest_coev":
                # Joint co-evolution of latest policies across all roles
                pass
            elif bucket == "historical_mix":
                # Wave 6: Mixed 6-FFA lobbies (50% 3v3 / 30% 2v4 / 20% 1v5) & ALWAYS sample major_opp_entry
                # (fixes Wave 5 sub==1 bug where major_opp_entry was left None -> fell back to r3 baseline!)
                k_seats = _sample_ffa_seat_count(self._match_rng, num_civs)
                major_mask = _random_k_mask(self._match_rng, num_civs, k_seats)
                major_opp_entry = self.pools["major"].sample_historical(self._match_rng)
                if self._match_rng.random() < 0.50:
                    cs_entry = self.pools["citystate"].sample_historical(self._match_rng)
                    barb_entry = self.pools["barbarian"].sample_historical(self._match_rng)
            elif bucket == "r3_baseline":
                # Trainable major seats vs original Vox Populi r3 baseline opponents
                # Mixed 6-FFA lobbies (50% 3v3 / 30% 2v4 / 20% 1v5), remaining seats run r3 baseline!
                k_seats = _sample_ffa_seat_count(self._match_rng, num_civs)
                major_mask = _random_k_mask(self._match_rng, num_civs, k_seats)
                cs_entry = self.pools["citystate"].get_entry(R3_BASELINE_ID) or cs_latest
                barb_entry = self.pools["barbarian"].get_entry(R3_BASELINE_ID) or barb_latest
            elif bucket == "boss_raid":
                # Boss Raid (5 Prince NN seats vs 1 randomly placed boosted Boss seat)
                boss_seat = self._match_rng.randrange(max(2, num_civs))
                major_mask = ((1 << num_civs) - 1) ^ (1 << boss_seat)
                handicap, handicap_pct = self._match_rng.choice(self.boss_raid_rungs)
                all_maps = list(self.maps)
                if "Continents.lua" not in all_maps:
                    all_maps.append("Continents.lua")
                map_script = self._match_rng.choice(all_maps)
                # Mix Boss seat between historical league NN Boss and r3 baseline Boss (50/50 when historical exists)
                if self._match_rng.random() < 0.50:
                    cand_opp = self.pools["major"].sample_historical(self._match_rng)
                    if cand_opp is not None and not cand_opp.is_baseline and cand_opp.policy_id != major_latest.policy_id:
                        major_opp_entry = cand_opp
            else:
                # Scaled King-Breaker / Parity-First Handicap Pyramid (3v3 mirror seats)
                if self.dynamic_handicap:
                    idx = self._handicap_rung_idx
                    max_idx = len(DYNAMIC_HANDICAP_LADDER) - 1
                    u_pyr = self._match_rng.random()
                    # Pyramid: 40% lower rungs, 45% current rung, 15% next rung
                    if idx > 0 and u_pyr < 0.40:
                        chosen_idx = self._match_rng.randint(0, idx - 1)
                    elif idx < max_idx and u_pyr >= 0.85:
                        chosen_idx = idx + 1
                    else:
                        chosen_idx = idx
                    handicap, handicap_pct = DYNAMIC_HANDICAP_LADDER[chosen_idx]
                    # Train across ALL 3 maps (Continents, Pangaea, Archipelago) — never drop Continents
                    all_maps = list(self.maps)
                    if "Continents.lua" not in all_maps:
                        all_maps.append("Continents.lua")
                    map_script = self._match_rng.choice(all_maps)
                else:
                    handicap, handicap_pct = self._match_rng.choice(self.hard_scenarios)
                    map_script = self._match_rng.choice(HARD_STRESS_MAPS)
                # Strictly 3v3 mirror seats for hard_scenario (fixes 3v3 comment vs 2v4/1v5 mismatch)
                k_hard = max(1, num_civs // 2)
                major_mask = _random_k_mask(self._match_rng, num_civs, k_hard)

            # Zero-cheat nuance curriculum on Prince matches (+ multi-era starts on Boss Raid):
            # sharp-z sparring, multi-era starts with era-matched turn caps, 250t long Ancient games, cramped maps
            size = str(self.args.size)
            era = ""
            players: Optional[int] = None
            minors: Optional[int] = None
            sharp_opp_z = False
            sharp_opp_archetype: Optional[str] = None
            if handicap == "HANDICAP_PRINCE":
                if (
                    bucket in ("latest_coev", "historical_mix")
                    and self.sharp_opp_z_prob > 0.0
                    and self._match_rng.random() < self.sharp_opp_z_prob
                ):
                    sharp_opp_z = True
                    sharp_opp_archetype = self._sample_sharp_z_archetype()
                if self.era_shift_prob > 0.0 and self._match_rng.random() < self.era_shift_prob:
                    era = self._match_rng.choice(ERA_SHIFT_POOL)
                    turns = min(turns, ERA_TURN_CAPS.get(era, 150))
                elif self.long_game_prob > 0.0 and self._match_rng.random() < self.long_game_prob:
                    turns = max(turns, self.long_game_turns)
                if self.cramped_prob > 0.0 and self._match_rng.random() < self.cramped_prob:
                    size = "WORLDSIZE_TINY"
                    players = max(6, num_civs)
            elif bucket == "boss_raid":
                if self.era_shift_prob > 0.0 and self._match_rng.random() < self.era_shift_prob:
                    era = self._match_rng.choice(ERA_SHIFT_POOL)
                    turns = min(turns, ERA_TURN_CAPS.get(era, 150))

            # Sharp-temp sparring mix: 70% actor_temp (0.35) / 30% sharp_actor_temp (0.15)
            # Run hard_scenario / boss_raid at lower temp <= 0.35 so stochastic noise doesn't crush hard games.
            if self.sharp_temp_prob > 0.0 and self._match_rng.random() < self.sharp_temp_prob:
                match_temp = self.sharp_actor_temp
            else:
                match_temp = float(self.args.actor_temp)
            if bucket in ("hard_scenario", "boss_raid"):
                match_temp = min(match_temp, 0.35)

            seed = self._match_rng.randint(1, 2_000_000_000)

        # Fix historical_mix PFSP specialist rigging: whenever an NN opponent (`major_opp_entry`)
        # is active, give BOTH sides identical specialists (mask=-1) so historical NN matches are fair!
        specialist_mask = -1 if (major_opp_entry is not None and not major_opp_entry.is_baseline) else major_mask
        spec_out: Dict[str, Any] = {
            "match_id": uuid.uuid4().hex[:16],
            "bucket": bucket,
            "seed": seed,
            "turns": turns,
            "map": map_script,
            "size": size,
            "speed": str(self.args.speed),
            "handicap": handicap,
            "handicap_pct": handicap_pct,
            "num_civs": num_civs,
            "sharp_opp_z": sharp_opp_z,
            "temp": match_temp,
            "minor_temp": float(self.args.minor_temp),
            "major_policy": major_entry.to_spec_dict(mode="sample", mask=major_mask),
            "major_opp_policy": major_opp_entry.to_spec_dict(mode="sample", mask=-1) if major_opp_entry is not None else None,
            "cs_policy": cs_entry.to_spec_dict(mode="sample", mask=-1),
            "barb_policy": barb_entry.to_spec_dict(mode="sample", mask=-1),
            "tact_policy": tact_entry.to_spec_dict(mode="sample", mask=specialist_mask) if tact_entry is not None else None,
            "diplo_policy": diplo_entry.to_spec_dict(mode="sample", mask=specialist_mask) if diplo_entry is not None else None,
            "civics_policy": civics_entry.to_spec_dict(mode="sample", mask=specialist_mask) if civics_entry is not None else None,
            "econ_policy": (
                dict(
                    econ_entry.to_spec_dict(mode="sample", mask=specialist_mask),
                    url=f"/weights/econ/{econ_entry.policy_id}",
                )
                if econ_entry is not None
                else None
            ),
            "tact_temp": float(self.args.tact_temp),
            "diplo_temp": float(self.args.diplo_temp),
            "civics_temp": float(getattr(self.args, "civics_temp", 0.50)),
            "econ_temp": float(getattr(self.args, "econ_temp", 0.50)),
            "freeze_minors": bool(getattr(self.args, "freeze_minors", False)),
            "freeze_cs_barb": bool(getattr(self.args, "freeze_cs_barb", False)),
            "major_gamma": float(self.gamma_win),
            "major_gamma_shape": float(self.gamma_shape),
            "victory_focus": bool(self.victory_focus),
            "minor_gamma": float(self.args.minor_gamma),
            "compute_aux": bool(self.arch == "v3" and self.aux_coef > 0.0),
            "done": False,
        }
        if econ_entry is not None:
            spec_out["econ_id"] = econ_entry.policy_id
            spec_out["econ_weights"] = f"/weights/econ/{econ_entry.policy_id}"
        if bucket in ("hard_scenario", "boss_raid") and handicap != "HANDICAP_PRINCE":
            spec_out["opponent_handicap"] = handicap
            spec_out["opponent_handicap_pct"] = handicap_pct
        if sharp_opp_archetype is not None:
            spec_out["sharp_opp_archetype"] = sharp_opp_archetype
        if boss_seat is not None:
            spec_out["boss_seat"] = boss_seat
        if era:
            spec_out["era"] = era
            spec_out["start_era"] = era
        if players is not None:
            spec_out["players"] = players
        if minors is not None:
            spec_out["minors"] = minors
        if self.v_true_adjudicator_bytes is not None:
            spec_out["v_true_adjudicator"] = {
                "url": "/adjudicator",
                "sha256": self.v_true_adjudicator_sha256,
            }
        return spec_out

    def sample_match_spec_batch(self, n: int = 16) -> List[Dict[str, Any]]:
        """Sample up to `n` match specs for batch leasing (`GET /match_spec_batch`)."""
        count = max(1, min(64, int(n)))
        return [self.sample_match_spec() for _ in range(count)]

    # -- Episode Ingestion + Fast HTTP Backpressure + PPO Policy-Lag --------
    def check_accept_backpressure(self) -> Tuple[bool, Dict[str, Any]]:
        """Pre-body check invoked BEFORE reading POST payload so full-queue rejections cost 0 RAM/bandwidth."""
        with self._global_lock:
            if self.is_budget_exhausted():
                return False, {
                    "done": True,
                    "reason": self.done_reason(),
                    "status": int(HTTPStatus.GONE),
                }
            if self._pending_parses >= self.max_pending_parses:
                self._dropped_backpressure += 1
                return False, {
                    "accepted": False,
                    "overloaded": True,
                    "pending_parses": self._pending_parses,
                    "max_pending_parses": self.max_pending_parses,
                    "status": int(HTTPStatus.SERVICE_UNAVAILABLE),
                }
        return True, {}

    def submit_episode_payload(self, raw_bytes: bytes) -> Tuple[bool, Dict[str, Any]]:
        with self._global_lock:
            if self.is_budget_exhausted():
                return False, {
                    "done": True,
                    "reason": self.done_reason(),
                    "status": int(HTTPStatus.GONE),
                }
            if self._pending_parses >= self.max_pending_parses:
                self._dropped_backpressure += 1
                return False, {
                    "accepted": False,
                    "overloaded": True,
                    "pending_parses": self._pending_parses,
                    "max_pending_parses": self.max_pending_parses,
                    "status": int(HTTPStatus.SERVICE_UNAVAILABLE),
                }
            self._games_accepted += 1
            self._pending_parses += 1

        freeze_minors = bool(getattr(self.args, "freeze_minors", False))
        parse_cs_barb = not freeze_minors and not bool(getattr(self.args, "freeze_cs_barb", False))
        parse_tact_diplo = not freeze_minors and self.enable_all5
        parse_civics = not freeze_minors and self.enable_civics
        parse_econ = not freeze_minors and self.enable_econ
        compute_aux = (self.arch == "v3" and self.aux_coef > 0.0)
        v_true_adj_str = str(self.v_true_adjudicator_path) if self.v_true_adjudicator_path is not None else None
        fut = self._parse_pool.submit(
            parse_coev_episode_tar_bytes,
            raw_bytes,
            float(self.gamma_win),
            float(self.args.minor_gamma),
            parse_cs_barb,
            parse_tact_diplo,
            parse_civics,
            float(self.gamma_shape),
            compute_aux,
            parse_econ,
            v_true_adj_str,
        )
        fut.add_done_callback(self._on_parse_done)
        return True, {
            "accepted": True,
            "versions": {
                "major": self.pools["major"].get_latest_version(),
                "citystate": self.pools["citystate"].get_latest_version(),
                "barbarian": self.pools["barbarian"].get_latest_version(),
            },
            "turns": self.current_turns(),
        }

    def submit_parsed_episode_payload(self, raw_bytes: bytes) -> Tuple[bool, Dict[str, Any]]:
        """Zero-copy fast path for `POST /submit_parsed` (`COEV1BIN`): <1 ms, no ProcessPoolExecutor or pickle."""
        if self.is_budget_exhausted():
            return False, {
                "done": True,
                "reason": self.done_reason(),
                "status": int(HTTPStatus.GONE),
            }

        freeze_minors = bool(getattr(self.args, "freeze_minors", False))
        parse_cs_barb = not freeze_minors and not bool(getattr(self.args, "freeze_cs_barb", False))
        parse_tact_diplo = not freeze_minors and self.enable_all5
        parse_civics = not freeze_minors and self.enable_civics
        parse_econ = not freeze_minors and self.enable_econ

        try:
            ep = unpack_episode_coev1(
                raw_bytes,
                parse_cs_barb=parse_cs_barb,
                parse_tact_diplo=parse_tact_diplo,
                parse_civics=parse_civics,
                parse_econ=parse_econ,
            )
        except Exception as exc:
            with self._global_lock:
                self._parse_errors += 1
            _log(f"COEV1BIN unpack error: {type(exc).__name__}: {exc}")
            return False, {
                "accepted": False,
                "error": f"Invalid COEV1BIN payload: {exc}",
                "status": int(HTTPStatus.BAD_REQUEST),
            }

        if ep is None:
            with self._global_lock:
                self._parse_errors += 1
            return False, {
                "accepted": False,
                "error": "Empty COEV1BIN episode payload",
                "status": int(HTTPStatus.BAD_REQUEST),
            }

        is_eval_only = bool(getattr(ep, "eval_only", False) or ep.bucket == "eval_screen")
        with self._global_lock:
            if self.is_budget_exhausted():
                return False, {
                    "done": True,
                    "reason": self.done_reason(),
                    "status": int(HTTPStatus.GONE),
                }
            if not is_eval_only:
                self._games_accepted += 1
                self._parsed_fast_received += 1

        self._on_episode_parsed(ep)
        return True, {
            "accepted": True,
            "parsed_fast_path": True,
            "versions": {
                "major": self.pools["major"].get_latest_version(),
                "citystate": self.pools["citystate"].get_latest_version(),
                "barbarian": self.pools["barbarian"].get_latest_version(),
            },
            "turns": self.current_turns(),
        }

    def _record_hard_outcome(self, ep: ParsedCoEvEpisode) -> None:
        if ep.bucket != "hard_scenario" or ep.nn_won is None:
            return
        h_norm = str(ep.handicap).strip().upper()
        if not h_norm.startswith("HANDICAP_"):
            h_norm = f"HANDICAP_{h_norm}"
        pct = int(ep.handicap_pct)
        won = bool(ep.nn_won)
        promo_msg: Optional[str] = None
        with self._metrics_lock:
            major_updates = int(self._role_metrics["major"]["updates"])
        with self._match_lock:
            self._hard_outcomes.append((h_norm, pct, won))
            if self.dynamic_handicap:
                cur_h, cur_pct = DYNAMIC_HANDICAP_LADDER[self._handicap_rung_idx]
                if (h_norm, pct) == (cur_h, cur_pct):
                    self._rung_outcomes.append(won)
                    n_rung = len(self._rung_outcomes)
                    if n_rung >= 32 and major_updates >= self.fair_health_min_updates:
                        rung_wr = sum(1 for w in self._rung_outcomes if w) / n_rung
                        if rung_wr >= 0.50 and self._handicap_rung_idx < len(DYNAMIC_HANDICAP_LADDER) - 1:
                            old_lbl = _format_handicap_rung(cur_h, cur_pct)
                            self._handicap_rung_idx += 1
                            self._rung_promotions += 1
                            new_lbl = _format_handicap_rung(*DYNAMIC_HANDICAP_LADDER[self._handicap_rung_idx])
                            self._rung_outcomes.clear()
                            promo_msg = f"[ladder] PROMOTE {old_lbl} -> {new_lbl} (rung_wr={rung_wr:.3f} over {n_rung} games)"
                        elif rung_wr < 0.12 and self._handicap_rung_idx > 0:
                            old_lbl = _format_handicap_rung(cur_h, cur_pct)
                            self._handicap_rung_idx -= 1
                            self._rung_demotions += 1
                            new_lbl = _format_handicap_rung(*DYNAMIC_HANDICAP_LADDER[self._handicap_rung_idx])
                            self._rung_outcomes.clear()
                            promo_msg = f"[ladder] STEP-BACK {old_lbl} -> {new_lbl} (rung_wr={rung_wr:.3f} over {n_rung} games)"
        if promo_msg:
            _log(promo_msg)

    def _record_boss_raid_outcome(self, ep: ParsedCoEvEpisode) -> None:
        """Track Boss Raid outcomes strictly separate from the 3v3 dynamic handicap ladder."""
        if ep.bucket != "boss_raid" or ep.nn_won is None:
            return
        h_norm = str(ep.handicap).strip().upper()
        if not h_norm.startswith("HANDICAP_"):
            h_norm = f"HANDICAP_{h_norm}"
        pct = int(ep.handicap_pct)
        won = bool(ep.nn_won)
        with self._match_lock:
            self._boss_raid_outcomes.append((h_norm, pct, won))

    def _record_r3_outcome(self, ep: ParsedCoEvEpisode) -> None:
        """Track seat-calibrated R3 baseline win-rate for Fair-Health auto-throttle."""
        if ep.bucket != "r3_baseline" or ep.nn_won is None:
            return
        n_tot = max(2, int(ep.num_civs))
        k_seats = bin(ep.major_mask).count("1") if ep.major_mask > 0 else max(1, n_tot // 2)
        k_seats = max(1, min(n_tot - 1, k_seats))
        y = 1.0 if ep.nn_won else 0.0
        asymmetric = (2 * k_seats != n_tot)
        seat_offset = math.log(float(k_seats) / float(max(1, n_tot - k_seats)))
        with self._match_lock:
            p_pred = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, self._r3_bt_delta + seat_offset))))
            self._r3_bt_delta = max(-4.0, min(4.0, self._r3_bt_delta + 0.05 * (y - p_pred)))
            obs_cal = (1.0 / (1.0 + math.exp(-self._r3_bt_delta))) if asymmetric else y
            self._r3_outcomes.append(float(obs_cal))

    def _record_sharp_z_outcome(self, ep: ParsedCoEvEpisode) -> None:
        if not ep.sharp_opp_archetype or ep.nn_won is None:
            return
        if ep.major_mask < 0:
            learner_won = ep.winner_player >= 0 and ep.winner_player < max(1, ep.num_civs // 2)
        else:
            learner_won = bool(ep.nn_won)
        arch = str(ep.sharp_opp_archetype)
        y = 1.0 if learner_won else 0.0
        with self._match_lock:
            rec = self._sharp_z_bandit.get(arch)
            if rec is None:
                return
            if rec["games"] <= 0.0:
                rec["w_ema"] = y
            else:
                rec["w_ema"] = 0.88 * float(rec["w_ema"]) + 0.12 * y
            rec["games"] = float(rec["games"]) + 1.0

    def _on_parse_done(self, fut: concurrent.futures.Future) -> None:
        ep: Optional[ParsedCoEvEpisode] = None
        try:
            ep = fut.result()
        except Exception as exc:
            _log(f"episode parse error: {type(exc).__name__}: {exc}")

        with self._global_lock:
            self._pending_parses = max(0, self._pending_parses - 1)
            if ep is None:
                self._parse_errors += 1
                return
        self._on_episode_parsed(ep)

    def _on_episode_parsed(self, ep: ParsedCoEvEpisode) -> None:
        if getattr(ep, "eval_only", False) or ep.bucket == "eval_screen":
            self._record_screen_eval_episode(ep)
            return

        with self._global_lock:
            self._games_received += 1
            self._arrival_times.append(ep.received_at)

        self._record_hard_outcome(ep)
        self._record_boss_raid_outcome(ep)
        self._record_r3_outcome(ep)
        self._record_sharp_z_outcome(ep)
        if ep.bucket == "historical_mix" and ep.major_opp_policy_id and ep.nn_won is not None:
            n_tot = max(2, int(ep.num_civs))
            k_seats = bin(ep.major_mask).count("1") if ep.major_mask > 0 else max(1, n_tot // 2)
            self.pools["major"].record_match_outcome(
                ep.major_opp_policy_id,
                bool(ep.nn_won),
                learner_seats=k_seats,
                total_seats=n_tot,
            )
        if ep.bucket in ("r3_baseline", "historical_mix") and ep.nn_won is not None:
            self._refresh_fair_health_throttle()

        # Enforce PPO policy-lag limit independently per role!
        # Stale trajectories (lag > max_policy_lag) or seed/baseline episodes (version < 0)
        # are dropped from gradient updates while historical checkpoints remain opponents.
        if ep.major_game is not None:
            # Wave 8: ensure BOTH COEV1BIN and tar paths carry continuous handicap_strength in scenario_ctx[2]
            hs_val = _handicap_to_strength(ep.handicap, ep.handicap_pct)
            cur_sc = getattr(ep.major_game, "scenario_ctx", None)
            if cur_sc is not None and len(cur_sc) == D_SCENARIO_CTX:
                sc_new = np.array(cur_sc, dtype=np.float32, copy=True)
                sc_new[2] = hs_val
            else:
                sc_new = _build_scenario_ctx(
                    ep.bucket,
                    "",
                    int(getattr(ep.major_game, "max_turn", 150) or 150),
                    handicap=ep.handicap,
                    handicap_pct=ep.handicap_pct,
                )
            ep.major_game.scenario_ctx = sc_new
            ep.major_game.policy_version = int(ep.major_policy_version)

            cur_m = self.pools["major"].get_latest_version()
            lag_m = cur_m - ep.major_policy_version
            major_fresh_cap = self.major_fresh_cap()
            shed_major = False
            fg_id = getattr(ep.major_game, "fork_group_id", None) or getattr(ep, "fork_group_id", None)
            fg_k = int(getattr(ep.major_game, "fork_k", 0) or getattr(ep, "fork_k", 0) or self.fork_k)
            ep_root_id = getattr(ep.major_game, "root_id", None) or getattr(ep, "root_id", None)
            ep_save_turn = int(getattr(ep.major_game, "save_turn", 0) or getattr(ep, "save_turn", 0) or 0)
            ep_tv_rollout = bool(
                getattr(ep.major_game, "true_victory_rollout", False)
                or getattr(ep, "true_victory_rollout", False)
            )
            ep_spec_turns = int(
                getattr(ep.major_game, "spec_turns", 0)
                or getattr(ep, "spec_turns", 0)
                or getattr(ep.major_game, "max_turn", 0)
                or 0
            )
            ep.major_game.root_id = ep_root_id
            ep.major_game.save_turn = ep_save_turn
            ep.major_game.true_victory_rollout = ep_tv_rollout
            ep.major_game.spec_turns = ep_spec_turns
            is_long_fg = (ep_spec_turns >= 320) or (int(getattr(ep.major_game, "max_turn", 0) or 0) >= 320) or ep_tv_rollout
            fg_timeout_s = max(float(self.fork_group_timeout_s), 480.0) if is_long_fg else float(self.fork_group_timeout_s)
            now_fg = time.time()
            completed_fg_stats: Optional[Tuple[Optional[str], List[Any], List[Optional[bool]]]] = None
            with self._major_cond:
                if ep.major_policy_version >= 0 and lag_m <= self.max_policy_lag:
                    if fg_id:
                        gid_s = str(fg_id)
                        target_k = max(2, fg_k)
                        ep.major_game.fork_group_id = gid_s
                        ep.major_game.fork_k = target_k
                        st = self._fork_group_buffer.get(gid_s)
                        if st is None:
                            st = {
                                "games": [],
                                "nn_wons": [],
                                "fork_k": target_k,
                                "first_at": now_fg,
                                "timeout_s": fg_timeout_s,
                                "root_id": ep_root_id,
                            }
                            self._fork_group_buffer[gid_s] = st
                        else:
                            st["timeout_s"] = max(float(st.get("timeout_s", self.fork_group_timeout_s)), fg_timeout_s)
                            if not st.get("root_id") and ep_root_id:
                                st["root_id"] = ep_root_id
                        st["games"].append(ep.major_game)
                        st["nn_wons"].append(ep.nn_won)
                        if len(st["games"]) >= int(st["fork_k"]):
                            popped = self._fork_group_buffer.pop(gid_s)
                            ready_games = popped["games"]
                            if popped.get("root_id"):
                                completed_fg_stats = (popped.get("root_id"), list(ready_games), list(popped.get("nn_wons") or ()))
                            if len(self._major_fresh_queue) >= major_fresh_cap + target_k:
                                shed_major = True
                            else:
                                for rg in ready_games:
                                    self._major_ring.append(rg)
                                    self._major_fresh_queue.append(rg)
                                self._major_fresh = len(self._major_fresh_queue)
                                self._major_cond.notify_all()
                    elif len(self._major_fresh_queue) >= major_fresh_cap:
                        shed_major = True
                    else:
                        self._major_ring.append(ep.major_game)
                        self._major_fresh_queue.append(ep.major_game)
                        self._major_fresh = len(self._major_fresh_queue)
                        self._major_cond.notify_all()
                else:
                    self._major_dropped_lag += 1
                self._flush_timed_out_fork_groups_locked(now_fg)
            if completed_fg_stats is not None:
                self._record_fork_group_stats(*completed_fg_stats)
            if shed_major:
                with self._global_lock:
                    self._dropped_backpressure += 1

        if ep.cs_stream is not None:
            cur_cs = self.pools["citystate"].get_latest_version()
            lag_cs = cur_cs - ep.cs_stream.policy_version
            with self._cs_cond:
                if ep.cs_stream.policy_version >= 0 and lag_cs <= self.max_policy_lag:
                    self._cs_ring.append(ep.cs_stream)
                    self._cs_fresh_queue.append(ep.cs_stream)
                    self._cs_fresh = len(self._cs_fresh_queue)
                    self._cs_cond.notify_all()
                else:
                    self._cs_dropped_lag += 1

        if ep.barb_stream is not None:
            cur_b = self.pools["barbarian"].get_latest_version()
            lag_b = cur_b - ep.barb_stream.policy_version
            with self._barb_cond:
                if ep.barb_stream.policy_version >= 0 and lag_b <= self.max_policy_lag:
                    self._barb_ring.append(ep.barb_stream)
                    self._barb_fresh_queue.append(ep.barb_stream)
                    self._barb_fresh = len(self._barb_fresh_queue)
                    self._barb_cond.notify_all()
                else:
                    self._barb_dropped_lag += 1

        if self.enable_all5 and ep.tact_stream is not None:
            cur_t = self.pools["tactical"].get_latest_version()
            lag_t = cur_t - ep.tact_stream.policy_version
            with self._tact_cond:
                if ep.tact_stream.policy_version >= 0 and lag_t <= self.max_policy_lag:
                    self._tact_ring.append(ep.tact_stream)
                    self._tact_fresh += 1
                    self._tact_cond.notify_all()
                else:
                    self._tact_dropped_lag += 1

        if self.enable_all5 and ep.diplo_stream is not None:
            cur_d = self.pools["diplo"].get_latest_version()
            lag_d = cur_d - ep.diplo_stream.policy_version
            with self._diplo_cond:
                if ep.diplo_stream.policy_version >= 0 and lag_d <= self.max_policy_lag:
                    self._diplo_ring.append(ep.diplo_stream)
                    self._diplo_fresh += 1
                    self._diplo_cond.notify_all()
                else:
                    self._diplo_dropped_lag += 1

        if self.enable_civics and ep.civics_stream is not None:
            cur_cv = self.pools["civics"].get_latest_version()
            lag_cv = cur_cv - ep.civics_stream.policy_version
            with self._civics_cond:
                if ep.civics_stream.policy_version >= 0 and lag_cv <= self.max_policy_lag:
                    self._civics_ring.append(ep.civics_stream)
                    self._civics_fresh += 1
                    self._civics_cond.notify_all()
                else:
                    self._civics_dropped_lag += 1

        if self.enable_econ and ep.econ_stream is not None:
            cur_ec = self.pools["econ"].get_latest_version()
            lag_ec = cur_ec - ep.econ_stream.policy_version
            with self._econ_cond:
                if ep.econ_stream.policy_version >= 0 and lag_ec <= self.max_policy_lag:
                    self._econ_ring.append(ep.econ_stream)
                    self._econ_fresh += 1
                    self._econ_cond.notify_all()
                else:
                    self._econ_dropped_lag += 1

    # -- Major Learner Loop (cuda:0) ----------------------------------------
    def _assemble_major_tensors(self, games: Sequence[ParsedGame]) -> Dict[str, Any]:
        batches = [g.traj for g in games]
        n_games = len(batches)
        game_lens = np.array([len(b) for b in batches], dtype=np.int64)
        total_raw = int(game_lens.sum())
        if total_raw == 0:
            dev = self.major_device
            return {
                "hook_id": torch.empty(0, dtype=torch.int64, device=dev),
                "traj_groups": [],
                "traj_turn_slots": [],
                "full_plan_group": None,
            }

        # Filter & cap on lightweight 1D arrays FIRST so heavy arrays (cands, s, base_scores, z, m)
        # are sliced & concatenated ONCE on only the final <= max_major_steps kept rows (~16x less RAM).
        hook_raw = np.concatenate([b.hook_id for b in batches])
        chosen_raw = np.concatenate([b.chosen_idx for b in batches])
        pid_raw = np.concatenate([b.player_id for b in batches]).astype(np.int64, copy=False)
        turn_raw = np.concatenate([b.turn for b in batches]).astype(np.int64, copy=False)
        game_idx_raw = np.repeat(np.arange(n_games, dtype=np.int64), game_lens)
        keep_idx = np.arange(total_raw, dtype=np.int64)

        # Extract per-(game, player, turn) first raw row index BEFORE dropping any H4/H6 rows
        # so plan_gru ticks on 100% of turns (100% bit-exact with C++ UpdatePlanMemory!).
        gpt_key_raw = (game_idx_raw << 24) | ((pid_raw & 0xFF) << 16) | (turn_raw & 0xFFFF)
        _, first_raw_idx = np.unique(gpt_key_raw, return_index=True)
        first_raw_idx_sorted = np.sort(first_raw_idx)

        # Lazy per-game r3_default cache helper (works on ParsedMajorTraj & legacy TrajBatchV2)
        def _get_r3_def(b_obj: Any) -> Optional[np.ndarray]:
            fn = getattr(b_obj, "get_r3_default", None)
            if callable(fn):
                return fn()
            cached = getattr(b_obj, "_r3_default_cache", None)
            if cached is not None:
                return cached
            if getattr(b_obj, "base_scores", None) is not None and getattr(b_obj, "cand_mask", None) is not None:
                arr = np.argmax(np.where(b_obj.cand_mask, b_obj.base_scores, -1e9), axis=1).astype(np.uint8)
                try:
                    setattr(b_obj, "_r3_default_cache", arr)
                except Exception:
                    pass
                return arr
            return None

        # 1. Filter H4 no-op Peace->Peace flutter (chosen==0 & r3_default==0) to <= 20% of H4
        h4_mask = hook_raw == 4
        if np.any(h4_mask):
            h4_idx = np.flatnonzero(h4_mask)
            h4_r3_parts: List[np.ndarray] = []
            for b in batches:
                m4 = b.hook_id == 4
                if np.any(m4):
                    r3_b = _get_r3_def(b)
                    if r3_b is not None:
                        h4_r3_parts.append(r3_b[m4])
            h4_r3_def = np.concatenate(h4_r3_parts) if h4_r3_parts else np.empty(0, dtype=np.uint8)
            h4_noop_local = (chosen_raw[h4_idx] == 0) & (h4_r3_def == 0)
            h4_noop_idx = h4_idx[h4_noop_local]
            h4_active_idx = h4_idx[~h4_noop_local]
            n_active = int(h4_active_idx.shape[0])
            max_noop = max(1, n_active // 4) if n_active > 0 else max(1, int(0.20 * h4_idx.shape[0]))
            if h4_noop_idx.shape[0] > max_noop:
                stride = np.linspace(0, h4_noop_idx.shape[0] - 1, num=max_noop, dtype=np.int64)
                keep_idx = np.sort(np.concatenate([np.flatnonzero(~h4_mask), h4_active_idx, h4_noop_idx[stride]]))

        # 2. Wave 8 H6 Cap: Keep 100% of H6 override rows (chosen != r3_default),
        #    stride non-override H6 down to <= h6_max_ratio * n_other (default 0.15).
        hook_cur = hook_raw[keep_idx]
        other_mask = hook_cur != 6
        n_other = int(other_mask.sum())
        h6_local = np.flatnonzero(hook_cur == 6)
        if n_other > 0 and h6_local.shape[0] > 0:
            h6_r3_parts: List[np.ndarray] = []
            h6_has_scores = True
            for b in batches:
                m6 = b.hook_id == 6
                if np.any(m6):
                    r3_b = _get_r3_def(b)
                    if r3_b is not None:
                        h6_r3_parts.append(r3_b[m6])
                    else:
                        h6_has_scores = False
                        break
            max_h6_non_ov = int(math.floor(self.h6_max_ratio * float(n_other)))
            if h6_has_scores and h6_r3_parts:
                h6_all_idx = np.flatnonzero(hook_raw == 6)
                h6_r3_def = np.concatenate(h6_r3_parts)
                is_h6_ov_raw = np.zeros(total_raw, dtype=bool)
                is_h6_ov_raw[h6_all_idx] = chosen_raw[h6_all_idx] != h6_r3_def
                h6_global = keep_idx[h6_local]
                h6_ov_local = h6_local[is_h6_ov_raw[h6_global]]
                h6_non_ov_local = h6_local[~is_h6_ov_raw[h6_global]]
                if h6_non_ov_local.shape[0] > max_h6_non_ov:
                    if max_h6_non_ov > 0:
                        stride = np.linspace(0, h6_non_ov_local.shape[0] - 1, num=max_h6_non_ov, dtype=np.int64)
                        h6_non_ov_kept = h6_non_ov_local[stride]
                    else:
                        h6_non_ov_kept = np.empty(0, dtype=np.int64)
                    sub_keep = np.sort(np.concatenate([np.flatnonzero(other_mask), h6_ov_local, h6_non_ov_kept]))
                    keep_idx = keep_idx[sub_keep]
            else:
                if h6_local.shape[0] > max_h6_non_ov:
                    if max_h6_non_ov > 0:
                        stride = np.linspace(0, h6_local.shape[0] - 1, num=max_h6_non_ov, dtype=np.int64)
                        h6_kept = h6_local[stride]
                    else:
                        h6_kept = np.empty(0, dtype=np.int64)
                    sub_keep = np.sort(np.concatenate([np.flatnonzero(other_mask), h6_kept]))
                    keep_idx = keep_idx[sub_keep]

        # 2.5. Bit-exact plan_gru preservation: retain 1 anchor_only row (w_pi=0, w_v=0) for every
        #      (game, player, turn) whose first raw row was dropped by H4/H6 filtering!
        is_anchor_raw = np.zeros(total_raw, dtype=bool)
        if first_raw_idx_sorted.size > 0:
            missing_first = ~np.isin(first_raw_idx_sorted, keep_idx, assume_unique=True)
            anchor_raw_idx = first_raw_idx_sorted[missing_first]
            if anchor_raw_idx.size > 0:
                is_anchor_raw[anchor_raw_idx] = True
                keep_idx = np.sort(np.concatenate([keep_idx, anchor_raw_idx]))

        # 3. Cap total steps to <= max_major_steps (default 250K), prioritizing hard_scenario games first
        #    so scarce hard curriculum isn't truncated away before older fair replay games.
        max_steps = int(getattr(self.args, "max_major_steps", 250000))
        if max_steps > 0 and keep_idx.shape[0] > max_steps:
            g_cur = game_idx_raw[keep_idx]
            g_counts = np.bincount(g_cur, minlength=n_games)
            total = 0
            keep_g_mask = np.zeros(n_games, dtype=bool)
            any_kept = False
            # Group save_fork_grpo branches atomically so a K-branch CRN group is never split by max_steps!
            fg_members: Dict[str, List[int]] = {}
            for gi in range(n_games):
                gid_i = getattr(games[gi], "fork_group_id", None)
                if gid_i:
                    fg_members.setdefault(str(gid_i), []).append(gi)
            visited_gi: set = set()
            hard_units: List[List[int]] = []
            other_units: List[List[int]] = []
            for gi in range(n_games - 1, -1, -1):
                if gi in visited_gi:
                    continue
                gid_i = getattr(games[gi], "fork_group_id", None)
                if gid_i and str(gid_i) in fg_members:
                    unit = fg_members[str(gid_i)]
                    visited_gi.update(unit)
                    hard_units.append(unit)
                else:
                    visited_gi.add(gi)
                    g_bkt = getattr(games[gi], "match_type", None) or getattr(games[gi], "bucket", "latest_coev")
                    if g_bkt in ("hard_scenario", "boss_raid"):
                        hard_units.append([gi])
                    else:
                        other_units.append([gi])
            for unit in hard_units + other_units:
                cnt = sum(int(g_counts[u_gi]) for u_gi in unit)
                if cnt == 0:
                    continue
                if any_kept and total + cnt > max_steps:
                    continue
                for u_gi in unit:
                    keep_g_mask[u_gi] = True
                any_kept = True
                total += cnt
            keep_idx = keep_idx[keep_g_mask[g_cur]]
            if keep_idx.shape[0] > max_steps:
                stride = np.linspace(0, keep_idx.shape[0] - 1, num=max_steps, dtype=np.int64)
                keep_idx = keep_idx[stride]

        anchor_only_np = is_anchor_raw[keep_idx]

        # Slice each kept game ONCE and concatenate directly into final <= max_major_steps arrays
        game_offsets = np.zeros(n_games + 1, dtype=np.int64)
        np.cumsum(game_lens, out=game_offsets[1:])
        keep_g_ids = game_idx_raw[keep_idx]
        keep_local = keep_idx - game_offsets[keep_g_ids]
        # `keep_idx` is strictly increasing, so rows per game are contiguous slices of `keep_local`
        g_pos_bounds = np.searchsorted(keep_g_ids, np.arange(n_games + 1, dtype=np.int64))
        kept_slices: List[Tuple[int, np.ndarray]] = [
            (gi, keep_local[int(g_pos_bounds[gi]) : int(g_pos_bounds[gi + 1])])
            for gi in range(n_games)
            if g_pos_bounds[gi] < g_pos_bounds[gi + 1]
        ]

        hook_np = hook_raw[keep_idx]
        chosen_np = chosen_raw[keep_idx]
        game_idx_np = keep_g_ids
        civ_np = np.concatenate([batches[gi].civ_id[sl] for gi, sl in kept_slices])
        turn_np = np.concatenate([batches[gi].turn[sl] for gi, sl in kept_slices]).astype(np.int64, copy=False)
        pid_np = np.concatenate([batches[gi].player_id[sl] for gi, sl in kept_slices]).astype(np.int64, copy=False)
        temp_np = np.maximum(np.concatenate([batches[gi].temp[sl] for gi, sl in kept_slices]), 1e-4)
        behav_lp_np = np.concatenate([batches[gi].log_prob[sl] for gi, sl in kept_slices])
        z_np = np.concatenate([batches[gi].z[sl] for gi, sl in kept_slices], axis=0)
        s_np = np.concatenate([batches[gi].s[sl] for gi, sl in kept_slices], axis=0)
        # Expand ragged (flat_base/flat_cands/cand_offsets) OR copy legacy padded arrays
        # into ONE contiguous pre-zeroed output buffer on kept rows only (bit-exact!).
        n_kept = int(keep_idx.shape[0])
        base_np = np.zeros((n_kept, MAJOR_MAX_CANDS), dtype=np.float32)
        cands_np = np.zeros((n_kept, MAJOR_MAX_CANDS, MAJOR_D_C), dtype=np.float32)
        mask_np = np.zeros((n_kept, MAJOR_MAX_CANDS), dtype=bool)
        cursor = 0
        for gi, sl in kept_slices:
            m_g = int(sl.shape[0])
            b_g = batches[gi]
            if getattr(b_g, "is_ragged", False):
                expand_ragged_into(
                    b_g,
                    sl,
                    base_np[cursor : cursor + m_g],
                    cands_np[cursor : cursor + m_g],
                    mask_np[cursor : cursor + m_g],
                )
            else:
                base_np[cursor : cursor + m_g] = b_g.base_scores[sl]
                cands_np[cursor : cursor + m_g] = b_g.cands[sl]
                mask_np[cursor : cursor + m_g] = b_g.cand_mask[sl]
            cursor += m_g
        r_win_np = np.concatenate([games[gi].r_win[sl] for gi, sl in kept_slices])
        r_shape_np = np.concatenate([games[gi].r_shape[sl] for gi, sl in kept_slices])
        term_r_win_np = np.concatenate(
            [
                (games[gi].terminal_r_win if games[gi].terminal_r_win is not None else games[gi].r_win)[sl]
                for gi, sl in kept_slices
            ]
        )
        bucket_id_np = np.concatenate(
            [
                np.full(
                    sl.shape[0],
                    _BUCKET_TO_ID.get(
                        getattr(games[gi], "match_type", None) or getattr(games[gi], "bucket", "latest_coev"),
                        0,
                    ),
                    dtype=np.int64,
                )
                for gi, sl in kept_slices
            ]
        )
        is_asym_np = np.concatenate(
            [
                np.full(
                    sl.shape[0],
                    _is_game_asymmetric(games[gi]),
                    dtype=bool,
                )
                for gi, sl in kept_slices
            ]
        ) if kept_slices else np.zeros(0, dtype=bool)
        is_save_fork_np = (bucket_id_np == _BUCKET_TO_ID["save_fork_grpo"]) if n_kept > 0 else np.zeros(0, dtype=bool)
        fg_id_to_idx: Dict[str, int] = {}
        fg_is_true_victory: Dict[int, bool] = {}
        game_fg_idx: List[int] = []
        game_root_ids: List[Optional[str]] = [getattr(g, "root_id", None) for g in games]
        game_max_turn_np = np.array([int(getattr(g, "max_turn", 0) or 0) for g in games], dtype=np.int64)
        for g in games:
            gid_g = getattr(g, "fork_group_id", None)
            if gid_g:
                gid_s = str(gid_g)
                if gid_s not in fg_id_to_idx:
                    fg_id_to_idx[gid_s] = len(fg_id_to_idx)
                fgi = fg_id_to_idx[gid_s]
                game_fg_idx.append(fgi)
                if bool(getattr(g, "true_victory_rollout", False)) or bool(getattr(g, "true_victory", False)):
                    fg_is_true_victory[fgi] = True
            else:
                game_fg_idx.append(-1)
        num_cands_np = mask_np.sum(axis=-1).astype(np.int32, copy=False) if n_kept > 0 else np.zeros(0, dtype=np.int32)
        fork_group_idx_np = np.concatenate(
            [
                np.full(sl.shape[0], game_fg_idx[gi], dtype=np.int64)
                for gi, sl in kept_slices
            ]
        ) if kept_slices else np.zeros(0, dtype=np.int64)
        if n_kept > 0:
            gpt_key_kept = (game_idx_np << 24) | ((pid_np & 0xFF) << 16) | (turn_np & 0xFFFF)
            _, inv_gpt, gpt_counts = np.unique(gpt_key_kept, return_inverse=True, return_counts=True)
            w_aux_np = (1.0 / gpt_counts[inv_gpt].astype(np.float64)).astype(np.float32)
            w_aux_np /= max(float(w_aux_np.mean()), 1e-8)
        else:
            w_aux_np = np.zeros(0, dtype=np.float32)
        scenario_ctx_np = np.concatenate(
            [
                np.broadcast_to(
                    (
                        getattr(games[gi], "scenario_ctx", None)
                        if getattr(games[gi], "scenario_ctx", None) is not None
                        else _build_scenario_ctx(
                            getattr(games[gi], "bucket", "latest_coev"),
                            "",
                            int(getattr(games[gi], "max_turn", 150) or 150),
                        )
                    ).reshape(1, D_SCENARIO_CTX),
                    (sl.shape[0], D_SCENARIO_CTX),
                ).copy()
                for gi, sl in kept_slices
            ],
            axis=0,
        ) if kept_slices else np.zeros((0, D_SCENARIO_CTX), dtype=np.float32)

        need_aux = (self.arch == "v3" and self.aux_coef > 0.0)
        if need_aux:
            aux_h_targets_np = np.concatenate(
                [
                    (
                        getattr(games[gi], "aux_horizon_targets", None)[sl]
                        if getattr(games[gi], "aux_horizon_targets", None) is not None
                        else np.zeros((sl.shape[0], 3), dtype=np.float32)
                    )
                    for gi, sl in kept_slices
                ],
                axis=0,
            ) if kept_slices else np.zeros((0, 3), dtype=np.float32)
            aux_h_mask_np = np.concatenate(
                [
                    (
                        getattr(games[gi], "aux_horizon_mask", None)[sl]
                        if getattr(games[gi], "aux_horizon_mask", None) is not None
                        else np.zeros((sl.shape[0], 3), dtype=np.float32)
                    )
                    for gi, sl in kept_slices
                ],
                axis=0,
            ) if kept_slices else np.zeros((0, 3), dtype=np.float32)
            aux_d_targets_np = np.concatenate(
                [
                    (
                        getattr(games[gi], "aux_next_delta", None)[sl]
                        if getattr(games[gi], "aux_next_delta", None) is not None
                        else np.zeros((sl.shape[0], V3_D_S_EMPIRE), dtype=np.float32)
                    )
                    for gi, sl in kept_slices
                ],
                axis=0,
            ) if kept_slices else np.zeros((0, V3_D_S_EMPIRE), dtype=np.float32)
            aux_d_mask_np = np.concatenate(
                [
                    (
                        getattr(games[gi], "aux_next_delta_mask", None)[sl]
                        if getattr(games[gi], "aux_next_delta_mask", None) is not None
                        else np.zeros((sl.shape[0],), dtype=np.float32)
                    )
                    for gi, sl in kept_slices
                ],
                axis=0,
            ) if kept_slices else np.zeros((0,), dtype=np.float32)
        else:
            aux_h_targets_np = aux_h_mask_np = aux_d_targets_np = aux_d_mask_np = None

        # Build chronologically ordered per-(game, player) trajectory index groups in O(N log N)
        # using a single packed uint64 stable mergesort (exact match to 3-key lexsort, ~3x faster).
        traj_groups: List[Tuple[int, int, np.ndarray]] = []
        traj_turn_slots: List[Tuple[np.ndarray, np.ndarray]] = []
        n_total = int(hook_np.shape[0])
        if n_total > 0:
            sort_key = (
                (game_idx_np.astype(np.uint64) << np.uint64(24))
                | ((pid_np.astype(np.uint64) & np.uint64(0xFF)) << np.uint64(16))
                | (turn_np.astype(np.uint64) & np.uint64(0xFFFF))
            )
            order = np.argsort(sort_key, kind="mergesort")
            g_sorted = game_idx_np[order]
            p_sorted = pid_np[order]
            change = np.empty(n_total, dtype=bool)
            change[0] = True
            if n_total > 1:
                change[1:] = (g_sorted[1:] != g_sorted[:-1]) | (p_sorted[1:] != p_sorted[:-1])
            starts = np.flatnonzero(change)
            ends = np.empty_like(starts)
            ends[:-1] = starts[1:]
            ends[-1] = n_total
            for st_i, en_i in zip(starts.tolist(), ends.tolist()):
                pidx = order[st_i:en_i]
                traj_groups.append((int(g_sorted[st_i]), int(p_sorted[st_i]), pidx))
                traj_turn_slots.append(precompute_traj_turn_slots(turn_np, pidx))

        dev = self.major_device
        full_plan_group = build_plan_memory_group(
            turn_np,
            [g[2] for g in traj_groups],
            num_steps=n_total,
            device=dev,
            precomputed_slots=traj_turn_slots,
        )
        out_dict: Dict[str, Any] = {
            "hook_id": _to_dev_pinned(torch.from_numpy(hook_np), dev),
            "hook_np": hook_np,
            "civ_id": _to_dev_pinned(torch.from_numpy(civ_np), dev),
            "turn_np": turn_np,
            "turn_t": _to_dev_pinned(torch.from_numpy(turn_np), dev),
            "anchor_only": _to_dev_pinned(torch.from_numpy(anchor_only_np), dev),
            "anchor_only_np": anchor_only_np,
            "w_aux": _to_dev_pinned(torch.from_numpy(w_aux_np), dev),
            "is_asym": _to_dev_pinned(torch.from_numpy(is_asym_np), dev),
            "is_asym_np": is_asym_np,
            "is_save_fork": _to_dev_pinned(torch.from_numpy(is_save_fork_np), dev),
            "is_save_fork_np": is_save_fork_np,
            "fork_group_idx_np": fork_group_idx_np,
            "fg_is_true_victory": fg_is_true_victory,
            "game_root_ids": game_root_ids,
            "num_cands_np": num_cands_np,
            "game_idx_np": game_idx_np,
            "pid_np": pid_np,
            "game_max_turn_np": game_max_turn_np,
            "chosen_idx": _to_dev_pinned(torch.from_numpy(chosen_np), dev),
            "temp": _to_dev_pinned(torch.from_numpy(temp_np), dev),
            "behav_log_prob": _to_dev_pinned(torch.from_numpy(behav_lp_np), dev),
            "z": _to_dev_pinned(torch.from_numpy(z_np), dev),
            "s": _to_dev_pinned(torch.from_numpy(s_np), dev),
            "base_scores": _to_dev_pinned(torch.from_numpy(base_np), dev),
            "cands": _to_dev_pinned(torch.from_numpy(cands_np), dev),
            "cand_mask": _to_dev_pinned(torch.from_numpy(mask_np), dev),
            "r_win": _to_dev_pinned(torch.from_numpy(r_win_np), dev),
            "r_shape": _to_dev_pinned(torch.from_numpy(r_shape_np), dev),
            "r_win_np": r_win_np,
            "r_shape_np": r_shape_np,
            "terminal_r_win": _to_dev_pinned(torch.from_numpy(term_r_win_np), dev),
            "term_r_win_np": term_r_win_np,
            "bucket_id": _to_dev_pinned(torch.from_numpy(bucket_id_np), dev),
            "bucket_id_np": bucket_id_np,
            "scenario_ctx": _to_dev_pinned(torch.from_numpy(scenario_ctx_np), dev),
            "aux_horizon_targets": _to_dev_pinned(torch.from_numpy(aux_h_targets_np), dev) if aux_h_targets_np is not None else None,
            "aux_horizon_mask": _to_dev_pinned(torch.from_numpy(aux_h_mask_np), dev) if aux_h_mask_np is not None else None,
            "aux_next_delta": _to_dev_pinned(torch.from_numpy(aux_d_targets_np), dev) if aux_d_targets_np is not None else None,
            "aux_next_delta_mask": _to_dev_pinned(torch.from_numpy(aux_d_mask_np), dev) if aux_d_mask_np is not None else None,
            "traj_groups": traj_groups,
            "traj_turn_slots": traj_turn_slots,
            "full_plan_group": full_plan_group,
        }
        return out_dict

    def _run_major_update(self, batch_games: Sequence[ParsedGame], all_ring: Sequence[ParsedGame]) -> None:
        with self._major_gpu_lock:
            upds = self._run_major_update_gpu(batch_games, all_ring)
        gc.collect(0)
        if not self._stop_event.is_set() and upds > 0 and int(self.args.save_every) > 0 and upds % int(self.args.save_every) == 0:
            self.save_checkpoint(async_write=True)

    def _run_major_update_gpu(self, batch_games: Sequence[ParsedGame], all_ring: Sequence[ParsedGame]) -> int:
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            return self._run_major_update_gpu_body(batch_games, all_ring)
        finally:
            if gc_was_enabled:
                gc.enable()

    def _run_major_update_gpu_body(self, batch_games: Sequence[ParsedGame], all_ring: Sequence[ParsedGame]) -> int:
        t_start = time.perf_counter()
        data = self._assemble_major_tensors(batch_games)
        t_asm = time.perf_counter()
        n = int(data["hook_id"].shape[0])
        if n == 0:
            return 0
        dev = self.major_device
        active_mask = ~data["anchor_only"]
        active_idx_np = np.flatnonzero(~data["anchor_only_np"])
        if active_idx_np.size == 0:
            return 0
        active_idx = _to_dev_pinned(torch.from_numpy(active_idx_np), dev)

        bs = max(1, int(self.args.batch_size))
        eval_bs = min(max(bs, 8192), 32768)
        clip_rho = float(self.args.clip_rho)
        clip_eps = float(self.args.clip_eps)
        vf_coef = float(self.args.vf_coef)
        vf_clip = float(self.args.vf_clip)
        ent_coef = float(self.args.ent_coef)
        kl_fixed_coef = float(self.kl_fixed_coef)
        kl_ema_coef = float(self.kl_ema_coef)
        upgo_coef = float(self.upgo_coef)
        use_spo = bool(self.use_spo)
        use_cispo = bool(self.use_cispo)
        parseval_coef = float(self.parseval_coef)
        target_kl = float(self.args.target_kl)
        traj_groups: List[Tuple[int, int, np.ndarray]] = data["traj_groups"]
        traj_turn_slots: List[Tuple[np.ndarray, np.ndarray]] = data["traj_turn_slots"]
        full_plan_group: Optional[PlanMemoryGroup] = data["full_plan_group"]

        with self._metrics_lock:
            upd_idx = int(self._role_metrics["major"]["updates"])
        prog = self._compute_progress(upd_idx)
        # Cosine LR decay (lr -> 0.15 * lr over total_updates / prog) for both major actor and critic optimizers
        lr_scale = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * max(0.0, min(1.0, prog))))
        for pg, base_lr in zip(self.major_actor_optimizer.param_groups, self._major_actor_base_lrs):
            pg["lr"] = base_lr * lr_scale
        for pg, base_lr in zip(self.major_critic_optimizer.param_groups, self._major_critic_base_lrs):
            pg["lr"] = base_lr * lr_scale
        alpha_start = float(self.args.alpha_start)
        alpha_end = float(self.args.alpha_end)
        base_alpha = float(alpha_end + (alpha_start - alpha_end) * 0.5 * (1.0 + math.cos(math.pi * prog)))
        alpha_boost = min(0.04, max(0.0, float(getattr(self, "_adaptive_alpha_boost", 0.0))))
        min_alpha = float(getattr(self.args, "min_alpha", 0.15))
        max_alpha = float(getattr(self.args, "max_alpha", 0.55))
        alpha = min(max_alpha, max(min_alpha, base_alpha + alpha_boost))
        moda_q = float(
            float(self.args.moda_quantile_start)
            + prog * (float(self.args.moda_quantile_end) - float(self.args.moda_quantile_start))
        )

        raw_major = self._major_raw_model
        use_v3_scen = (self.arch == "v3")
        use_aux = (self.arch == "v3" and self.aux_coef > 0.0)
        use_regime = getattr(raw_major, "regime_head", None) is not None
        is_asym_t = data["is_asym"]
        has_asym = bool(np.any(data["is_asym_np"]))
        need_cvar = bool(raw_major.use_hl_gauss and self.asym_cvar_weight > 0.0 and has_asym)
        hook_np: np.ndarray = data["hook_np"]
        raw_major.eval()
        old_v_win = torch.empty(n, dtype=torch.float32, device=dev)
        old_v_win_risk: Optional[torch.Tensor] = torch.empty(n, dtype=torch.float32, device=dev) if need_cvar else None
        old_v_shape = torch.empty(n, dtype=torch.float32, device=dev)
        start_lp = torch.empty(n, dtype=torch.float32, device=dev)
        old_ent_norm = torch.empty(n, dtype=torch.float32, device=dev)
        k_valid_all = torch.empty(n, dtype=torch.int64, device=dev)
        k_max = int(data["base_scores"].shape[1])
        need_anc_fixed = bool(self.major_anchor is not None and kl_fixed_coef > 0.0)
        need_anc_ema = bool(self.major_ema_anchor is not None and kl_ema_coef > 0.0)
        anc_fixed_lp_all: Optional[torch.Tensor] = (
            torch.empty((n, k_max), dtype=torch.float32, device=dev) if need_anc_fixed else None
        )
        anc_ema_lp_all: Optional[torch.Tensor] = (
            torch.empty((n, k_max), dtype=torch.float32, device=dev) if need_anc_ema else None
        )
        anc_dev = self.major_anchor_device
        offload_anchors = bool((need_anc_fixed or need_anc_ema) and anc_dev != dev)
        anc_thread: Optional[threading.Thread] = None
        anc_err: List[BaseException] = []

        if offload_anchors:
            # Synchronize pinned H2D writes on `dev` before reading `data` from `anc_dev` in worker thread
            ready_ev = torch.cuda.Event() if dev.type == "cuda" else None
            if ready_ev is not None:
                ready_ev.record(torch.cuda.current_stream(dev))

            def _run_anchors_on_minor_gpu() -> None:
                try:
                    with self._minor_gpu_lock, torch.no_grad():
                        if ready_ev is not None and anc_dev.type == "cuda":
                            torch.cuda.current_stream(anc_dev).wait_event(ready_ev)
                        s_a = data["s"].to(anc_dev, non_blocking=True)
                        z_a = data["z"].to(anc_dev, non_blocking=True)
                        civ_a = data["civ_id"].to(anc_dev, non_blocking=True)
                        hook_a = data["hook_id"].to(anc_dev, non_blocking=True)
                        base_a = data["base_scores"].to(anc_dev, non_blocking=True)
                        cands_a = data["cands"].to(anc_dev, non_blocking=True)
                        mask_a = data["cand_mask"].to(anc_dev, non_blocking=True)
                        pg_a = (
                            full_plan_group.to(anc_dev, non_blocking=True)
                            if full_plan_group is not None
                            else None
                        )
                        with torch.amp.autocast(device_type=anc_dev.type, enabled=False):
                            m_af = (
                                self.major_anchor.unroll_plan_memory(s_a, z_a, civ_a, plan_group=pg_a)
                                if need_anc_fixed and self.major_anchor is not None
                                else None
                            )
                            m_ae = (
                                self.major_ema_anchor.unroll_plan_memory(s_a, z_a, civ_a, plan_group=pg_a)
                                if need_anc_ema and self.major_ema_anchor is not None
                                else None
                            )
                        amp_ctx_anc = (
                            torch.amp.autocast(device_type=anc_dev.type, dtype=self.amp_dtype_major)
                            if (self.use_amp_major and anc_dev.type == "cuda")
                            else contextlib.nullcontext()
                        )
                        for st_a in range(0, n, eval_bs):
                            en_a = min(st_a + eval_bs, n)
                            anc_kw_a: Dict[str, Any] = {"sparse_hooks": True}
                            if use_v3_scen:
                                anc_kw_a["hook_dispatch"] = build_hook_dispatch(
                                    hook_np[st_a:en_a], raw_major.num_hooks, device=anc_dev
                                )
                                anc_kw_a["compute_value"] = False
                            mask_sl_a = mask_a[st_a:en_a]
                            with amp_ctx_anc:
                                al = (
                                    self.major_anchor(
                                        hook_a[st_a:en_a], civ_a[st_a:en_a], z_a[st_a:en_a],
                                        m_af[st_a:en_a], s_a[st_a:en_a], base_a[st_a:en_a],
                                        cands_a[st_a:en_a], mask_sl_a,
                                        **anc_kw_a,
                                    )[0]
                                    if (m_af is not None and self.major_anchor is not None)
                                    else None
                                )
                                el = (
                                    self.major_ema_anchor(
                                        hook_a[st_a:en_a], civ_a[st_a:en_a], z_a[st_a:en_a],
                                        m_ae[st_a:en_a], s_a[st_a:en_a], base_a[st_a:en_a],
                                        cands_a[st_a:en_a], mask_sl_a,
                                        **anc_kw_a,
                                    )[0]
                                    if (m_ae is not None and self.major_ema_anchor is not None)
                                    else None
                                )
                            with torch.amp.autocast(device_type=anc_dev.type, enabled=False):
                                if al is not None and anc_fixed_lp_all is not None:
                                    lp_f_a = F.log_softmax(al.float().masked_fill(~mask_sl_a, -1e9), dim=-1)
                                    anc_fixed_lp_all[st_a:en_a].copy_(lp_f_a, non_blocking=True)
                                if el is not None and anc_ema_lp_all is not None:
                                    lp_e_a = F.log_softmax(el.float().masked_fill(~mask_sl_a, -1e9), dim=-1)
                                    anc_ema_lp_all[st_a:en_a].copy_(lp_e_a, non_blocking=True)
                        if anc_dev.type == "cuda":
                            torch.cuda.current_stream(anc_dev).synchronize()
                except BaseException as exc:
                    anc_err.append(exc)

            anc_thread = threading.Thread(target=_run_anchors_on_minor_gpu, name="coev_major_anc_eval", daemon=True)
            anc_thread.start()

        with torch.no_grad():
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                m_eval = raw_major.unroll_plan_memory(
                    data["s"], data["z"], data["civ_id"], plan_group=full_plan_group
                )
                # Wave 6: unroll each frozen anchor using its OWN plan_gru (fixes plan_gru basis mismatch!)
                m_anc_fixed = (
                    self.major_anchor.unroll_plan_memory(
                        data["s"], data["z"], data["civ_id"], plan_group=full_plan_group
                    )
                    if (not offload_anchors and anc_fixed_lp_all is not None and self.major_anchor is not None)
                    else None
                )
                m_anc_ema = (
                    self.major_ema_anchor.unroll_plan_memory(
                        data["s"], data["z"], data["civ_id"], plan_group=full_plan_group
                    )
                    if (not offload_anchors and anc_ema_lp_all is not None and self.major_ema_anchor is not None)
                    else None
                )
            for st in range(0, n, eval_bs):
                en = min(st + eval_bs, n)
                eval_kw: Dict[str, Any] = {"sparse_hooks": True}
                anc_kw: Dict[str, Any] = {"sparse_hooks": True}
                eval_use_eager = bool(self.torch_compile and dev.type == "cuda")
                eval_model = raw_major if eval_use_eager else self.major_model
                if use_v3_scen:
                    chunk_dispatch = (
                        build_hook_dispatch(hook_np[st:en], raw_major.num_hooks, device=dev)
                        if (eval_use_eager or not self.torch_compile or not offload_anchors)
                        else None
                    )
                    eval_kw["scenario_ctx"] = data["scenario_ctx"][st:en]
                    if (eval_use_eager or not self.torch_compile) and chunk_dispatch is not None:
                        eval_kw["hook_dispatch"] = chunk_dispatch
                    if chunk_dispatch is not None:
                        anc_kw["hook_dispatch"] = chunk_dispatch
                    anc_kw["compute_value"] = False
                if need_cvar:
                    eval_kw["return_value_logits"] = True
                temp_sl = data["temp"][st:en].unsqueeze(-1)
                mask_sl = data["cand_mask"][st:en]
                amp_ctx_eval = (
                    torch.amp.autocast(device_type=dev.type, dtype=self.amp_dtype_major)
                    if self.use_amp_major
                    else contextlib.nullcontext()
                )
                with amp_ctx_eval:
                    try:
                        eval_out = eval_model(
                            data["hook_id"][st:en], data["civ_id"][st:en], data["z"][st:en],
                            m_eval[st:en], data["s"][st:en], data["base_scores"][st:en],
                            data["cands"][st:en], mask_sl,
                            **eval_kw,
                        )
                    except Exception as exc:
                        if eval_model is not raw_major:
                            _log(f"[major] warning: torch.compile eval failed ({type(exc).__name__}: {exc}); falling back to eager")
                            self.major_model = raw_major
                            self.torch_compile = False
                            eval_out = raw_major(
                                data["hook_id"][st:en], data["civ_id"][st:en], data["z"][st:en],
                                m_eval[st:en], data["s"][st:en], data["base_scores"][st:en],
                                data["cands"][st:en], mask_sl,
                                **eval_kw,
                            )
                        else:
                            raise
                    if need_cvar:
                        logits, vw, vs, vw_l_eval, _ = eval_out
                    else:
                        logits, vw, vs = eval_out
                        vw_l_eval = None
                    anc_l = (
                        self.major_anchor(
                            data["hook_id"][st:en], data["civ_id"][st:en], data["z"][st:en],
                            m_anc_fixed[st:en], data["s"][st:en], data["base_scores"][st:en],
                            data["cands"][st:en], mask_sl,
                            **anc_kw,
                        )[0]
                        if (not offload_anchors and anc_fixed_lp_all is not None and self.major_anchor is not None and m_anc_fixed is not None)
                        else None
                    )
                    ema_l = (
                        self.major_ema_anchor(
                            data["hook_id"][st:en], data["civ_id"][st:en], data["z"][st:en],
                            m_anc_ema[st:en], data["s"][st:en], data["base_scores"][st:en],
                            data["cands"][st:en], mask_sl,
                            **anc_kw,
                        )[0]
                        if (not offload_anchors and anc_ema_lp_all is not None and self.major_ema_anchor is not None and m_anc_ema is not None)
                        else None
                    )
                with torch.amp.autocast(device_type=dev.type, enabled=False):
                    logits_f = logits.float()
                    lp, _, _ = masked_log_probs_and_entropy(logits_f / temp_sl.float(), mask_sl)
                    start_lp[st:en] = lp.gather(1, data["chosen_idx"][st:en].unsqueeze(1)).squeeze(1)
                    # Wave 11: Unbiased state-only decision-importance features from unscaled T=1.0 pi_old logits
                    _, _, ent_old_raw = masked_log_probs_and_entropy(logits_f, mask_sl)
                    kv_sl = mask_sl.sum(dim=-1)
                    k_valid_all[st:en] = kv_sl
                    old_ent_norm[st:en] = (ent_old_raw / torch.log(kv_sl.float().clamp(min=2.0))).detach()
                    vw_f = vw.float()
                    old_v_win[st:en] = vw_f
                    old_v_shape[st:en] = vs.float()
                    if old_v_win_risk is not None and vw_l_eval is not None:
                        cvar_sl = _hl_gauss_cvar(vw_l_eval, raw_major.value_head.win_supports, alpha=0.25)
                        w_cv = float(self.asym_cvar_weight)
                        v_risk_sl = (1.0 - w_cv) * vw_f + w_cv * cvar_sl
                        old_v_win_risk[st:en] = torch.where(is_asym_t[st:en], v_risk_sl, vw_f)

                    if anc_l is not None and anc_fixed_lp_all is not None:
                        # Unscaled T=1.0 anchor log-probs (never temp-inflated!)
                        anc_fixed_lp_all[st:en] = F.log_softmax(
                            anc_l.float().masked_fill(~mask_sl, -1e9), dim=-1
                        )

                    if ema_l is not None and anc_ema_lp_all is not None:
                        # Unscaled T=1.0 EMA anchor log-probs (never temp-inflated!)
                        anc_ema_lp_all[st:en] = F.log_softmax(
                            ema_l.float().masked_fill(~mask_sl, -1e9), dim=-1
                        )
            if anc_thread is not None:
                anc_thread.join()
                if anc_err:
                    raise anc_err[0]
            t_eval = time.perf_counter()

            log_ratio_eval = torch.clamp(start_lp - data["behav_log_prob"].float(), -10.0, 10.0)
            rho = torch.clamp(torch.exp(log_ratio_eval), max=clip_rho)

            # Vectorized Turn-Level Collapsed IMPALA V-trace + AlphaStar UPGO
            gae_lam = 0.99
            # Single stacked D2H transfer for (rho, old_v_win, old_v_shape, log_ratio[, old_v_win_risk])
            stack_list = [rho, old_v_win, old_v_shape, log_ratio_eval]
            if old_v_win_risk is not None:
                stack_list.append(old_v_win_risk)
            vtrace_in_np = torch.stack(stack_list, dim=0).cpu().numpy()
            rho_np = vtrace_in_np[0]
            c_np = np.minimum(1.0, rho_np)
            vw_np = vtrace_in_np[1]
            vs_np = vtrace_in_np[2]
            log_ratio_np = vtrace_in_np[3]
            vw_risk_np = vtrace_in_np[4] if old_v_win_risk is not None else None
            rw_np = data["r_win_np"]
            rs_np = data["r_shape_np"]
            turn_np = data["turn_np"]
            adv_w_np, adv_s_np, td_vw_np, td_vs_np, upgo_adv_np, rho_pg_np = compute_vtrace_gae(
                traj_groups, turn_np, rw_np, rs_np, vw_np, vs_np, rho_np, c_np, n,
                self.gamma_win, gae_lam=gae_lam, gamma_shape=self.gamma_shape, return_details=True,
                log_ratio_np=log_ratio_np, anchor_only_np=data["anchor_only_np"], vw_risk_np=vw_risk_np,
                clip_rho=clip_rho, return_rho_pg=True,
            )

            # Wave 11: Update per-root critic |TD-error| EMA in `_save_pool_stats` for prioritized root sampling
            game_root_ids_list: List[Optional[str]] = data.get("game_root_ids") or []
            if any(game_root_ids_list):
                g_idx_arr = data["game_idx_np"]
                act_arr = ~data["anchor_only_np"]
                td_abs_by_root: Dict[str, List[float]] = {}
                for gi, rid in enumerate(game_root_ids_list):
                    if not rid:
                        continue
                    gm = (g_idx_arr == gi) & act_arr
                    if np.any(gm):
                        td_abs_by_root.setdefault(str(rid), []).append(float(np.mean(np.abs(td_vw_np[gm]))))
                for rid, vals_td in td_abs_by_root.items():
                    self._update_save_pool_root_stats(rid, td_err=float(np.mean(vals_td)))

            # Wave 9C/11 Paired-Seed Save-Fork GRPO: zero-variance CRN advantage blend on complete (>=2 branch) fork groups
            # (skips low-std std_r < 0.02 groups; uses grpo_weight=0.80 on true-victory fork groups)
            fork_group_idx_np = data.get("fork_group_idx_np")
            if fork_group_idx_np is not None and np.any(fork_group_idx_np >= 0):
                fg_tv_map = data.get("fg_is_true_victory") or {}
                fg_weights_map: Optional[Dict[int, float]] = (
                    {int(fg_i): 0.80 for fg_i, is_tv in fg_tv_map.items() if is_tv}
                    if fg_tv_map
                    else None
                )
                adv_w_np, _n_grpo_groups = apply_save_fork_grpo_blend(
                    adv_w_np=adv_w_np,
                    game_idx_np=data["game_idx_np"],
                    pid_np=data["pid_np"],
                    turn_np=turn_np,
                    term_r_win_np=data["term_r_win_np"],
                    fork_group_idx_np=fork_group_idx_np,
                    game_max_turn_np=data["game_max_turn_np"],
                    gamma_win=self.gamma_win,
                    grpo_weight=0.70,
                    anchor_only_np=data["anchor_only_np"],
                    min_std=0.02,
                    skip_low_std=True,
                    group_grpo_weights=fg_weights_map,
                )

            # Single stacked H2D transfer for all 6 V-trace/UPGO/rho_pg arrays
            vtrace_out_t = _to_dev(
                torch.from_numpy(np.stack([adv_w_np, adv_s_np, td_vw_np, td_vs_np, upgo_adv_np, rho_pg_np], axis=0)),
                dev,
            )
            td_win = vtrace_out_t[0]
            td_shp = vtrace_out_t[1]
            td_vw = vtrace_out_t[2]
            td_vs = vtrace_out_t[3]
            upgo_adv_t = vtrace_out_t[4]
            rho_pg_all = vtrace_out_t[5]
            v_win_t = old_v_win + td_vw
            v_shp_t = old_v_shape + td_vs
            t_vtrace = time.perf_counter()

            # Compute phase-stratified advantage standardization, MoDA gate & per-row alpha on active (non-anchor) rows only
            # Zero GPU->CPU syncs: bucket counts & MoDA gate quantiles computed on CPU NumPy before uploading 1D gate!
            hook_act = data["hook_id"][active_idx]
            bucket_act = data["bucket_id"][active_idx]
            is_asym_act = is_asym_t[active_idx]
            n_act = int(active_idx_np.size)
            n_hooks_const = int(raw_major.num_hooks)
            n_buckets_const = len(_BUCKET_TO_ID)
            bucket_act_np = data["bucket_id_np"][active_idx_np]
            uniq_b_np = np.unique(bucket_act_np)
            has_multi_bucket = bool(uniq_b_np.size > 1)
            phase_act_np = np.where(turn_np[active_idx_np] < 80, 0, np.where(turn_np[active_idx_np] < 170, 1, 2)).astype(np.uint8)
            phase_act = _to_dev_pinned(torch.from_numpy(phase_act_np), dev)
            adv_win_n = _standardize_per_bucket_hook_phase(
                td_win[active_idx], hook_act, bucket_act, None, dev,
                phase_id=phase_act, num_hooks=n_hooks_const, num_buckets=n_buckets_const, multi_bucket=has_multi_bucket,
            )
            adv_shp_n = _standardize_per_bucket_hook_phase(
                td_shp[active_idx], hook_act, bucket_act, None, dev,
                phase_id=phase_act, num_hooks=n_hooks_const, num_buckets=n_buckets_const, multi_bucket=has_multi_bucket,
            )
            del phase_act
            upgo_raw_pos = torch.clamp(upgo_adv_t[active_idx], min=0.0)
            upgo_scaled = _scale_rms_per_bucket_and_hook(
                upgo_raw_pos, hook_act, bucket_act, dev, eps=1e-4,
                num_hooks=n_hooks_const, num_buckets=n_buckets_const, multi_bucket=has_multi_bucket,
            )
            upgo_adv_pos_act = torch.where(
                adv_win_n >= -0.25,
                torch.clamp(upgo_scaled, min=0.0, max=3.0),
                torch.zeros_like(upgo_scaled),
            )

            q_moda = min(max(moda_q, 0.0), 1.0)
            term_rw_act_np = data["term_r_win_np"][active_idx_np].astype(np.float64, copy=False)
            tau_global = float(np.percentile(term_rw_act_np, q_moda * 100.0)) if n_act > 0 else 0.0
            r_std_global = float(np.std(term_rw_act_np)) if n_act > 1 else 0.0
            x_gate = np.clip((term_rw_act_np - tau_global) / max(0.25 * r_std_global, 0.05), -60.0, 60.0)
            gate_np = (1.0 / (1.0 + np.exp(-x_gate))).astype(np.float32)
            if has_multi_bucket:
                for b_id in uniq_b_np.tolist():
                    b_mask_np = bucket_act_np == b_id
                    if int(b_mask_np.sum()) >= 16:
                        trw_b = term_rw_act_np[b_mask_np]
                        tau_b = float(np.percentile(trw_b, q_moda * 100.0))
                        std_b = float(np.std(trw_b))
                        xb = np.clip((trw_b - tau_b) / max(0.25 * std_b, 0.05), -60.0, 60.0)
                        gate_np[b_mask_np] = (1.0 / (1.0 + np.exp(-xb))).astype(np.float32)
            gate = _to_dev_pinned(torch.from_numpy(gate_np), dev)
            gated_shp = torch.where(adv_shp_n >= 0.0, gate * adv_shp_n, torch.clamp(gate, min=0.25) * adv_shp_n)
            # Wave 8/9C: Per-Row alpha = 0.0 on hard_scenario, boss_raid & save_fork_grpo rows
            is_save_fork_act = data["is_save_fork"][active_idx]
            is_no_alpha_act = is_asym_act | is_save_fork_act
            alpha_row_act = torch.where(
                is_no_alpha_act,
                torch.zeros(n_act, dtype=torch.float32, device=dev),
                torch.full((n_act,), float(alpha), dtype=torch.float32, device=dev),
            )
            # Apply MoDA max=-0.05 clamp AFTER per-(bucket, hook) standardization (zero Fair<->Hard leakage!)
            # Skip redundant second standardization for no-alpha rows where alpha == 0.
            adv_raw_act = adv_win_n + alpha_row_act * gated_shp
            adv_std_act = _standardize_per_bucket_and_hook(
                adv_raw_act, hook_act, bucket_act, dev,
                num_hooks=n_hooks_const, num_buckets=n_buckets_const, multi_bucket=has_multi_bucket,
            )
            adv_std_act = torch.where(is_no_alpha_act, adv_win_n, adv_std_act)
            adv_norm_act = torch.where(adv_win_n < -0.25, torch.clamp(adv_std_act, max=-0.05), adv_std_act)

            adv_norm = torch.zeros(n, dtype=torch.float32, device=dev)
            upgo_adv_pos = torch.zeros(n, dtype=torch.float32, device=dev)
            adv_norm[active_idx] = adv_norm_act
            upgo_adv_pos[active_idx] = upgo_adv_pos_act

            # Wave 8/9/11 Explicit Target-Budget Hook Weights + hard/boss floor + state-only decision-importance weighting
            w_pi_all, w_v_all = _compute_target_budget_hook_weights(
                data["hook_id"],
                data["anchor_only"],
                num_hooks=raw_major.num_hooks,
                is_asym=is_asym_t,
                old_ent_norm=old_ent_norm,
                k_valid=k_valid_all,
            )
            # Skip kl_ema penalty on --reset-hooks indices for the first 15 updates
            reset_hook_mask_t: Optional[torch.Tensor] = None
            if self.reset_hooks and upd_idx < 15:
                rh_mask = torch.zeros(int(raw_major.num_hooks), dtype=torch.bool, device=dev)
                for rh_i in self.reset_hooks:
                    if 0 <= int(rh_i) < int(raw_major.num_hooks):
                        rh_mask[int(rh_i)] = True
                reset_hook_mask_t = rh_mask
            # Precompute constant per-update tensors ONCE before PPO epochs (zero redundant erf/exp per mb!)
            temp_col = data["temp"].float().unsqueeze(-1)
            rho_upgo_all = (
                torch.clamp(
                    torch.exp(torch.clamp(start_lp - data["behav_log_prob"].float(), -4.0, 4.0)),
                    max=1.0,
                )
                if upgo_coef > 0.0
                else None
            )
            if raw_major.use_hl_gauss:
                vh = raw_major.value_head
                v_win_hl_probs: Optional[torch.Tensor] = v3_hl_gauss_targets(v_win_t, vh.win_supports, vh.win_sigma)
                v_shp_hl_probs: Optional[torch.Tensor] = v3_hl_gauss_targets(v_shp_t, vh.shape_supports, vh.shape_sigma)
            else:
                v_win_hl_probs = None
                v_shp_hl_probs = None
            t_std = time.perf_counter()

        ep_kl_fixed, ep_kl_ema, ep_clip, ep_aux, n_batches = 0.0, 0.0, 0.0, 0.0, 0
        early_stop = False
        max_beta_val = float(getattr(self.args, "max_beta", 3.0))
        max_gn = float(self.args.max_grad_norm)
        max_cgn = float(self.args.max_critic_grad_norm)
        num_epochs = max(1, int(self.args.epochs))
        need_hd = bool(use_v3_scen and not self.torch_compile)
        pad_mb = bool(self.torch_compile)
        num_cands_np_all: Optional[np.ndarray] = data.get("num_cands_np")
        all_major_params = self.major_actor_params + self.major_critic_params
        major_opts = (self.major_actor_optimizer, self.major_critic_optimizer)

        # Wave 7/11: Pre-pack ALL epochs' PlanMemoryGroups, GPU idx slices & hook_dispatches ONCE
        # before entering the GPU training loop (fixed-shape padded microbatches + k_eff in {8, 16} when compiled!)
        epoch_minibatch_plans = [
            _pack_epoch_minibatches(
                traj_groups,
                traj_turn_slots,
                hook_np,
                raw_major.num_hooks,
                bs,
                dev,
                need_hook_dispatch=need_hd,
                pad_to_bs=pad_mb,
                num_cands_np=num_cands_np_all,
                return_pad_meta=True,
            )
            for _ in range(num_epochs)
        ]

        # Epoch-level zero-alloc snapshot buffer (reused across epochs via torch._foreach_copy_)
        ep_snap_buf: Optional[Tuple[List[torch.Tensor], List[Dict[torch.nn.Parameter, Dict[str, Any]]]]] = None

        for minibatches in epoch_minibatch_plans:
            raw_major.train()

            # Epoch-level snapshot guarantees zero model or AdamW moment corruption if NaN ever occurs,
            # without per-MB .clone() overhead. Sync telemetry & non-finite check once per epoch.
            ep_snap_buf = _snapshot_model_and_optimizers(all_major_params, major_opts, buf=ep_snap_buf)
            ep_n_batches_start = n_batches
            ep_akl_t = torch.zeros((), dtype=torch.float32, device=dev)
            ep_kl_fixed_t = torch.zeros((), dtype=torch.float32, device=dev)
            ep_kl_ema_t = torch.zeros((), dtype=torch.float32, device=dev)
            ep_clip_t = torch.zeros((), dtype=torch.float32, device=dev)
            ep_aux_t = torch.zeros((), dtype=torch.float32, device=dev)
            block_nonfinite_t = torch.zeros((), dtype=torch.bool, device=dev)
            ep_rolled_back = False
            ep_nb = 0
            num_mb = len(minibatches)
            sync_interval = max(1, num_mb)

            for mb_i, (idx, mb_plan_group, mb_hook_dispatch, valid_mb, k_eff) in enumerate(minibatches):

                self.major_actor_optimizer.zero_grad(set_to_none=True)
                self.major_critic_optimizer.zero_grad(set_to_none=True)
                amp_ctx = (
                    torch.amp.autocast(device_type=dev.type, dtype=self.amp_dtype_major)
                    if self.use_amp_major
                    else contextlib.nullcontext()
                )
                with amp_ctx:
                    s_mb = data["s"][idx]
                    z_mb = data["z"][idx]
                    civ_mb = data["civ_id"][idx]
                    mb_hooks = data["hook_id"][idx]
                    w_pi_mb = w_pi_all[idx]
                    w_v_mb = w_v_all[idx]
                    w_aux_mb = data["w_aux"][idx]
                    act_mb_f = active_mask[idx].float()
                    if valid_mb is not None:
                        w_pi_mb = w_pi_mb * valid_mb
                        w_v_mb = w_v_mb * valid_mb
                        w_aux_mb = w_aux_mb * valid_mb
                        act_mb_f = act_mb_f * valid_mb
                    # Divide by active valid row count (NOT w_pi_mb.sum()) so per-bucket scale_h/scale_f
                    # boosts are preserved across all-Hard and all-Fair trajectory-packed minibatches!
                    act_mb_den = act_mb_f.sum().clamp(min=1.0)
                    w_pi_norm = w_pi_mb / act_mb_den
                    w_v_norm = w_v_mb / act_mb_den

                    with torch.amp.autocast(device_type=dev.type, enabled=False):
                        m_mb = raw_major.unroll_plan_memory(
                            s_mb.float(), z_mb.float(), civ_mb, plan_group=mb_plan_group
                        )
                    aux_out: Optional[Dict[str, torch.Tensor]] = None
                    need_fwd_aux = bool(use_aux or (self.arch == "v3" and use_regime))
                    fwd_kw: Dict[str, Any] = {"sparse_hooks": True}
                    if use_v3_scen:
                        fwd_kw["scenario_ctx"] = data["scenario_ctx"][idx]
                        if mb_hook_dispatch is not None:
                            fwd_kw["hook_dispatch"] = mb_hook_dispatch
                    if need_fwd_aux:
                        fwd_kw["return_aux"] = True
                    base_mb = data["base_scores"][idx, :k_eff] if k_eff < k_max else data["base_scores"][idx]
                    cands_mb = data["cands"][idx, :k_eff] if k_eff < k_max else data["cands"][idx]
                    mask_mb = data["cand_mask"][idx, :k_eff] if k_eff < k_max else data["cand_mask"][idx]
                    use_compiled_step = bool(
                        self.torch_compile
                        and self.major_model is not raw_major
                        and (dev.type != "cuda" or int(idx.shape[0]) == bs)
                    )
                    step_model = self.major_model if use_compiled_step else raw_major
                    if (
                        use_compiled_step
                        and dev.type == "cuda"
                        and hasattr(torch, "compiler")
                        and hasattr(torch.compiler, "cudagraph_mark_step_begin")
                    ):
                        torch.compiler.cudagraph_mark_step_begin()
                    if raw_major.use_hl_gauss:
                        hl_fwd_kw = dict(fwd_kw)
                        if use_v3_scen:
                            hl_fwd_kw["compute_expectation"] = False
                        try:
                            fwd_out = step_model(
                                mb_hooks, civ_mb, z_mb,
                                m_mb, s_mb, base_mb,
                                cands_mb, mask_mb,
                                return_value_logits=True,
                                **hl_fwd_kw,
                            )
                        except Exception as exc:
                            if step_model is not raw_major:
                                _log(f"[major] warning: torch.compile PPO forward failed ({type(exc).__name__}: {exc}); falling back to eager")
                                self.major_model = raw_major
                                self.torch_compile = False
                                fwd_out = raw_major(
                                    mb_hooks, civ_mb, z_mb,
                                    m_mb, s_mb, base_mb,
                                    cands_mb, mask_mb,
                                    return_value_logits=True,
                                    **hl_fwd_kw,
                                )
                            else:
                                raise
                        if need_fwd_aux:
                            logits, vw, vs, vw_logits, vs_logits, aux_out = fwd_out
                        else:
                            logits, vw, vs, vw_logits, vs_logits = fwd_out
                        with torch.amp.autocast(device_type=dev.type, enabled=False):
                            assert v_win_hl_probs is not None and v_shp_hl_probs is not None
                            ce_w = -(v_win_hl_probs[idx] * F.log_softmax(vw_logits.float(), dim=-1)).sum(dim=-1)
                            ce_s = -(v_shp_hl_probs[idx] * F.log_softmax(vs_logits.float(), dim=-1)).sum(dim=-1)
                            w_vf = w_v_norm.float()
                            v_loss = 0.5 * ((w_vf * ce_w).sum() + (w_vf * ce_s).sum())
                    else:
                        try:
                            fwd_out = step_model(
                                mb_hooks, civ_mb, z_mb,
                                m_mb, s_mb, base_mb,
                                cands_mb, mask_mb,
                                **fwd_kw,
                            )
                        except Exception as exc:
                            if step_model is not raw_major:
                                _log(f"[major] warning: torch.compile PPO forward failed ({type(exc).__name__}: {exc}); falling back to eager")
                                self.major_model = raw_major
                                self.torch_compile = False
                                fwd_out = raw_major(
                                    mb_hooks, civ_mb, z_mb,
                                    m_mb, s_mb, base_mb,
                                    cands_mb, mask_mb,
                                    **fwd_kw,
                                )
                            else:
                                raise
                        if need_fwd_aux:
                            logits, vw, vs, aux_out = fwd_out
                        else:
                            logits, vw, vs = fwd_out
                        vw_c = old_v_win[idx] + torch.clamp(vw - old_v_win[idx], -vf_clip, vf_clip)
                        vs_c = old_v_shape[idx] + torch.clamp(vs - old_v_shape[idx], -vf_clip, vf_clip)
                        v_loss = 0.25 * (
                            (w_v_norm * torch.max((vw - v_win_t[idx]) ** 2, (vw_c - v_win_t[idx]) ** 2)).sum()
                            + (w_v_norm * torch.max((vs - v_shp_t[idx]) ** 2, (vs_c - v_shp_t[idx]) ** 2)).sum()
                        )
                    with torch.amp.autocast(device_type=dev.type, enabled=False):
                        scaled = logits.float() / temp_col[idx]
                        behav_log_p, _, _ = masked_log_probs_and_entropy(scaled, mask_mb)
                        new_lp = behav_log_p.gather(1, data["chosen_idx"][idx].unsqueeze(1)).squeeze(1)
                        # Unscaled T=1.0 logits for K-normalized entropy & anchor KL (zero 1/T^2 KL explosion!)
                        raw_log_p, raw_probs, ent_raw = masked_log_probs_and_entropy(logits.float(), mask_mb)
                        num_cands_mb = mask_mb.sum(dim=-1).float().clamp(min=2.0)
                        ent = ent_raw / torch.log(num_cands_mb)

                    log_ratio = new_lp - start_lp[idx]
                    log_ratio_c = torch.clamp(log_ratio, -4.0, 4.0)
                    adv_mb = adv_norm[idx]
                    rho_pg_mb = rho_pg_all[idx]
                    if use_cispo:
                        # CISPO + DAPO Clip-Higher (eps_lo=0.20, eps_hi=0.28):
                        # Must NEVER put a positive lower floor on w_is (else negative-adv actions push
                        # log_p -> -inf forever since d(log p)/dz = 1-p does not vanish as p -> 0!).
                        # Use upper-only clipped IS weight [0, 1+eps_hi] for adv>=0, [0, 1+eps_lo] for adv<0.
                        ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))
                        w_hi = torch.where(adv_mb >= 0.0, 1.28, 1.20)
                        w_is = torch.minimum(ratio, w_hi).detach()
                        pi_loss = -(w_pi_norm * rho_pg_mb * w_is * new_lp * adv_mb).sum()
                        ratio_upgo = torch.exp(log_ratio_c)
                    elif use_spo:
                        # SPO (Simple Policy Optimization, Xie et al. 2024)
                        ratio = torch.exp(log_ratio_c)
                        spo_obj = ratio * adv_mb - (adv_mb.abs() / (2.0 * max(clip_eps, 1e-6))) * (ratio - 1.0).pow(2)
                        pi_loss = -(w_pi_norm * rho_pg_mb * spo_obj).sum()
                        ratio_upgo = ratio
                    else:
                        ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))
                        surr1 = ratio * adv_mb
                        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_mb
                        pi_loss = -(w_pi_norm * rho_pg_mb * torch.min(surr1, surr2)).sum()
                        ratio_upgo = torch.exp(log_ratio_c)

                    # AlphaStar UPGO positive-advantage loss (SPO trust-region surrogate + consistent w_pi_norm weighting)
                    upgo_loss = torch.zeros((), dtype=torch.float32, device=dev)
                    if upgo_coef > 0.0 and rho_upgo_all is not None:
                        rho_upgo = rho_upgo_all[idx]
                        upgo_pos = upgo_adv_pos[idx]
                        upgo_spo = ratio_upgo * upgo_pos - (upgo_pos / (2.0 * max(clip_eps, 1e-6))) * (ratio_upgo - 1.0).pow(2)
                        upgo_loss = -(w_pi_norm * rho_upgo * upgo_spo).sum()

                    ent_mean = (w_pi_norm * ent).sum()

                    # Dual-Magnet piKL / R-NaD KL (anchor's OWN plan_gru, unscaled T=1.0 logits + w_pi_norm)
                    kl_fixed_val = torch.zeros((), dtype=torch.float32, device=dev)
                    if anc_fixed_lp_all is not None and kl_fixed_coef > 0.0:
                        anc_f_mb = anc_fixed_lp_all[idx, :k_eff] if k_eff < k_max else anc_fixed_lp_all[idx]
                        kl_f_elem = masked_kl_div(raw_log_p, raw_probs, anc_f_mb, mask_mb)
                        kl_fixed_val = (w_pi_norm * kl_f_elem).sum()

                    kl_ema_val = torch.zeros((), dtype=torch.float32, device=dev)
                    if anc_ema_lp_all is not None and kl_ema_coef > 0.0:
                        anc_e_mb = anc_ema_lp_all[idx, :k_eff] if k_eff < k_max else anc_ema_lp_all[idx]
                        kl_e_elem = masked_kl_div(raw_log_p, raw_probs, anc_e_mb, mask_mb)
                        if reset_hook_mask_t is not None:
                            kl_e_elem = torch.where(reset_hook_mask_t[mb_hooks], torch.zeros_like(kl_e_elem), kl_e_elem)
                        kl_ema_val = (w_pi_norm * kl_e_elem).sum()

                    aux_val = torch.zeros((), dtype=torch.float32, device=dev)
                    if use_aux and aux_out is not None:
                        aux_val = _compute_weighted_aux_loss(
                            aux_out,
                            w_aux_mb,
                            target_state_delta=data["aux_next_delta"][idx],
                            target_horizon_returns=data["aux_horizon_targets"][idx],
                            target_z=z_mb,
                            state_delta_mask=data["aux_next_delta_mask"][idx],
                            horizon_mask=data["aux_horizon_mask"][idx],
                        )

                    regime_val = torch.zeros((), dtype=torch.float32, device=dev)
                    if use_regime:
                        reg_l = _compute_regime_head_loss(
                            raw_major,
                            aux_out,
                            s_mb,
                            m_mb,
                            z_mb,
                            civ_mb,
                            data["turn_t"][idx],
                            data["scenario_ctx"][idx, 2],
                            extra_valid_mask=valid_mb,
                        )
                        if reg_l is not None:
                            regime_val = reg_l

                    parseval_val = torch.zeros((), dtype=torch.float32, device=dev)
                    if parseval_coef > 0.0 and (mb_i % 4 == 0):
                        parseval_val = 4.0 * _compute_civ_emb_parseval_loss(raw_major)

                    loss = (
                        pi_loss
                        + upgo_coef * upgo_loss
                        + vf_coef * v_loss
                        - ent_coef * ent_mean
                        + kl_fixed_coef * kl_fixed_val
                        + kl_ema_coef * kl_ema_val
                        + self.aux_coef * aux_val
                        + 0.05 * regime_val
                        + parseval_coef * parseval_val
                    )

                loss.backward()
                gn_a_t = torch.nn.utils.clip_grad_norm_(self.major_actor_params, max_gn)
                gn_c_t = torch.nn.utils.clip_grad_norm_(self.major_critic_params, max_cgn)
                with torch.no_grad():
                    mb_finite = (
                        torch.isfinite(loss.detach().float())
                        & torch.isfinite(torch.as_tensor(gn_a_t, dtype=torch.float32, device=dev))
                        & torch.isfinite(torch.as_tensor(gn_c_t, dtype=torch.float32, device=dev))
                    )
                    block_nonfinite_t |= ~mb_finite
                self.major_actor_optimizer.step()
                self.major_critic_optimizer.step()
                with torch.no_grad():
                    raw_major.beta.clamp_(0.5, max_beta_val)
                    ep_akl_t += (((ratio_upgo - 1.0) - log_ratio_c) * act_mb_f).sum().float() / act_mb_den
                    if use_cispo:
                        clip_hit = (((adv_mb >= 0.0) & (ratio > 1.28)) | ((adv_mb < 0.0) & (ratio > 1.20))).float()
                    else:
                        clip_hit = ((ratio - 1.0).abs() > clip_eps).float()
                    ep_clip_t += (clip_hit * act_mb_f).sum() / act_mb_den
                    ep_kl_fixed_t += kl_fixed_val.detach().float()
                    ep_kl_ema_t += kl_ema_val.detach().float()
                    ep_aux_t += aux_val.detach().float()

                n_batches += 1
                ep_nb += 1
                if ((mb_i + 1) % sync_interval == 0) or (mb_i + 1 == num_mb):
                    ep_akl_v, nonfinite_v = torch.stack([
                        ep_akl_t,
                        block_nonfinite_t.float(),
                    ]).cpu().tolist()
                    if nonfinite_v > 0.0:
                        if ep_snap_buf is not None:
                            _restore_model_and_optimizers(all_major_params, major_opts, ep_snap_buf)
                        n_batches = ep_n_batches_start
                        ep_rolled_back = True
                        self.major_actor_optimizer.zero_grad(set_to_none=True)
                        self.major_critic_optimizer.zero_grad(set_to_none=True)
                        _log("[major] warning: detected non-finite loss/grad; rolled back epoch weights+AdamW cleanly & stopping early")
                        early_stop = True
                        break
                    if target_kl > 0.0 and (ep_akl_v / max(ep_nb, 1)) > 1.5 * target_kl:
                        early_stop = True
                        break

            if not ep_rolled_back:
                ep_kf_v, ep_ke_v, ep_clip_v, ep_aux_v = torch.stack([
                    ep_kl_fixed_t, ep_kl_ema_t, ep_clip_t, ep_aux_t
                ]).cpu().tolist()
                ep_kl_fixed += ep_kf_v
                ep_kl_ema += ep_ke_v
                ep_clip += ep_clip_v
                ep_aux += ep_aux_v
            if early_stop:
                break
        t_ppo = time.perf_counter()

        raw_major.eval()
        n_act_c = int(active_idx_np.size)
        with torch.no_grad():
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                m_post = raw_major.unroll_plan_memory(
                    data["s"], data["z"], data["civ_id"], plan_group=full_plan_group
                ).detach()
            amp_ctx_post = (
                torch.amp.autocast(device_type=dev.type, dtype=self.amp_dtype_major)
                if self.use_amp_major
                else contextlib.nullcontext()
            )
            e_civ: Optional[torch.Tensor] = None
            post_vw: Optional[torch.Tensor] = None
            post_vs: Optional[torch.Tensor] = None
            need_full_post = (n_act_c <= 16384)
            if not need_full_post:
                # Fast uniform 16K stride subset eval first; run full pass only if ev_w < 0.45 (or ev_s < 0.45)
                sub_pos = torch.linspace(0, n_act_c - 1, steps=16384, device=dev).long()
                sub_idx = active_idx[sub_pos]
                e_civ_sub = raw_major.lookup_civ_emb(data["civ_id"][sub_idx]).detach()
                vh_sub_kw: Dict[str, Any] = {"scenario_ctx": data["scenario_ctx"][sub_idx]} if use_v3_scen else {}
                with amp_ctx_post:
                    sub_vw, sub_vs = raw_major.value_head(
                        data["s"][sub_idx], m_post[sub_idx], data["z"][sub_idx], e_civ_sub, data["hook_id"][sub_idx],
                        **vh_sub_kw,
                    )
                ev_w = explained_variance(sub_vw.float(), v_win_t[sub_idx])
                ev_s = explained_variance(sub_vs.float(), v_shp_t[sub_idx])
                if ev_w < 0.45 or ev_s < 0.45:
                    need_full_post = True
            if need_full_post:
                e_civ = raw_major.lookup_civ_emb(data["civ_id"]).detach()
                post_vw = torch.empty(n, dtype=torch.float32, device=dev)
                post_vs = torch.empty(n, dtype=torch.float32, device=dev)
                with amp_ctx_post:
                    for st in range(0, n, eval_bs):
                        en = min(st + eval_bs, n)
                        vh_kw: Dict[str, Any] = {"scenario_ctx": data["scenario_ctx"][st:en]} if use_v3_scen else {}
                        pvw, pvs = raw_major.value_head(
                            data["s"][st:en], m_post[st:en], data["z"][st:en], e_civ[st:en], data["hook_id"][st:en],
                            **vh_kw,
                        )
                        post_vw[st:en] = pvw.float()
                        post_vs[st:en] = pvs.float()
                ev_w = explained_variance(post_vw[active_idx], v_win_t[active_idx])
                ev_s = explained_variance(post_vs[active_idx], v_shp_t[active_idx])

        # Joint-Trunk Gated Critic Warmup: trigger if ev_w < 0.35 or ev_s < 0.35, always keeping
        # both heads in c_loss (1.0 for lagging head, 0.5 for calibrated head) so the shared SimBa trunk stays calibrated!
        warm_w = (ev_w < 0.35)
        warm_s = (ev_s < 0.35)
        if (warm_w or warm_s) and n_act_c > 0:
            if e_civ is None:
                with torch.no_grad():
                    e_civ = raw_major.lookup_civ_emb(data["civ_id"]).detach()
            if post_vw is None or post_vs is None:
                post_vw = torch.empty(n, dtype=torch.float32, device=dev)
                post_vs = torch.empty(n, dtype=torch.float32, device=dev)
            raw_major.value_head.train()
            critic_bs = 4096
            w_w = 1.0 if warm_w else 0.5
            w_s = 1.0 if warm_s else 0.5
            c_nonfinite = False
            c_nonfinite_t = torch.zeros((), dtype=torch.bool, device=dev)
            c_ep_snap: Optional[Tuple[List[torch.Tensor], List[Dict[torch.nn.Parameter, Dict[str, Any]]]]] = None
            for _ in range(2):
                if c_nonfinite:
                    break
                c_ep_snap = _snapshot_model_and_optimizers(
                    self.major_critic_params, (self.major_critic_optimizer,), buf=c_ep_snap
                )
                c_nonfinite_t.zero_()
                perm = active_idx[torch.randperm(n_act_c, device=dev)]
                c_starts = list(range(0, n_act_c, critic_bs))
                for st in c_starts:
                    cidx = perm[st : st + critic_bs]
                    self.major_critic_optimizer.zero_grad(set_to_none=True)
                    amp_ctx = (
                        torch.amp.autocast(device_type=dev.type, dtype=self.amp_dtype_major)
                        if self.use_amp_major
                        else contextlib.nullcontext()
                    )
                    with amp_ctx:
                        vh_ckw: Dict[str, Any] = {"scenario_ctx": data["scenario_ctx"][cidx]} if use_v3_scen else {}
                        w_vc = w_v_all[cidx]
                        w_vc_sum = w_vc.sum()
                        w_vc_norm = torch.where(
                            w_vc_sum > 1e-8, w_vc / w_vc_sum.clamp(min=1e-8), torch.zeros_like(w_vc)
                        )
                        if raw_major.use_hl_gauss:
                            vh_hl_ckw = dict(vh_ckw)
                            if use_v3_scen:
                                vh_hl_ckw["compute_expectation"] = False
                            _, _, vw_l, vs_l = raw_major.value_head.forward_with_logits(
                                data["s"][cidx], m_post[cidx], data["z"][cidx], e_civ[cidx], data["hook_id"][cidx],
                                **vh_hl_ckw,
                            )
                            with torch.amp.autocast(device_type=dev.type, enabled=False):
                                assert v_win_hl_probs is not None and v_shp_hl_probs is not None
                                w_vcf = w_vc_norm.float()
                                lw = (w_vcf * (-(v_win_hl_probs[cidx] * F.log_softmax(vw_l.float(), dim=-1)).sum(dim=-1))).sum()
                                ls = (w_vcf * (-(v_shp_hl_probs[cidx] * F.log_softmax(vs_l.float(), dim=-1)).sum(dim=-1))).sum()
                                c_loss = (w_w * lw + w_s * ls) / (w_w + w_s)
                        else:
                            vw_c, vs_c = raw_major.value_head(
                                data["s"][cidx], m_post[cidx], data["z"][cidx], e_civ[cidx], data["hook_id"][cidx],
                                **vh_ckw,
                            )
                            lw = (w_vc_norm * (vw_c - v_win_t[cidx]).pow(2)).sum()
                            ls = (w_vc_norm * (vs_c - v_shp_t[cidx]).pow(2)).sum()
                            c_loss = (w_w * lw + w_s * ls) / (w_w + w_s)
                    c_loss.backward()
                    gn_c_t = torch.nn.utils.clip_grad_norm_(self.major_critic_params, max_cgn)
                    with torch.no_grad():
                        c_nonfinite_t |= ~(
                            torch.isfinite(c_loss.detach().float())
                            & torch.isfinite(torch.as_tensor(gn_c_t, dtype=torch.float32, device=dev))
                        )
                    self.major_critic_optimizer.step()
                if bool(c_nonfinite_t.item()):
                    _restore_model_and_optimizers(self.major_critic_params, (self.major_critic_optimizer,), c_ep_snap)
                    self.major_critic_optimizer.zero_grad(set_to_none=True)
                    _log("[major] warning: detected non-finite critic warmup loss/grad; rolled back critic weights+AdamW cleanly")
                    c_nonfinite = True
                    break
            raw_major.eval()
            with torch.no_grad():
                amp_ctx_post2 = (
                    torch.amp.autocast(device_type=dev.type, dtype=self.amp_dtype_major)
                    if self.use_amp_major
                    else contextlib.nullcontext()
                )
                with amp_ctx_post2:
                    for st in range(0, n, eval_bs):
                        en = min(st + eval_bs, n)
                        vh_kw = {"scenario_ctx": data["scenario_ctx"][st:en]} if use_v3_scen else {}
                        pvw, pvs = raw_major.value_head(
                            data["s"][st:en], m_post[st:en], data["z"][st:en], e_civ[st:en], data["hook_id"][st:en],
                            **vh_kw,
                        )
                        post_vw[st:en] = pvw.float()
                        post_vs[st:en] = pvs.float()
            ev_w = explained_variance(post_vw[active_idx], v_win_t[active_idx])
            ev_s = explained_variance(post_vs[active_idx], v_shp_t[active_idx])
        asi = compute_rolling_asi(all_ring)
        fair_ring = [g for g in all_ring if not _is_game_asymmetric(g)]
        fair_asi = compute_rolling_asi(fair_ring) if fair_ring else asi

        # Soft-decay PFSP n_eff on each major update & update EMA shadow weights
        self.pools["major"].decay_pfsp(factor=0.90)
        self._update_ema("major", raw_major)
        entry = self._publish_role_weights("major")
        denom = max(n_batches, 1)
        mean_kl_fixed = ep_kl_fixed / denom
        mean_kl_ema = ep_kl_ema / denom
        mean_bckl = mean_kl_fixed + mean_kl_ema
        mean_aux = ep_aux / denom
        # Wave 8 Fixed Adaptive Alpha Boost (no ratchet!):
        # Cap <= 0.04 and boost ONLY when Fair r3_wr is healthy AND Fair ASI < 0.05; decay smoothly otherwise.
        with self._match_lock:
            r3_n_cur = len(self._r3_outcomes)
            r3_wr_cur = (sum(self._r3_outcomes) / float(r3_n_cur)) if r3_n_cur > 0 else None
            fh_throttled_cur = self._fair_health_throttled
        fair_healthy = (not fh_throttled_cur) and (r3_wr_cur is None or r3_wr_cur >= 0.63)
        if fair_healthy and fair_asi < 0.05:
            self._adaptive_alpha_boost = min(0.04, alpha_boost + 0.01)
        else:
            decayed = alpha_boost * 0.85
            self._adaptive_alpha_boost = decayed if decayed >= 0.002 else 0.0
        with self._metrics_lock:
            rm = self._role_metrics["major"]
            rm["updates"] += 1
            rm["steps"] += n
            rm["ev_win"] = round(ev_w, 4)
            rm["ev_shp"] = round(ev_s, 4)
            rm["kl"] = round(mean_bckl, 5)
            rm["kl_fixed"] = round(mean_kl_fixed, 5)
            rm["kl_ema"] = round(mean_kl_ema, 5)
            rm["clip"] = round(ep_clip / denom, 4)
            rm["asi"] = round(asi, 4)
            rm["aux_loss"] = round(mean_aux, 5)
            rm["kl_coef"] = round(kl_fixed_coef + kl_ema_coef, 5)
            rm["alpha"] = round(alpha, 4)
            upds = rm["updates"]
        self._refresh_fair_health_throttle()
        if self.screen_eval_every > 0 and upds > 0 and (upds % self.screen_eval_every == 0):
            self._maybe_enqueue_screen_eval(entry, upds)
        # Refresh ONLY the moving EMA magnet (`major_ema_anchor`) — NEVER overwrite immutable `major_anchor` (pi_0)!
        if (
            self.major_ema_anchor is not None
            and self.ema_anchor_refresh_every > 0
            and upds > 0
            and (upds % self.ema_anchor_refresh_every == 0)
        ):
            with self._ema_lock:
                ema_sd = self._major_ema
                if ema_sd is not None:
                    anc_sd = {k: v.to(self.major_anchor_device) for k, v in ema_sd.items()}
                else:
                    anc_sd = {k: v.detach().to(self.major_anchor_device) for k, v in raw_major.state_dict().items()}
            if anc_sd is not None:
                lock_ctx = (
                    self._minor_gpu_lock
                    if (self.major_anchor_device != self.major_device)
                    else contextlib.nullcontext()
                )
                with lock_ctx:
                    self.major_ema_anchor.load_state_dict(anc_sd, strict=False)
                    self.major_ema_anchor.eval()
                _log(f"[major] refreshed moving EMA magnet (major_ema_anchor) at upd={upds}")
        # Wake cadence-capped CS, Barbarian, tactical, diplo & civics loops now that major advanced
        with self._cs_cond:
            self._cs_cond.notify_all()
        with self._barb_cond:
            self._barb_cond.notify_all()
        if self.enable_all5:
            with self._tact_cond:
                self._tact_cond.notify_all()
            with self._diplo_cond:
                self._diplo_cond.notify_all()
        if self.enable_civics:
            with self._civics_cond:
                self._civics_cond.notify_all()
        if self.enable_econ:
            with self._econ_cond:
                self._econ_cond.notify_all()
        with self._match_lock:
            rung_lbl = (
                _format_handicap_rung(*DYNAMIC_HANDICAP_LADDER[self._handicap_rung_idx])
                if self.dynamic_handicap
                else "static"
            )
            n_hard = len(self._hard_outcomes)
            hard_wr_s = (
                f"{sum(1 for _, _, w in self._hard_outcomes if w) / n_hard:.3f}({n_hard})"
                if n_hard > 0
                else "n/a"
            )
        t_end = time.perf_counter()
        aux_s = f", aux={mean_aux:.4f}" if use_aux else ""
        _log(
            f"[major] published {entry.policy_id} "
            f"(upd={upds}, steps={n}, ev_w={ev_w:.3f}, ev_s={ev_s:.3f}, "
            f"kl_f={mean_kl_fixed:.4f}, kl_e={mean_kl_ema:.4f}, "
            f"alpha={alpha:.2f}, asi={asi:+.3f}{aux_s}, rung={rung_lbl}, hard_wr={hard_wr_s})"
        )
        _log(
            f"[major] timing: asm={t_asm - t_start:.2f}s eval={t_eval - t_asm:.2f}s "
            f"vtrace={t_vtrace - t_eval:.2f}s std={t_std - t_vtrace:.2f}s "
            f"ppo={t_ppo - t_std:.2f}s post={t_end - t_ppo:.2f}s "
            f"total={t_end - t_start:.2f}s (mbs={n_batches}, early_stop={early_stop})"
        )
        return upds

    # -- Minor Role PPO Update (City-State or Barbarian on minor_device) ----
    def _effective_minor_kl_coef(self, role: str) -> float:
        base_kl = float(self.args.minor_kl_coef)
        return max(base_kl, 0.03) if role == "barbarian" else base_kl

    def _run_minor_update(
        self,
        role: str,
        model: CoEvRolePolicyNet,
        anchor: Optional[CoEvRolePolicyNet],
        optimizer: torch.optim.Optimizer,
        streams: Sequence[ParsedRoleStream],
    ) -> None:
        # Wave 7: Decode raw_bytes & collate on CPU/ProcessPool BEFORE acquiring _minor_gpu_lock
        # (zero main-process GIL contention & zero ring-buffer RAM bloat!)
        data_np = _collate_role_streams_np(streams, parse_pool=self._parse_pool)
        n = int(data_np["hook_id"].shape[0])
        if n == 0:
            return

        with self._minor_gpu_lock:
            dev = self.minor_device
            data = {k: _to_dev(torch.from_numpy(v), dev) for k, v in data_np.items()}
            bs = max(1, int(self.args.minor_batch_size))
            clip_rho = float(self.args.clip_rho)
            clip_eps = float(self.args.clip_eps)
            vf_coef = float(self.args.vf_coef)
            ent_coef = float(self.args.minor_ent_coef)
            kl_coef = self._effective_minor_kl_coef(role)

            model.eval()
            with torch.no_grad():
                temp_col = data["temp"].unsqueeze(-1)
                logits, old_v = model(data["hook_id"], data["s"], data["base_scores"], data["cands"], data["cand_mask"])
                scaled = logits / temp_col
                lp, _, _ = masked_log_probs_and_entropy(scaled, data["cand_mask"])
                start_lp = lp.gather(1, data["chosen_idx"].unsqueeze(1)).squeeze(1)

                # Precompute frozen anchor log-probs ONCE on unscaled T=1.0 logits (never temp-inflated!)
                anc_lp_all: Optional[torch.Tensor] = None
                if anchor is not None and kl_coef > 0.0:
                    anc_l, _ = anchor(data["hook_id"], data["s"], data["base_scores"], data["cands"], data["cand_mask"])
                    anc_lp_all = F.log_softmax(anc_l.float().masked_fill(~data["cand_mask"], -1e9), dim=-1)

                raw_is = torch.exp(torch.clamp(start_lp - data["behav_log_prob"], -10.0, 10.0))
                rho = torch.clamp(raw_is, max=clip_rho)
                rho_v = torch.clamp(raw_is, max=1.0)
                raw_td = data["returns"] - old_v
                v_target = old_v + rho_v * raw_td
                # Standardize unmultiplied (returns - old_v) BEFORE multiplying by rho so IS weights
                # are never divided out or distorted by std normalization!
                hook_w: Optional[torch.Tensor] = None
                if model.num_hooks > 1:
                    adv_std = torch.zeros_like(raw_td)
                    hook_w = torch.ones(n, dtype=torch.float32, device=dev)
                    counts_h = torch.bincount(data["hook_id"], minlength=model.num_hooks).cpu().tolist()
                    active_hooks = sum(1 for c in counts_h if c > 0)
                    for h, cnt_h in enumerate(counts_h):
                        if cnt_h > 1:
                            m_h = data["hook_id"] == h
                            v_h = raw_td[m_h]
                            adv_std[m_h] = (v_h - v_h.mean()) / (v_h.std(unbiased=False) + 1e-6)
                        elif cnt_h == 1:
                            adv_std[data["hook_id"] == h] = 0.0
                    if active_hooks > 1:
                        for h, cnt_h in enumerate(counts_h):
                            if cnt_h > 0:
                                hook_w[data["hook_id"] == h] = float(n) / float(active_hooks * cnt_h)
                else:
                    adv_std = (raw_td - raw_td.mean()) / (raw_td.std(unbiased=False) + 1e-6) if n > 1 else raw_td
                adv = rho * adv_std

            ep_kl_t = torch.zeros((), dtype=torch.float32, device=dev)
            ep_clip_t = torch.zeros((), dtype=torch.float32, device=dev)
            n_batches = 0
            minor_actor_params = model.actor_parameters()
            minor_critic_params = model.critic_parameters()
            all_minor_params = list(model.parameters())
            minor_epochs = min(2, max(1, int(self.args.minor_epochs)))
            max_minor_steps = max(256, minor_epochs * ((n + bs - 1) // bs))
            minor_target_kl = float(getattr(self.args, "target_kl", 0.025))
            minor_max_gn = float(self.args.max_grad_norm)
            minor_max_cgn = float(self.args.max_critic_grad_norm)
            minor_nonfinite = False
            minor_early_stop = False
            ep_nonfinite_t = torch.zeros((), dtype=torch.bool, device=dev)
            use_minor_hl = bool(getattr(model, "use_hl_gauss", False))
            # Precompute HL-Gauss target distributions ONCE before minor PPO epochs (zero redundant erf per mb!)
            v_target_hl_probs: Optional[torch.Tensor] = (
                role_hl_gauss_targets(v_target, model.value_head.supports, model.value_head.hl_sigma)
                if use_minor_hl
                else None
            )
            ep_snap: Optional[Tuple[List[torch.Tensor], List[Dict[torch.nn.Parameter, Dict[str, Any]]]]] = None

            for _ in range(minor_epochs):
                if n_batches >= max_minor_steps or minor_nonfinite or minor_early_stop:
                    break
                ep_snap = _snapshot_model_and_optimizers(all_minor_params, (optimizer,), buf=ep_snap)
                ep_nonfinite_t.zero_()
                model.train()
                perm = torch.randperm(n, device=dev)
                epoch_approx_kl_t = torch.zeros((), dtype=torch.float32, device=dev)
                epoch_steps = 0
                starts = list(range(0, n, bs))
                for st in starts:
                    if n_batches >= max_minor_steps:
                        break
                    idx = perm[st : st + bs]
                    optimizer.zero_grad(set_to_none=True)
                    minor_amp_ctx = (
                        torch.amp.autocast("cuda", dtype=torch.bfloat16)
                        if (self.use_amp_minor and dev.type == "cuda")
                        else contextlib.nullcontext()
                    )
                    with minor_amp_ctx:
                        if use_minor_hl:
                            logits, v_pred, v_logits = model(
                                data["hook_id"][idx], data["s"][idx], data["base_scores"][idx],
                                data["cands"][idx], data["cand_mask"][idx],
                                return_value_logits=True,
                            )
                        else:
                            logits, v_pred = model(
                                data["hook_id"][idx], data["s"][idx], data["base_scores"][idx],
                                data["cands"][idx], data["cand_mask"][idx],
                            )
                            v_logits = None
                    mask_mb = data["cand_mask"][idx]
                    logits_f = logits.float()
                    scaled = logits_f / temp_col[idx]
                    behav_log_p, _, _ = masked_log_probs_and_entropy(scaled, mask_mb)
                    new_lp = behav_log_p.gather(1, data["chosen_idx"][idx].unsqueeze(1)).squeeze(1)
                    raw_log_p, raw_probs, ent = masked_log_probs_and_entropy(logits_f, mask_mb)

                    log_ratio = new_lp - start_lp[idx]
                    ratio = torch.exp(torch.clamp(log_ratio, -10.0, 10.0))
                    surr1 = ratio * adv[idx]
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv[idx]
                    pi_elem = -torch.min(surr1, surr2)
                    if use_minor_hl and v_logits is not None and v_target_hl_probs is not None:
                        with torch.amp.autocast(device_type=dev.type, enabled=False):
                            v_elem = -(v_target_hl_probs[idx] * F.log_softmax(v_logits.float(), dim=-1)).sum(dim=-1)
                    else:
                        v_elem = (v_pred.float() - v_target[idx]).pow(2)
                    if hook_w is not None:
                        w_mb = hook_w[idx]
                        w_sum = w_mb.sum().clamp(min=1e-6)
                        pi_loss = (w_mb * pi_elem).sum() / w_sum
                        v_loss = (w_mb * v_elem).sum() / w_sum
                        ent_mean = (w_mb * ent).sum() / w_sum
                    else:
                        w_mb = None
                        w_sum = None
                        pi_loss = pi_elem.mean()
                        v_loss = v_elem.mean()
                        ent_mean = ent.mean()

                    kl_val = torch.zeros((), dtype=torch.float32, device=dev)
                    if anc_lp_all is not None and kl_coef > 0.0:
                        kl_elem = masked_kl_div(raw_log_p, raw_probs, anc_lp_all[idx], mask_mb)
                        if w_mb is not None and w_sum is not None:
                            kl_val = (w_mb * kl_elem).sum() / w_sum
                        else:
                            kl_val = kl_elem.mean()

                    loss = pi_loss + vf_coef * v_loss - ent_coef * ent_mean + kl_coef * kl_val
                    loss.backward()
                    gn_a_t = torch.nn.utils.clip_grad_norm_(minor_actor_params, minor_max_gn)
                    gn_c_t = torch.nn.utils.clip_grad_norm_(minor_critic_params, minor_max_cgn)
                    with torch.no_grad():
                        ep_nonfinite_t |= ~(
                            torch.isfinite(loss.detach().float())
                            & torch.isfinite(torch.as_tensor(gn_a_t, dtype=torch.float32, device=dev))
                            & torch.isfinite(torch.as_tensor(gn_c_t, dtype=torch.float32, device=dev))
                        )
                    optimizer.step()
                    with torch.no_grad():
                        model.beta.clamp_(0.5, 1.5)
                        ep_clip_t += ((ratio - 1.0).abs() > clip_eps).float().mean()
                        ep_kl_t += kl_val.detach().float()
                        approx_kl_mb = ((ratio - 1.0) - log_ratio).mean().detach().float()
                        epoch_approx_kl_t += approx_kl_mb
                    n_batches += 1
                    epoch_steps += 1

                # Single combined sync per epoch for nonfinite + target_kl early stop
                ep_akl_v, ep_nf_v = torch.stack([epoch_approx_kl_t, ep_nonfinite_t.float()]).cpu().tolist()
                if ep_nf_v > 0.0:
                    _restore_model_and_optimizers(all_minor_params, (optimizer,), ep_snap)
                    optimizer.zero_grad(set_to_none=True)
                    minor_nonfinite = True
                    break
                if minor_target_kl > 0.0 and epoch_steps > 0 and (ep_akl_v / epoch_steps) > minor_target_kl * 1.5:
                    minor_early_stop = True

            params_finite = bool(torch.stack([torch.isfinite(p).all() for p in all_minor_params]).all().item())
            if minor_nonfinite or not params_finite:
                _log(f"[{role}] WARNING: non-finite loss/grad/weights detected; rolled back & aborting weight publish")
                return

            ep_kl, ep_clip, mean_ret = torch.stack([ep_kl_t, ep_clip_t, data["returns"].mean().float()]).cpu().tolist()

            model.eval()
            with torch.no_grad():
                _, post_v = model(data["hook_id"], data["s"], data["base_scores"], data["cands"], data["cand_mask"])
            ev = explained_variance(post_v.float(), data["returns"])

            self._update_ema(role, model)
            entry = self._publish_role_weights(role)
            denom = max(n_batches, 1)
            with self._metrics_lock:
                rm = self._role_metrics[role]
                rm["updates"] += 1
                rm["steps"] += n
                rm["ev"] = round(ev, 4)
                rm["kl"] = round(ep_kl / denom, 5)
                rm["clip"] = round(ep_clip / denom, 4)
                rm["mean_ret"] = round(mean_ret, 4)
                upds = rm["updates"]
            _log(f"[{role}] published {entry.policy_id} (upd={upds}, steps={n}, ev={ev:.3f}, ret={mean_ret:+.3f})")

    # -- 3 Concurrent Learner Loops (with clean 2x sample reuse / replay mixing) --
    @staticmethod
    def _mix_fresh_and_replay(ring_snap: Sequence[Any], fresh_count: int, min_b: int) -> Tuple[List[Any], int]:
        """Take up to `min_b` fresh games plus up to 1x replay games from older ring entries (2x reuse)."""
        fresh_take = min(len(ring_snap), max(min_b, min(fresh_count, min_b)))
        fresh_items = list(ring_snap[-fresh_take:])
        older_items = list(ring_snap[:-fresh_take]) if fresh_take < len(ring_snap) else []
        replay_take = min(len(older_items), fresh_take)
        replay_items = random.sample(older_items, replay_take) if replay_take > 0 else []
        return replay_items + fresh_items, fresh_take

    def _major_learner_loop(self) -> None:
        min_b = max(1, int(self.args.min_batch_games))
        max_games = max(min_b, int(getattr(self.args, "max_major_batch_games", 64)))
        while not self._stop_event.is_set():
            batch: List[ParsedGame] = []
            ring_snap: List[ParsedGame] = []
            with self._major_cond:
                while not self._stop_event.is_set() and len(self._major_fresh_queue) < min_b:
                    self._flush_timed_out_fork_groups_locked(time.time())
                    if len(self._major_fresh_queue) >= min_b:
                        break
                    self._major_cond.wait(timeout=0.25)
                if self._stop_event.is_set():
                    break
                if len(self._major_fresh_queue) >= min_b:
                    cur_ver = self.pools["major"].get_latest_version()
                    # FIFO fresh pop (guaranteed-once) + keep complete K-branch fork groups atomic!
                    fresh_take = min(min_b, len(self._major_fresh_queue))
                    raw_fresh = [self._major_fresh_queue.popleft() for _ in range(fresh_take)]
                    if raw_fresh:
                        tail_gid = getattr(raw_fresh[-1], "fork_group_id", None)
                        while tail_gid and self._major_fresh_queue and getattr(self._major_fresh_queue[0], "fork_group_id", None) == tail_gid:
                            raw_fresh.append(self._major_fresh_queue.popleft())
                    self._major_fresh = len(self._major_fresh_queue)
                    fresh_items = [
                        g for g in raw_fresh
                        if int(getattr(g, "policy_version", 0)) >= 0
                        and (cur_ver - int(getattr(g, "policy_version", 0))) <= self.max_policy_lag
                    ]
                    dropped_fresh = len(raw_fresh) - len(fresh_items)
                    if dropped_fresh > 0:
                        self._major_dropped_lag += dropped_fresh
                    if fresh_items:
                        ring_snap = list(self._major_ring)
                        fresh_ids = {id(g) for g in fresh_items}
                        older_items = [
                            g for g in ring_snap
                            if id(g) not in fresh_ids
                            and int(getattr(g, "policy_version", 0)) >= 0
                            and (cur_ver - int(getattr(g, "policy_version", 0))) <= self.max_policy_lag
                        ]
                        replay_cap = max(0, max_games - len(fresh_items))
                        target_replay = int(round(self.replay_ratio * float(len(fresh_items))))
                        replay_budget = min(len(older_items), target_replay, replay_cap)
                        # Sample older items while keeping any fork_group_id siblings atomic
                        older_units: List[List[Any]] = []
                        older_fg_map: Dict[str, List[Any]] = {}
                        for og in older_items:
                            og_gid = getattr(og, "fork_group_id", None)
                            if og_gid:
                                older_fg_map.setdefault(str(og_gid), []).append(og)
                            else:
                                older_units.append([og])
                        for fg_list in older_fg_map.values():
                            if len(fg_list) >= 2:
                                older_units.append(fg_list)
                        random.shuffle(older_units)
                        replay_items: List[Any] = []
                        for unit in older_units:
                            if len(replay_items) + len(unit) <= replay_budget:
                                replay_items.extend(unit)
                            if len(replay_items) >= replay_budget:
                                break
                        batch = replay_items + fresh_items
            if batch:
                try:
                    self._run_major_update(batch, ring_snap)
                except Exception as exc:
                    import traceback
                    _log(f"[major] update error: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")

    def _can_step_minor_role(self, role: str) -> bool:
        """Cap CS & Barbarian update cadence at <= 1x Major updates (prevent Wave 1 56-vs-4 starvation)."""
        if not self.cap_minor_cadence:
            return True
        with self._metrics_lock:
            maj_upds = int(self._role_metrics["major"]["updates"])
            role_upds = int(self._role_metrics[role]["updates"])
        return role_upds < max(1, maj_upds)

    def _cs_learner_loop(self) -> None:
        min_b = max(1, int(self.args.minor_min_batch_games))
        while not self._stop_event.is_set():
            batch: List[ParsedRoleStream] = []
            with self._cs_cond:
                while not self._stop_event.is_set() and (
                    len(self._cs_fresh_queue) < min_b or not self._can_step_minor_role("citystate")
                ):
                    self._cs_cond.wait(timeout=0.25)
                if self._stop_event.is_set():
                    break
                if len(self._cs_fresh_queue) >= min_b and self._can_step_minor_role("citystate"):
                    cur_ver = self.pools["citystate"].get_latest_version()
                    fresh_take = min(min_b, len(self._cs_fresh_queue))
                    fresh_items = [self._cs_fresh_queue.popleft() for _ in range(fresh_take)]
                    self._cs_fresh = len(self._cs_fresh_queue)
                    fresh_items = [
                        s for s in fresh_items
                        if s.policy_version >= 0 and (cur_ver - s.policy_version) <= self.max_policy_lag
                    ]
                    if fresh_items:
                        fresh_ids = {id(s) for s in fresh_items}
                        eligible_replay = [
                            s for s in self._cs_ring
                            if id(s) not in fresh_ids
                            and s.policy_version >= 0
                            and (cur_ver - s.policy_version) <= self.max_policy_lag
                        ]
                        replay_take = min(len(eligible_replay), len(fresh_items))
                        replay_items = random.sample(eligible_replay, replay_take) if replay_take > 0 else []
                        batch = replay_items + fresh_items
            if batch:
                try:
                    self._run_minor_update("citystate", self.cs_model, self.cs_anchor, self.cs_optimizer, batch)
                except Exception as exc:
                    _log(f"[citystate] update error: {exc}")
                self._stop_event.wait(timeout=0.15)

    def _barb_learner_loop(self) -> None:
        min_b = max(1, int(self.args.minor_min_batch_games))
        while not self._stop_event.is_set():
            batch: List[ParsedRoleStream] = []
            with self._barb_cond:
                while not self._stop_event.is_set() and (
                    len(self._barb_fresh_queue) < min_b or not self._can_step_minor_role("barbarian")
                ):
                    self._barb_cond.wait(timeout=0.25)
                if self._stop_event.is_set():
                    break
                if len(self._barb_fresh_queue) >= min_b and self._can_step_minor_role("barbarian"):
                    cur_ver = self.pools["barbarian"].get_latest_version()
                    fresh_take = min(min_b, len(self._barb_fresh_queue))
                    fresh_items = [self._barb_fresh_queue.popleft() for _ in range(fresh_take)]
                    self._barb_fresh = len(self._barb_fresh_queue)
                    fresh_items = [
                        s for s in fresh_items
                        if s.policy_version >= 0 and (cur_ver - s.policy_version) <= self.max_policy_lag
                    ]
                    if fresh_items:
                        fresh_ids = {id(s) for s in fresh_items}
                        eligible_replay = [
                            s for s in self._barb_ring
                            if id(s) not in fresh_ids
                            and s.policy_version >= 0
                            and (cur_ver - s.policy_version) <= self.max_policy_lag
                        ]
                        replay_take = min(len(eligible_replay), len(fresh_items))
                        replay_items = random.sample(eligible_replay, replay_take) if replay_take > 0 else []
                        batch = replay_items + fresh_items
            if batch:
                try:
                    self._run_minor_update("barbarian", self.barb_model, self.barb_anchor, self.barb_optimizer, batch)
                except Exception as exc:
                    _log(f"[barbarian] update error: {exc}")
                self._stop_event.wait(timeout=0.15)

    def _can_step_coupled_role(self, role: str) -> bool:
        """Sync cadence: when --cap-minor-cadence is set, cap tactical/diplo/civics at <= 1.25x Major updates (else 2x)."""
        with self._metrics_lock:
            maj_upds = int(self._role_metrics["major"]["updates"])
            role_upds = int(self._role_metrics[role]["updates"])
        if self.cap_minor_cadence:
            return role_upds < max(1, int(math.floor(1.25 * maj_upds)))
        return role_upds < 2 * max(1, maj_upds)

    def _run_tactical_update(self, streams: Sequence[ParsedTacticalStream]) -> None:
        stream_specs = [
            (
                st.raw_bytes,
                dict(st.player_r_win) if st.player_r_win else {},
                dict(st.cities_captured) if st.cities_captured else {},
                dict(st.cities_lost) if st.cities_lost else {},
                int(getattr(st, "major_mask", -1)),
            )
            for st in streams
            if st.raw_bytes and st.num_records > 0
        ]
        if not stream_specs:
            return
        max_recs = 16384
        # Offload & parallelize TTR1 parse + reward + collation across ProcessPool workers before awaiting .result()
        try:
            max_w = max(1, int(getattr(self._parse_pool, "_max_workers", 4) or 4))
            n_chunks = min(len(stream_specs), max_w)
            if n_chunks > 1:
                chunk_sz = (len(stream_specs) + n_chunks - 1) // n_chunks
                futs = [
                    self._parse_pool.submit(
                        _parse_and_collate_tactical_worker,
                        stream_specs[i : i + chunk_sz],
                        max_recs,
                    )
                    for i in range(0, len(stream_specs), chunk_sz)
                ]
                batch_np = _merge_tactical_parts_np([f.result() for f in futs], max_recs=max_recs)
            else:
                batch_np = self._parse_pool.submit(_parse_and_collate_tactical_worker, stream_specs, max_recs).result()
        except RuntimeError:
            batch_np = _parse_and_collate_tactical_worker(stream_specs, max_recs)
        if batch_np is None or int(batch_np["hook_ids"].shape[0]) == 0:
            return
        with self._minor_gpu_lock:
            metrics = _ppo_update_tactical_fast(
                self.tact_model,
                batch_np,
                self.tact_trainer.opt_actor,
                self.tact_trainer.opt_critic,
                self.tact_trainer.cfg,
                self.minor_device,
                unscaled_kl_ent=True,
                use_amp=self.use_amp_minor,
                clip_rho=float(self.args.clip_rho),
            )
            self._update_ema("tactical", self.tact_model)
            entry = self._publish_role_weights("tactical")
        n = int(metrics.get("num_records", batch_np["hook_ids"].shape[0]))
        m_rew = float(metrics.get("mean_reward", 0.0))
        kl_r3 = float(metrics.get("kl_r3", 0.0))
        ent = float(metrics.get("entropy", 0.0))
        with self._metrics_lock:
            rm = self._role_metrics["tactical"]
            rm["updates"] += 1
            rm["steps"] += n
            rm["mean_rew"] = round(m_rew, 4)
            rm["kl_r3"] = round(kl_r3, 5)
            rm["entropy"] = round(ent, 4)
            upds = rm["updates"]
        _log(f"[tactical] published {entry.policy_id} (upd={upds}, steps={n}, rew={m_rew:+.3f}, kl_r3={kl_r3:.4f}, ent={ent:.3f})")

    def _run_diplo_update(self, streams: Sequence[ParsedDiploStream]) -> None:
        # Cap at max_recs by keeping whole recent episodes (never stride mid-trajectory so GAE stays intact).
        # Offload lazy raw_bytes decoding + compute_diplo_rewards + collation into ProcessPoolExecutor (zero main GIL!).
        max_recs = 16384
        kept_streams: List[ParsedDiploStream] = []
        kept_count = 0
        for st in reversed(streams):
            st_len = int(st.num_records)
            if st_len <= 0 or not st.raw_bytes:
                continue
            if kept_streams and kept_count + st_len > max_recs:
                break
            kept_streams.append(st)
            kept_count += st_len
        kept_streams.reverse()
        if not kept_streams:
            return
        stream_specs = [
            (
                st.raw_bytes,
                st.match_id or "<bytes>",
                dict(st.player_r_win) if st.player_r_win else {},
                int(getattr(st, "major_mask", -1)),
            )
            for st in kept_streams
        ]
        horizon_t = int(getattr(self.diplo_ppo_cfg, "horizon_turns", 25))
        try:
            max_w = max(1, int(getattr(self._parse_pool, "_max_workers", 4) or 4))
            n_chunks = min(len(stream_specs), max_w)
            if n_chunks > 1:
                chunk_sz = (len(stream_specs) + n_chunks - 1) // n_chunks
                futs = [
                    self._parse_pool.submit(
                        _parse_and_collate_diplo_worker,
                        stream_specs[i : i + chunk_sz],
                        horizon_t,
                    )
                    for i in range(0, len(stream_specs), chunk_sz)
                ]
                batch_np = _merge_bucketed_diplo_or_civics_parts([f.result() for f in futs])
            else:
                batch_np = self._parse_pool.submit(_parse_and_collate_diplo_worker, stream_specs, horizon_t).result()
        except RuntimeError:
            batch_np = _parse_and_collate_diplo_worker(stream_specs, horizon_t)
        if batch_np is None or int(batch_np["hook_id"].shape[0]) == 0:
            return
        diplo_kl_coef = float(getattr(self.args, "diplo_kl_coef", 0.03))
        with self._minor_gpu_lock:
            metrics = _ppo_update_diplo_or_civics_fast(
                self.diplo_model,
                batch_np,
                self.diplo_actor_opt,
                self.diplo_critic_opt,
                cfg=self.diplo_ppo_cfg,
                device=self.minor_device,
                anchor=self.diplo_anchor,
                kl_coef=diplo_kl_coef,
                unscaled_kl_ent=True,
                use_amp=self.use_amp_minor,
                clip_rho=float(self.args.clip_rho),
            )
            with torch.no_grad():
                self.diplo_model.beta.clamp_(0.08, 0.80)
            self._update_ema("diplo", self.diplo_model)
            entry = self._publish_role_weights("diplo")
        n = int(batch_np["hook_id"].shape[0])
        m_rew = float(metrics.get("mean_reward", 0.0))
        akl = float(metrics.get("approx_kl", 0.0))
        kl_anc = float(metrics.get("kl_anchor", 0.0))
        ent = float(metrics.get("entropy", 0.0))
        with self._metrics_lock:
            rm = self._role_metrics["diplo"]
            rm["updates"] += 1
            rm["steps"] += n
            rm["mean_rew"] = round(m_rew, 4)
            rm["approx_kl"] = round(akl, 5)
            rm["kl_anchor"] = round(kl_anc, 5)
            rm["entropy"] = round(ent, 4)
            upds = rm["updates"]
        _log(
            f"[diplo] published {entry.policy_id} "
            f"(upd={upds}, steps={n}, rew={m_rew:+.3f}, kl={akl:.4f}, kl_anc={kl_anc:.4f}, ent={ent:.3f})"
        )

    def _tact_learner_loop(self) -> None:
        min_b = max(1, int(self.args.tact_min_batch_games))
        while not self._stop_event.is_set():
            batch: List[ParsedTacticalStream] = []
            with self._tact_cond:
                while not self._stop_event.is_set() and (
                    self._tact_fresh < min_b or not self._can_step_coupled_role("tactical")
                ):
                    self._tact_cond.wait(timeout=0.25)
                if self._stop_event.is_set():
                    break
                if self._tact_fresh >= min_b and self._can_step_coupled_role("tactical"):
                    cur_ver = self.pools["tactical"].get_latest_version()
                    ring_snap = [
                        s for s in self._tact_ring
                        if s.policy_version >= 0 and (cur_ver - s.policy_version) <= self.max_policy_lag
                    ]
                    self._tact_fresh = min(self._tact_fresh, len(ring_snap))
                    if ring_snap and self._tact_fresh > 0:
                        batch, consumed = self._mix_fresh_and_replay(ring_snap, self._tact_fresh, min_b)
                        self._tact_fresh = max(0, self._tact_fresh - consumed)
                    else:
                        self._tact_fresh = 0
            if batch:
                try:
                    self._run_tactical_update(batch)
                except Exception as exc:
                    _log(f"[tactical] update error: {exc}")

    def _diplo_learner_loop(self) -> None:
        min_b = max(1, int(self.args.diplo_min_batch_games))
        while not self._stop_event.is_set():
            batch: List[ParsedDiploStream] = []
            with self._diplo_cond:
                while not self._stop_event.is_set() and (
                    self._diplo_fresh < min_b or not self._can_step_coupled_role("diplo")
                ):
                    self._diplo_cond.wait(timeout=0.25)
                if self._stop_event.is_set():
                    break
                if self._diplo_fresh >= min_b and self._can_step_coupled_role("diplo"):
                    cur_ver = self.pools["diplo"].get_latest_version()
                    ring_snap = [
                        s for s in self._diplo_ring
                        if s.policy_version >= 0 and (cur_ver - s.policy_version) <= self.max_policy_lag
                    ]
                    self._diplo_fresh = min(self._diplo_fresh, len(ring_snap))
                    if ring_snap and self._diplo_fresh > 0:
                        batch, consumed = self._mix_fresh_and_replay(ring_snap, self._diplo_fresh, min_b)
                        self._diplo_fresh = max(0, self._diplo_fresh - consumed)
                    else:
                        self._diplo_fresh = 0
            if batch:
                try:
                    self._run_diplo_update(batch)
                except Exception as exc:
                    _log(f"[diplo] update error: {exc}")

    def _run_civics_update(self, streams: Sequence[ParsedCivicsStream]) -> None:
        # Cap at max_recs by keeping whole recent episodes (never stride mid-trajectory so GAE stays intact).
        # Offload lazy raw_bytes decoding + compute_civics_rewards + collation into ProcessPoolExecutor (zero main GIL!).
        max_recs = 16384
        kept_streams: List[ParsedCivicsStream] = []
        kept_count = 0
        for st in reversed(streams):
            st_len = int(st.num_records)
            if st_len <= 0 or not st.raw_bytes:
                continue
            if kept_streams and kept_count + st_len > max_recs:
                break
            kept_streams.append(st)
            kept_count += st_len
        kept_streams.reverse()
        if not kept_streams:
            return
        stream_specs = [
            (
                st.raw_bytes,
                st.match_id or "",
                dict(st.player_r_win) if st.player_r_win else {},
                int(getattr(st, "major_mask", -1)),
            )
            for st in kept_streams
        ]
        horizon_t = int(getattr(self.civics_ppo_cfg, "horizon_turns", 30))
        try:
            max_w = max(1, int(getattr(self._parse_pool, "_max_workers", 4) or 4))
            n_chunks = min(len(stream_specs), max_w)
            if n_chunks > 1:
                chunk_sz = (len(stream_specs) + n_chunks - 1) // n_chunks
                futs = [
                    self._parse_pool.submit(
                        _parse_and_collate_civics_worker,
                        stream_specs[i : i + chunk_sz],
                        horizon_t,
                    )
                    for i in range(0, len(stream_specs), chunk_sz)
                ]
                batch_np = _merge_bucketed_diplo_or_civics_parts([f.result() for f in futs])
            else:
                batch_np = self._parse_pool.submit(_parse_and_collate_civics_worker, stream_specs, horizon_t).result()
        except RuntimeError:
            batch_np = _parse_and_collate_civics_worker(stream_specs, horizon_t)
        if batch_np is None or int(batch_np["hook_id"].shape[0]) == 0:
            return
        civics_kl_coef = float(getattr(self.args, "civics_kl_coef", 0.02))
        with self._minor_gpu_lock:
            metrics = _ppo_update_diplo_or_civics_fast(
                self.civics_model,
                batch_np,
                self.civics_actor_opt,
                self.civics_critic_opt,
                cfg=self.civics_ppo_cfg,
                device=self.minor_device,
                anchor=self.civics_anchor,
                kl_coef=civics_kl_coef,
                unscaled_kl_ent=True,
                use_amp=self.use_amp_minor,
                clip_rho=float(self.args.clip_rho),
            )
            with torch.no_grad():
                self.civics_model.beta.clamp_(0.08, 0.80)
            self._update_ema("civics", self.civics_model)
            entry = self._publish_role_weights("civics")
        n = int(batch_np["hook_id"].shape[0])
        m_rew = float(metrics.get("mean_reward", 0.0))
        akl = float(metrics.get("approx_kl", 0.0))
        kl_anc = float(metrics.get("kl_anchor", 0.0))
        ent = float(metrics.get("entropy", 0.0))
        with self._metrics_lock:
            rm = self._role_metrics["civics"]
            rm["updates"] += 1
            rm["steps"] += n
            rm["mean_rew"] = round(m_rew, 4)
            rm["approx_kl"] = round(akl, 5)
            rm["kl_anchor"] = round(kl_anc, 5)
            rm["entropy"] = round(ent, 4)
            upds = rm["updates"]
        _log(
            f"[civics] published {entry.policy_id} "
            f"(upd={upds}, steps={n}, rew={m_rew:+.3f}, kl={akl:.4f}, kl_anc={kl_anc:.4f}, ent={ent:.3f})"
        )

    def _civics_learner_loop(self) -> None:
        min_b = max(1, int(getattr(self.args, "civics_min_batch_games", 64)))
        while not self._stop_event.is_set():
            batch: List[ParsedCivicsStream] = []
            with self._civics_cond:
                while not self._stop_event.is_set() and (
                    self._civics_fresh < min_b or not self._can_step_coupled_role("civics")
                ):
                    self._civics_cond.wait(timeout=0.25)
                if self._stop_event.is_set():
                    break
                if self._civics_fresh >= min_b and self._can_step_coupled_role("civics"):
                    cur_ver = self.pools["civics"].get_latest_version()
                    ring_snap = [
                        s for s in self._civics_ring
                        if s.policy_version >= 0 and (cur_ver - s.policy_version) <= self.max_policy_lag
                    ]
                    self._civics_fresh = min(self._civics_fresh, len(ring_snap))
                    if ring_snap and self._civics_fresh > 0:
                        batch, consumed = self._mix_fresh_and_replay(ring_snap, self._civics_fresh, min_b)
                        self._civics_fresh = max(0, self._civics_fresh - consumed)
                    else:
                        self._civics_fresh = 0
            if batch:
                try:
                    self._run_civics_update(batch)
                except Exception as exc:
                    _log(f"[civics] update error: {exc}")

    def _run_econ_update(self, streams: Sequence[ParsedEconStream]) -> None:
        max_recs = 16384
        kept_streams: List[ParsedEconStream] = []
        kept_count = 0
        for st in reversed(streams):
            st_len = int(st.num_records)
            if st_len <= 0 or not st.raw_bytes:
                continue
            if kept_streams and kept_count + st_len > max_recs:
                break
            kept_streams.append(st)
            kept_count += st_len
        kept_streams.reverse()
        if not kept_streams:
            return
        stream_specs = [
            (
                st.raw_bytes,
                st.match_id or "",
                dict(st.player_r_win) if st.player_r_win else {},
                int(getattr(st, "major_mask", -1)),
            )
            for st in kept_streams
        ]
        horizon_t = int(getattr(self.econ_ppo_cfg, "horizon_turns", 25))
        try:
            max_w = max(1, int(getattr(self._parse_pool, "_max_workers", 4) or 4))
            n_chunks = min(len(stream_specs), max_w)
            if n_chunks > 1:
                chunk_sz = (len(stream_specs) + n_chunks - 1) // n_chunks
                futs = [
                    self._parse_pool.submit(
                        _parse_and_collate_econ_worker,
                        stream_specs[i : i + chunk_sz],
                        horizon_t,
                    )
                    for i in range(0, len(stream_specs), chunk_sz)
                ]
                batch_np = _merge_bucketed_diplo_or_civics_parts([f.result() for f in futs])
            else:
                batch_np = self._parse_pool.submit(_parse_and_collate_econ_worker, stream_specs, horizon_t).result()
        except RuntimeError:
            batch_np = _parse_and_collate_econ_worker(stream_specs, horizon_t)
        if batch_np is None or int(batch_np["hook_id"].shape[0]) == 0:
            return
        econ_kl_coef = float(getattr(self.args, "econ_kl_coef", 0.02))
        with self._minor_gpu_lock:
            metrics = _ppo_update_econ_fast(
                self.econ_model,
                batch_np,
                self.econ_actor_opt,
                self.econ_critic_opt,
                cfg=self.econ_ppo_cfg,
                device=self.minor_device,
                anchor=self.econ_anchor,
                kl_coef=econ_kl_coef,
                unscaled_kl_ent=True,
                use_amp=self.use_amp_minor,
                clip_rho=float(self.args.clip_rho),
            )
            with torch.no_grad():
                self.econ_model.beta.clamp_(0.08, 0.80)
            self._update_ema("econ", self.econ_model)
            entry = self._publish_role_weights("econ")
        n = int(batch_np["hook_id"].shape[0])
        m_rew = float(metrics.get("mean_reward", 0.0))
        akl = float(metrics.get("approx_kl", 0.0))
        kl_anc = float(metrics.get("kl_anchor", 0.0))
        ent = float(metrics.get("entropy", 0.0))
        with self._metrics_lock:
            rm = self._role_metrics["econ"]
            rm["updates"] += 1
            rm["steps"] += n
            rm["mean_rew"] = round(m_rew, 4)
            rm["approx_kl"] = round(akl, 5)
            rm["kl_anchor"] = round(kl_anc, 5)
            rm["entropy"] = round(ent, 4)
            upds = rm["updates"]
        _log(
            f"[econ] published {entry.policy_id} "
            f"(upd={upds}, steps={n}, rew={m_rew:+.3f}, kl={akl:.4f}, kl_anc={kl_anc:.4f}, ent={ent:.3f})"
        )

    def _econ_learner_loop(self) -> None:
        min_b = max(1, int(getattr(self.args, "econ_min_batch_games", 32)))
        while not self._stop_event.is_set():
            batch: List[ParsedEconStream] = []
            with self._econ_cond:
                while not self._stop_event.is_set() and (
                    self._econ_fresh < min_b or not self._can_step_coupled_role("econ")
                ):
                    self._econ_cond.wait(timeout=0.25)
                if self._stop_event.is_set():
                    break
                if self._econ_fresh >= min_b and self._can_step_coupled_role("econ"):
                    cur_ver = self.pools["econ"].get_latest_version()
                    ring_snap = [
                        s for s in self._econ_ring
                        if s.policy_version >= 0 and (cur_ver - s.policy_version) <= self.max_policy_lag
                    ]
                    self._econ_fresh = min(self._econ_fresh, len(ring_snap))
                    if ring_snap and self._econ_fresh > 0:
                        batch, consumed = self._mix_fresh_and_replay(ring_snap, self._econ_fresh, min_b)
                        self._econ_fresh = max(0, self._econ_fresh - consumed)
                    else:
                        self._econ_fresh = 0
            if batch:
                try:
                    self._run_econ_update(batch)
                except Exception as exc:
                    _log(f"[econ] update error: {exc}")

    # -- Spot VM Checkpoint Save & Automatic Resume -------------------------
    @staticmethod
    def _export_ema_cvnn_from_cpu_sd(
        ema_sd_cpu: Dict[str, torch.Tensor],
        live_sd_cpu: Dict[str, torch.Tensor],
        model_factory: Any,
        serializer: Any,
        out_path: Path,
    ) -> None:
        full_sd = dict(live_sd_cpu)
        for k, v in ema_sd_cpu.items():
            full_sd[k] = v
        tmp_model = model_factory()
        tmp_model.load_state_dict(full_sd)
        tmp_model.eval()
        _atomic_write_bytes(out_path, serializer(tmp_model))

    def _snapshot_checkpoint_payload(self) -> Dict[str, Any]:
        """Fast (<50 ms) CPU-cloned snapshot of all models, optimizers, EMAs & metadata."""
        pt_files: List[Tuple[str, Dict[str, Any]]] = []
        ema_exports: List[Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Any, Any, Path]] = []

        with self._major_gpu_lock:
            major_model_cpu = _cpu_clone_state(self._major_raw_model.state_dict())
            pt_files.append((
                "major_latest.pt",
                {
                    "arch": self.arch,
                    "model": major_model_cpu,
                    "actor_optimizer": _cpu_clone_state(self.major_actor_optimizer.state_dict()),
                    "critic_optimizer": _cpu_clone_state(self.major_critic_optimizer.state_dict()),
                },
            ))
            if self.major_anchor is not None and not (self.ckpt_dir / "major_anchor.pt").exists():
                pt_files.append((
                    "major_anchor.pt",
                    {
                        "arch": self.arch,
                        "model": _cpu_clone_state(self.major_anchor.state_dict()),
                    },
                ))
            if self.ema_tau > 0.0 and self._major_ema is not None:
                with self._ema_lock:
                    major_ema_cpu = _cpu_clone_state(self._major_ema)
                    major_ema_upds = self._ema_updates["major"]
                pt_files.append((
                    "major_ema.pt",
                    {
                        "arch": self.arch,
                        "model": major_ema_cpu,
                        "ema_tau": self.ema_tau,
                        "ema_updates": major_ema_upds,
                    },
                ))
                ema_exports.append((
                    major_ema_cpu,
                    major_model_cpu,
                    self._make_major_model,
                    self._serialize_major_cvnn_bytes,
                    self.work_dir / "policy_major_ema.cvnn",
                ))

        with self._minor_gpu_lock:
            cs_model_cpu = _cpu_clone_state(self.cs_model.state_dict())
            pt_files.append((
                "citystate_latest.pt",
                {
                    "model": cs_model_cpu,
                    "optimizer": _cpu_clone_state(self.cs_optimizer.state_dict()),
                },
            ))
            barb_model_cpu = _cpu_clone_state(self.barb_model.state_dict())
            pt_files.append((
                "barbarian_latest.pt",
                {
                    "model": barb_model_cpu,
                    "optimizer": _cpu_clone_state(self.barb_optimizer.state_dict()),
                },
            ))
            if self.ema_tau > 0.0 and self._cs_ema is not None:
                with self._ema_lock:
                    cs_ema_cpu = _cpu_clone_state(self._cs_ema)
                    cs_ema_upds = self._ema_updates["citystate"]
                pt_files.append((
                    "citystate_ema.pt",
                    {
                        "model": cs_ema_cpu,
                        "ema_tau": self.ema_tau,
                        "ema_updates": cs_ema_upds,
                    },
                ))
                ema_exports.append((
                    cs_ema_cpu,
                    cs_model_cpu,
                    lambda: CityStatePolicyNet(init_beta=float(self.args.minor_init_beta), use_hl_gauss=self.use_hl_gauss),
                    serialize_cvnn_role_bytes,
                    self.work_dir / "policy_citystate_ema.cvnn",
                ))
            if self.ema_tau > 0.0 and self._barb_ema is not None:
                with self._ema_lock:
                    barb_ema_cpu = _cpu_clone_state(self._barb_ema)
                    barb_ema_upds = self._ema_updates["barbarian"]
                pt_files.append((
                    "barbarian_ema.pt",
                    {
                        "model": barb_ema_cpu,
                        "ema_tau": self.ema_tau,
                        "ema_updates": barb_ema_upds,
                    },
                ))
                ema_exports.append((
                    barb_ema_cpu,
                    barb_model_cpu,
                    lambda: BarbarianPolicyNet(init_beta=float(self.args.minor_init_beta), use_hl_gauss=self.use_hl_gauss),
                    serialize_cvnn_role_bytes,
                    self.work_dir / "policy_barbarian_ema.cvnn",
                ))
            if self.enable_all5:
                tact_model_cpu = _cpu_clone_state(self.tact_model.state_dict())
                pt_files.append((
                    "tactical_latest.pt",
                    {
                        "model": tact_model_cpu,
                        "opt_actor": _cpu_clone_state(self.tact_trainer.opt_actor.state_dict()),
                        "opt_critic": _cpu_clone_state(self.tact_trainer.opt_critic.state_dict()),
                    },
                ))
                diplo_model_cpu = _cpu_clone_state(self.diplo_model.state_dict())
                pt_files.append((
                    "diplo_latest.pt",
                    {
                        "model": diplo_model_cpu,
                        "opt_actor": _cpu_clone_state(self.diplo_actor_opt.state_dict()),
                        "opt_critic": _cpu_clone_state(self.diplo_critic_opt.state_dict()),
                    },
                ))
                if self.ema_tau > 0.0 and self._tact_ema is not None:
                    with self._ema_lock:
                        tact_ema_cpu = _cpu_clone_state(self._tact_ema)
                        tact_ema_upds = self._ema_updates["tactical"]
                    pt_files.append((
                        "tactical_ema.pt",
                        {
                            "model": tact_ema_cpu,
                            "ema_tau": self.ema_tau,
                            "ema_updates": tact_ema_upds,
                        },
                    ))
                    ema_exports.append((
                        tact_ema_cpu,
                        tact_model_cpu,
                        lambda: TacticalMicroNet(
                            num_hooks=self._tact_num_hooks,
                            init_beta=float(self.args.tactical_init_beta),
                            use_hl_gauss=self.use_hl_gauss,
                            d_strat=self._tact_d_strat,
                        ),
                        serialize_tactical_cvnn_bytes,
                        self.work_dir / "policy_tactical_ema.cvnn",
                    ))
                if self.ema_tau > 0.0 and self._diplo_ema is not None:
                    with self._ema_lock:
                        diplo_ema_cpu = _cpu_clone_state(self._diplo_ema)
                        diplo_ema_upds = self._ema_updates["diplo"]
                    pt_files.append((
                        "diplo_ema.pt",
                        {
                            "model": diplo_ema_cpu,
                            "ema_tau": self.ema_tau,
                            "ema_updates": diplo_ema_upds,
                        },
                    ))
                    ema_exports.append((
                        diplo_ema_cpu,
                        diplo_model_cpu,
                        lambda: DiploCollabNet(
                            num_hooks=self._diplo_num_hooks,
                            init_beta=float(self.args.diplo_init_beta),
                            use_hl_gauss=self.use_hl_gauss,
                            d_strat=self._diplo_d_strat,
                        ),
                        serialize_diplo_cvnn_bytes,
                        self.work_dir / "policy_diplo_ema.cvnn",
                    ))
            if self.enable_civics:
                civics_model_cpu = _cpu_clone_state(self.civics_model.state_dict())
                pt_files.append((
                    "civics_latest.pt",
                    {
                        "model": civics_model_cpu,
                        "opt_actor": _cpu_clone_state(self.civics_actor_opt.state_dict()),
                        "opt_critic": _cpu_clone_state(self.civics_critic_opt.state_dict()),
                    },
                ))
                if self.ema_tau > 0.0 and self._civics_ema is not None:
                    with self._ema_lock:
                        civics_ema_cpu = _cpu_clone_state(self._civics_ema)
                        civics_ema_upds = self._ema_updates["civics"]
                    pt_files.append((
                        "civics_ema.pt",
                        {
                            "model": civics_ema_cpu,
                            "ema_tau": self.ema_tau,
                            "ema_updates": civics_ema_upds,
                        },
                    ))
                    ema_exports.append((
                        civics_ema_cpu,
                        civics_model_cpu,
                        lambda: CivicsFaithNet(init_beta=float(getattr(self.args, "civics_init_beta", 0.5)), use_hl_gauss=self.use_hl_gauss),
                        serialize_civics_cvnn_bytes,
                        self.work_dir / "policy_civics_ema.cvnn",
                    ))
            if self.enable_econ:
                econ_model_cpu = _cpu_clone_state(self.econ_model.state_dict())
                pt_files.append((
                    "econ_latest.pt",
                    {
                        "model": econ_model_cpu,
                        "opt_actor": _cpu_clone_state(self.econ_actor_opt.state_dict()),
                        "opt_critic": _cpu_clone_state(self.econ_critic_opt.state_dict()),
                    },
                ))
                if self.ema_tau > 0.0 and self._econ_ema is not None:
                    with self._ema_lock:
                        econ_ema_cpu = _cpu_clone_state(self._econ_ema)
                        econ_ema_upds = self._ema_updates["econ"]
                    pt_files.append((
                        "econ_ema.pt",
                        {
                            "model": econ_ema_cpu,
                            "ema_tau": self.ema_tau,
                            "ema_updates": econ_ema_upds,
                        },
                    ))
                    ema_exports.append((
                        econ_ema_cpu,
                        econ_model_cpu,
                        lambda: EconPolicyNet(init_beta=float(getattr(self.args, "econ_init_beta", 0.5))),
                        serialize_econ_cvnn_bytes,
                        self.work_dir / "policy_econ_ema.cvnn",
                    ))

        with self._global_lock:
            g_recv, g_acc = self._games_received, self._games_accepted
        with self._screen_eval_lock:
            scr_queued = len(self._screen_eval_queue)
            scr_active = len(self._screen_eval_rounds_active)
            scr_completed = int(self._screen_eval_rounds)
            scr_best_score = round(self._screen_eval_best_score, 4) if self._screen_eval_best_version >= 0 else None
            scr_best_ver = int(self._screen_eval_best_version)
            scr_latest = dict(self._screen_eval_latest) if self._screen_eval_latest is not None else None
        with self._metrics_lock:
            rm = {k: dict(v) for k, v in self._role_metrics.items()}
        with self._match_lock:
            mc = dict(self._match_counts)
            ladder_state = {
                "rung_idx": self._handicap_rung_idx,
                "hard_outcomes": [[h, pct, w] for (h, pct, w) in self._hard_outcomes],
                "boss_raid_outcomes": [[h, pct, w] for (h, pct, w) in self._boss_raid_outcomes],
                "rung_outcomes": list(self._rung_outcomes),
                "promotions": self._rung_promotions,
                "demotions": self._rung_demotions,
            }
            fair_health_state = {
                "r3_outcomes": [float(x) for x in self._r3_outcomes],
                "r3_bt_delta": float(self._r3_bt_delta),
                "throttled": bool(self._fair_health_throttled),
                "throttled_at_upd": int(self._fair_health_throttled_at_upd),
            }
            save_pool_stats_copy = {
                str(rid): {
                    "visits": float(rec.get("visits", 0.0)),
                    "spread_ema": float(rec.get("spread_ema", 0.25)),
                    "td_err_ema": float(rec.get("td_err_ema", 0.25)),
                    "wr_ema": float(rec.get("wr_ema", 0.50)),
                }
                for rid, rec in self._save_pool_stats.items()
            }
        with self._screen_eval_lock:
            screen_eval_state = {
                "best_score": float(self._screen_eval_best_score) if self._screen_eval_best_version >= 0 else None,
                "best_version": int(self._screen_eval_best_version),
                "completed_rounds": int(self._screen_eval_rounds),
                "latest": dict(self._screen_eval_latest) if self._screen_eval_latest is not None else None,
            }
        with self._ema_lock:
            ema_upds_copy = dict(self._ema_updates)

        state = {
            "version": 1,
            "arch": self.arch,
            "saved_at": time.time(),
            "elapsed_wall_s": round(self.elapsed_wall_s(), 3),
            "adaptive_alpha_boost": float(min(0.04, max(0.0, getattr(self, "_adaptive_alpha_boost", 0.0)))),
            "games_received": g_recv,
            "games_accepted": g_acc,
            "role_metrics": rm,
            "match_counts": mc,
            "handicap_ladder": ladder_state,
            "fair_health": fair_health_state,
            "save_pool_stats": save_pool_stats_copy,
            "screening_eval": screen_eval_state,
            "ema_updates": ema_upds_copy,
            "pools": {r: p.to_metadata() for r, p in self.pools.items()},
        }
        return {
            "pt_files": pt_files,
            "ema_exports": ema_exports,
            "state_bytes": json.dumps(state, indent=2).encode("utf-8"),
        }

    def _write_checkpoint_payload(self, payload: Dict[str, Any]) -> Path:
        """Write a CPU-cloned checkpoint snapshot to disk atomically (zero GPU/live model access!)."""
        with self._ckpt_io_lock:
            for name, obj in payload["pt_files"]:
                p = self.ckpt_dir / name
                tmp = p.with_suffix(f".pt.{os.getpid()}.{threading.get_ident()}.tmp")
                torch.save(obj, tmp)
                os.replace(tmp, p)
            for ema_sd_cpu, live_sd_cpu, factory, serializer, out_path in payload["ema_exports"]:
                self._export_ema_cvnn_from_cpu_sd(ema_sd_cpu, live_sd_cpu, factory, serializer, out_path)
            state_path = self.work_dir / "coev_state.json"
            _atomic_write_bytes(state_path, payload["state_bytes"])
            return state_path

    def save_checkpoint(self, async_write: bool = False) -> Path:
        state_path = self.work_dir / "coev_state.json"
        if async_write:
            prev = self._ckpt_future
            if prev is not None and not prev.done():
                _log("[ckpt] previous async checkpoint write still in progress; skipping overlapping save")
                return state_path
            payload = self._snapshot_checkpoint_payload()

            def _bg_write() -> Path:
                try:
                    return self._write_checkpoint_payload(payload)
                except Exception as exc:
                    _log(f"[ckpt] warning: async checkpoint write failed: {type(exc).__name__}: {exc}")
                    return state_path

            try:
                self._ckpt_future = self._ckpt_executor.submit(_bg_write)
                return state_path
            except RuntimeError:
                return self._write_checkpoint_payload(payload)

        # Synchronous save: wait for any in-flight async save first, then snapshot & write cleanly
        prev = self._ckpt_future
        if prev is not None:
            try:
                prev.result()
            except Exception:
                pass
            self._ckpt_future = None
        payload = self._snapshot_checkpoint_payload()
        return self._write_checkpoint_payload(payload)

    def _restore_state(self) -> bool:
        state_path = self.work_dir / "coev_state.json"
        if not state_path.exists():
            return False
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            for r, p in self.pools.items():
                if r in state.get("pools", {}):
                    p.restore_metadata(state["pools"][r])

            m_pt = self.ckpt_dir / "major_latest.pt"
            if m_pt.exists():
                ck = torch.load(m_pt, map_location=self.major_device, weights_only=False)
                sd = ck["model"]
                cur_sd = self._major_raw_model.state_dict()
                if self.arch == "v3":
                    n_loaded, sup_changed = self._load_v3_state_dict_compat(
                        self._major_raw_model, sd, source_label="major_latest.pt"
                    )
                else:
                    filtered = {k: v for k, v in sd.items() if k in cur_sd and cur_sd[k].shape == v.shape}
                    self._major_raw_model.load_state_dict(filtered, strict=False)
                    n_loaded, sup_changed = len(filtered), False
                if n_loaded == len(cur_sd) and not sup_changed:
                    if "actor_optimizer" in ck:
                        try:
                            self.major_actor_optimizer.load_state_dict(ck["actor_optimizer"])
                        except Exception as opt_exc:
                            _log(f"warning: skipping major actor optimizer state on resume: {opt_exc}")
                    if "critic_optimizer" in ck:
                        try:
                            self.major_critic_optimizer.load_state_dict(ck["critic_optimizer"])
                        except Exception as opt_exc:
                            _log(f"warning: skipping major critic optimizer state on resume: {opt_exc}")
            if self.major_anchor is not None and not (self.args.bc_anchor and Path(self.args.bc_anchor).exists()):
                anc_pt = self.ckpt_dir / "major_anchor.pt"
                if anc_pt.exists():
                    ck_anc = torch.load(anc_pt, map_location=self.major_anchor_device, weights_only=False)
                    sd_anc = ck_anc["model"] if isinstance(ck_anc, dict) and "model" in ck_anc else ck_anc
                    if self.arch == "v3":
                        self._load_v3_state_dict_compat(
                            self.major_anchor, sd_anc, source_label="major_anchor.pt"
                        )
                    else:
                        cur_anc_sd = self.major_anchor.state_dict()
                        filt_anc = {k: v for k, v in sd_anc.items() if k in cur_anc_sd and cur_anc_sd[k].shape == v.shape}
                        self.major_anchor.load_state_dict(filt_anc, strict=False)
                    self.major_anchor.eval()
                    for p in self.major_anchor.parameters():
                        p.requires_grad_(False)
                elif self.reset_hooks:
                    # Legacy checkpoint without major_anchor.pt + --reset-hooks --resume:
                    # NEVER leave major_anchor on freshly re-randomized hooks! Restore from saved major_v0
                    # (the original post-reset v0 policy) if available, else from resumed _major_raw_model.
                    v0_path = self.league_dir / "major" / "major_v0.cvnn"
                    if v0_path.exists():
                        self._load_major_weights(self.major_anchor, str(v0_path), device=self.major_anchor_device)
                    else:
                        self.major_anchor.load_state_dict(
                            {k: v.to(self.major_anchor_device) for k, v in self._major_raw_model.state_dict().items()}
                        )
                    self.major_anchor.eval()
                    for p in self.major_anchor.parameters():
                        p.requires_grad_(False)
                    try:
                        tmp_anc = anc_pt.with_suffix(f".pt.{os.getpid()}.tmp")
                        torch.save(
                            {"arch": self.arch, "model": _cpu_clone_state(self.major_anchor.state_dict())},
                            tmp_anc,
                        )
                        os.replace(tmp_anc, anc_pt)
                    except Exception:
                        pass

            def _load_specialist_ckpt(
                model: torch.nn.Module,
                ck_path: Path,
                opt_map: Sequence[Tuple[str, torch.optim.Optimizer]],
            ) -> None:
                if not ck_path.exists():
                    return
                ck = torch.load(ck_path, map_location=self.minor_device, weights_only=False)
                sd = ck["model"]
                cur_sd = model.state_dict()
                filtered, sup_changed = _filter_sd_with_support_guard(sd, cur_sd)
                model.load_state_dict(filtered, strict=False)
                if len(filtered) == len(cur_sd) and not sup_changed:
                    for key_name, opt in opt_map:
                        if key_name in ck:
                            try:
                                opt.load_state_dict(ck[key_name])
                            except Exception as opt_exc:
                                _log(f"warning: skipping {ck_path.name} {key_name} on resume: {opt_exc}")

            def _load_specialist_ema(model: torch.nn.Module, ema_path: Path) -> Dict[str, torch.Tensor]:
                base_ema = self._clone_ema_state(model)
                if not ema_path.exists():
                    return base_ema
                ck_ema = torch.load(ema_path, map_location=self.minor_device, weights_only=False)
                sd_ema = ck_ema["model"] if isinstance(ck_ema, dict) and "model" in ck_ema else ck_ema
                filtered_ema, _ = _filter_sd_with_support_guard(sd_ema, base_ema)
                for k, v in filtered_ema.items():
                    if k in base_ema and v.is_floating_point() and base_ema[k].shape == v.shape:
                        base_ema[k] = v.detach().to(device=base_ema[k].device, dtype=base_ema[k].dtype).clone()
                return base_ema

            _load_specialist_ckpt(self.cs_model, self.ckpt_dir / "citystate_latest.pt", [("optimizer", self.cs_optimizer)])
            _load_specialist_ckpt(self.barb_model, self.ckpt_dir / "barbarian_latest.pt", [("optimizer", self.barb_optimizer)])
            if self.enable_all5:
                _load_specialist_ckpt(
                    self.tact_model,
                    self.ckpt_dir / "tactical_latest.pt",
                    [("opt_actor", self.tact_trainer.opt_actor), ("opt_critic", self.tact_trainer.opt_critic)],
                )
                _load_specialist_ckpt(
                    self.diplo_model,
                    self.ckpt_dir / "diplo_latest.pt",
                    [("opt_actor", self.diplo_actor_opt), ("opt_critic", self.diplo_critic_opt)],
                )
            if self.enable_civics:
                _load_specialist_ckpt(
                    self.civics_model,
                    self.ckpt_dir / "civics_latest.pt",
                    [("opt_actor", self.civics_actor_opt), ("opt_critic", self.civics_critic_opt)],
                )
            if self.enable_econ:
                _load_specialist_ckpt(
                    self.econ_model,
                    self.ckpt_dir / "econ_latest.pt",
                    [("opt_actor", self.econ_actor_opt), ("opt_critic", self.econ_critic_opt)],
                )

            if self.ema_tau > 0.0:
                m_ema_pt = self.ckpt_dir / "major_ema.pt"
                if m_ema_pt.exists():
                    ck_ema = torch.load(m_ema_pt, map_location=self.major_device, weights_only=False)
                    sd_ema = ck_ema["model"] if isinstance(ck_ema, dict) and "model" in ck_ema else ck_ema
                    base_ema = self._clone_ema_state(self._major_raw_model)
                    skip_ema_keys = set()
                    for sup_k, head_pref in (
                        ("value_head.shape_supports", "value_head.v_shape."),
                        ("value_head.win_supports", "value_head.v_win."),
                    ):
                        if sup_k in sd_ema and sup_k in base_ema:
                            if sd_ema[sup_k].shape != base_ema[sup_k].shape or not bool(
                                torch.allclose(sd_ema[sup_k].float().cpu(), base_ema[sup_k].float().cpu(), atol=1e-4)
                            ):
                                skip_ema_keys.update({sup_k, f"{head_pref}weight", f"{head_pref}bias"})
                    for k, v in sd_ema.items():
                        if k not in skip_ema_keys and k in base_ema and v.is_floating_point() and base_ema[k].shape == v.shape:
                            base_ema[k] = v.detach().to(device=base_ema[k].device, dtype=base_ema[k].dtype).clone()
                    self._major_ema = base_ema
                else:
                    self._major_ema = self._clone_ema_state(self._major_raw_model)
                if self.major_ema_anchor is not None and self._major_ema is not None:
                    self.major_ema_anchor.load_state_dict(
                        {k: v.to(self.major_anchor_device) for k, v in self._major_ema.items()},
                        strict=False,
                    )
                    self.major_ema_anchor.eval()
                self._cs_ema = _load_specialist_ema(self.cs_model, self.ckpt_dir / "citystate_ema.pt")
                self._barb_ema = _load_specialist_ema(self.barb_model, self.ckpt_dir / "barbarian_ema.pt")
                if self.enable_all5:
                    self._tact_ema = _load_specialist_ema(self.tact_model, self.ckpt_dir / "tactical_ema.pt")
                    self._diplo_ema = _load_specialist_ema(self.diplo_model, self.ckpt_dir / "diplo_ema.pt")
                if self.enable_civics:
                    self._civics_ema = _load_specialist_ema(self.civics_model, self.ckpt_dir / "civics_ema.pt")
                if self.enable_econ:
                    self._econ_ema = _load_specialist_ema(self.econ_model, self.ckpt_dir / "econ_ema.pt")
                saved_ema_upds = state.get("ema_updates")
                if isinstance(saved_ema_upds, dict):
                    for role_k in ("major", "citystate", "barbarian", "tactical", "diplo", "civics", "econ"):
                        if role_k in saved_ema_upds:
                            self._ema_updates[role_k] = int(saved_ema_upds[role_k])

            with self._global_lock:
                self._games_received = int(state.get("games_received", 0))
                self._games_accepted = int(state.get("games_accepted", 0))
                self._prior_elapsed_wall_s = max(0.0, float(state.get("elapsed_wall_s", 0.0)))
                self._adaptive_alpha_boost = min(0.04, max(0.0, float(state.get("adaptive_alpha_boost", 0.0))))
            with self._metrics_lock:
                for k in self._role_metrics:
                    if k in state.get("role_metrics", {}):
                        self._role_metrics[k].update(state["role_metrics"][k])
            with self._match_lock:
                for k in self._match_counts:
                    if k in state.get("match_counts", {}):
                        self._match_counts[k] = int(state["match_counts"][k])
                ls = state.get("handicap_ladder")
                if isinstance(ls, dict):
                    if "rung_idx" in ls:
                        self._handicap_rung_idx = max(0, min(len(DYNAMIC_HANDICAP_LADDER) - 1, int(ls["rung_idx"])))
                    self._hard_outcomes.clear()
                    for item in ls.get("hard_outcomes", [])[-64:]:
                        if isinstance(item, (list, tuple)) and len(item) == 3:
                            self._hard_outcomes.append((str(item[0]), int(item[1]), bool(item[2])))
                    self._boss_raid_outcomes.clear()
                    for item in ls.get("boss_raid_outcomes", [])[-64:]:
                        if isinstance(item, (list, tuple)) and len(item) == 3:
                            self._boss_raid_outcomes.append((str(item[0]), int(item[1]), bool(item[2])))
                    self._rung_outcomes.clear()
                    for w in ls.get("rung_outcomes", [])[-64:]:
                        self._rung_outcomes.append(bool(w))
                    self._rung_promotions = int(ls.get("promotions", 0))
                    self._rung_demotions = int(ls.get("demotions", 0))
                fhs = state.get("fair_health")
                if isinstance(fhs, dict):
                    self._r3_outcomes.clear()
                    for v in fhs.get("r3_outcomes", [])[-256:]:
                        self._r3_outcomes.append(float(v))
                    if "r3_bt_delta" in fhs:
                        self._r3_bt_delta = max(-4.0, min(4.0, float(fhs["r3_bt_delta"])))
                    self._fair_health_throttled = bool(fhs.get("throttled", False))
                    self._fair_health_throttled_at_upd = int(fhs.get("throttled_at_upd", -1))
                    if self._fair_health_throttled:
                        self.mix_probs = self._compute_mix_probs(min(self.hard_prob, 0.15))
                    else:
                        self.mix_probs = self._base_mix_probs
                sps = state.get("save_pool_stats")
                if isinstance(sps, dict):
                    for rid, rec in sps.items():
                        if isinstance(rec, dict):
                            self._save_pool_stats[str(rid)] = {
                                "visits": float(rec.get("visits", 0.0)),
                                "spread_ema": float(rec.get("spread_ema", 0.25)),
                                "td_err_ema": float(rec.get("td_err_ema", 0.25)),
                                "wr_ema": float(rec.get("wr_ema", 0.50)),
                            }
            ses = state.get("screening_eval")
            if isinstance(ses, dict):
                with self._screen_eval_lock:
                    if ses.get("best_score") is not None:
                        self._screen_eval_best_score = float(ses["best_score"])
                    if ses.get("best_version") is not None:
                        self._screen_eval_best_version = int(ses["best_version"])
                    if ses.get("completed_rounds") is not None:
                        self._screen_eval_rounds = int(ses["completed_rounds"])
                    if isinstance(ses.get("latest"), dict):
                        self._screen_eval_latest = dict(ses["latest"])
            _log(
                f"resumed from {state_path}: games={self._games_received} "
                f"versions={{major:{self.pools['major'].get_latest_version()}, "
                f"cs:{self.pools['citystate'].get_latest_version()}, "
                f"barb:{self.pools['barbarian'].get_latest_version()}}}"
            )
            return True
        except Exception as exc:
            _log(f"warning: failed to resume state from {state_path}: {exc}")
            return False

    # -- Start / Stop -------------------------------------------------------
    def start(self) -> None:
        self._started = True
        targets = [
            ("coev_http", self._httpd.serve_forever, {"poll_interval": 0.2}),
            ("coev_major_learner", self._major_learner_loop, {}),
        ]
        if not bool(getattr(self.args, "freeze_minors", False)):
            if not bool(getattr(self.args, "freeze_cs_barb", False)):
                targets.extend([
                    ("coev_cs_learner", self._cs_learner_loop, {}),
                    ("coev_barb_learner", self._barb_learner_loop, {}),
                ])
            if self.enable_all5:
                targets.extend([
                    ("coev_tact_learner", self._tact_learner_loop, {}),
                    ("coev_diplo_learner", self._diplo_learner_loop, {}),
                ])
            if self.enable_civics:
                targets.append(("coev_civics_learner", self._civics_learner_loop, {}))
            if self.enable_econ:
                targets.append(("coev_econ_learner", self._econ_learner_loop, {}))
        for name, fn, kwargs in targets:
            t = threading.Thread(target=fn, kwargs=kwargs, name=name, daemon=True)
            t.start()
            self._threads.append(t)
        _log(
            f"serving http://{self.host}:{self.port} "
            f"(major={self.major_device}, minor={self.minor_device}, "
            f"kl_fixed={self.kl_fixed_coef}, kl_ema={self.kl_ema_coef}, max_lag={self.max_policy_lag})"
        )

    def stop(self) -> None:
        with self._shutdown_lock:
            if self._stopped:
                return
            self._stopped = True
        self._stop_event.set()
        for cond in (self._major_cond, self._cs_cond, self._barb_cond, self._tact_cond, self._diplo_cond, self._civics_cond, self._econ_cond):
            with cond:
                cond.notify_all()
        if self._started:
            self._httpd.shutdown()
        self._httpd.server_close()
        for t in self._threads:
            t.join(timeout=10.0)
        self._parse_pool.shutdown(wait=True, cancel_futures=True)
        try:
            self.save_checkpoint(async_write=False)
        except Exception as exc:
            _log(f"warning: failed to save checkpoint on shutdown: {exc}")
        self._ckpt_executor.shutdown(wait=True)
        _log("clean shutdown complete.")

    def serve_until_stopped(self) -> None:
        def _sig_handler(signum: int, _frame: Any) -> None:
            _log(f"received signal {signum}, shutting down...")
            self._stop_event.set()

        signal.signal(signal.SIGTERM, _sig_handler)
        signal.signal(signal.SIGINT, _sig_handler)
        self.start()
        try:
            while not self._stop_event.is_set():
                if self.is_budget_exhausted():
                    _log(f"budget exhausted ({self.done_reason()}), draining...")
                    time.sleep(1.0)
                    break
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="3-Role Concurrent League Co-Evolution Learner Server")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--work-dir", default="./coev_work")
    ap.add_argument("--arch", choices=["v2", "v3"], default="v2", help="Major policy architecture: v2 (779,952 B) or v3-SimBa (4,279,484 B)")
    ap.add_argument("--league-seed-dir", default=None, help="Directory with v2_live checkpoints")
    ap.add_argument("--init-weights", default=None, help="Initial major .cvnn or .pt")
    ap.add_argument("--bc-anchor", default=None, help="Frozen major KL anchor .cvnn or .pt")
    ap.add_argument("--init-cs-weights", default=None, help="Initial citystate .cvnn or .pt")
    ap.add_argument("--init-barb-weights", default=None, help="Initial barbarian .cvnn or .pt")
    ap.add_argument("--init-tactical-weights", "--tactical-init", dest="init_tactical_weights", default=None, help="Initial tactical .cvnn or .pt")
    ap.add_argument("--init-diplo-weights", "--diplo-init", dest="init_diplo_weights", default=None, help="Initial diplo .cvnn or .pt")
    ap.add_argument("--init-civics", "--init-civics-weights", dest="init_civics_weights", default=None, help="Initial civics .cvnn or .pt")
    ap.add_argument("--init-econ", "--init-econ-weights", dest="init_econ_weights", default=None, help="Initial econ .cvnn or .pt")
    ap.add_argument("--hl-gauss", action=argparse.BooleanOptionalAction, default=True, help="Use HL-Gauss distributional critic head for major & specialist policies")
    ap.add_argument("--enable-all5", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--enable-civics", action=argparse.BooleanOptionalAction, default=False, help="Enable concurrent Civics/Faith/World Congress policy (policy_civics.cvnn)")
    ap.add_argument("--enable-econ", action=argparse.BooleanOptionalAction, default=False, help="Enable concurrent 7th Brain Economic & Great Person policy (policy_econ.cvnn)")
    ap.add_argument("--freeze-minors", action="store_true", help="Serve frozen CS/Barb/Tact/Diplo/Civics/Econ checkpoints while training Major only")
    ap.add_argument("--freeze-cs-barb", action="store_true", help="Freeze City-State and Barbarian learners while training Major+Tactical+Diplo")
    ap.add_argument("--max-alpha", type=float, default=0.55, help="Upper cap on personality shaping weight alpha")
    ap.add_argument("--tactical-init-beta", type=float, default=0.1)
    ap.add_argument("--diplo-init-beta", type=float, default=0.1)
    ap.add_argument("--civics-init-beta", type=float, default=0.5)
    ap.add_argument("--econ-init-beta", type=float, default=0.5)
    ap.add_argument("--tact-min-batch-games", type=int, default=16)
    ap.add_argument("--diplo-min-batch-games", type=int, default=16)
    ap.add_argument("--civics-min-batch-games", type=int, default=64)
    ap.add_argument("--econ-min-batch-games", type=int, default=32)
    ap.add_argument("--tact-temp", type=float, default=0.50)
    ap.add_argument("--diplo-temp", type=float, default=0.50)
    ap.add_argument("--civics-temp", type=float, default=0.50)
    ap.add_argument("--econ-temp", type=float, default=0.50)
    ap.add_argument("--diplo-kl-coef", type=float, default=0.03)
    ap.add_argument("--civics-kl-coef", type=float, default=0.02)
    ap.add_argument("--econ-kl-coef", type=float, default=0.02)
    ap.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--torch-compile", action="store_true", default=False, help="Wrap major_model with torch.compile (mode='reduce-overhead' + static padded MBs on CUDA; graceful fallback to eager)")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)

    # Budgets & curriculum (up to 250-300 turns)
    ap.add_argument("--target-games", type=int, default=0)
    ap.add_argument("--max-wall-minutes", type=float, default=0.0)
    ap.add_argument("--curriculum", default="0:150,400:200,1000:250,1800:300")
    ap.add_argument("--fallback-turns", type=int, default=150)
    ap.add_argument("--maps", default=",".join(DEFAULT_MAPS))
    ap.add_argument("--size", default="WORLDSIZE_SMALL")
    ap.add_argument("--speed", default="GAMESPEED_STANDARD")
    ap.add_argument("--num-civs", type=int, default=6)
    ap.add_argument("--actor-temp", type=float, default=0.35)
    ap.add_argument("--minor-temp", type=float, default=0.50)

    # 40 / 20 / 15 / 25 League Mix + Scaled King-Breaker Curriculum
    ap.add_argument("--mix-latest", type=float, default=0.40)
    ap.add_argument("--mix-historical", type=float, default=0.20)
    ap.add_argument("--mix-baseline", type=float, default=0.15)
    ap.add_argument("--mix-hard", type=float, default=0.25)
    ap.add_argument("--hard-scenarios", default=",".join(DEFAULT_HARD_SCENARIOS), help="Comma-separated HANDICAP:PCT ladder")
    ap.add_argument("--dynamic-handicap", action="store_true", help="Auto-advancing scaled handicap ladder (KING:50 -> DEITY:100)")
    ap.add_argument("--start-rung", default="KING:50", help="Starting rung for --dynamic-handicap (default KING:50)")
    ap.add_argument("--hard-prob", type=float, default=None, help="Target hard handicap match share (default 0.20; sets p_hard directly when --dynamic-handicap or --hard-prob is set)")
    ap.add_argument("--boss-raid-prob", type=float, default=0.0, help="Probability of 5-vs-1 Boss Raid asymmetric scenario (default 0.0; capped with hard-prob <= --max-hard-total)")
    ap.add_argument("--max-hard-total", type=float, default=None, help="Upper cap on boss_raid_prob + hard_prob (default 0.18; explicit opt-in up to 0.50 for hard-rung curriculum)")
    ap.add_argument("--fair-health-min-updates", type=int, default=25, help="Minimum major updates before [fair-health] throttle or ladder step-backs/promotions can engage (default 25)")
    ap.add_argument("--boss-raid-rungs", default=",".join(DEFAULT_BOSS_RAID_RUNGS), help="Comma-separated HANDICAP:PCT rungs for the 1 Boss seat in Boss Raid matches")
    ap.add_argument("--aux-coef", type=float, default=0.0, help="Weight for training-only DenseAuxHeadV3 multi-horizon snowball loss (v3 only; default 0.0, Wave 6 uses 0.15)")
    ap.add_argument("--sharp-opp-z-prob", type=float, default=0.25, help="Probability of corner-sharpened opponent 10D z sparring on Prince matches (default 0.25)")
    ap.add_argument("--sharp-temp-prob", type=float, default=0.30, help="Probability of sharp sparring temperature (0.15 vs 0.35; default 0.30)")
    ap.add_argument("--sharp-actor-temp", type=float, default=0.15, help="Sharp sparring temperature used with --sharp-temp-prob (default 0.15)")
    ap.add_argument("--era-shift-prob", type=float, default=0.0, help="Probability of multi-era start (ERA_CLASSICAL/ERA_MEDIEVAL/ERA_RENAISSANCE/ERA_INDUSTRIAL with era-matched turn caps) on Prince/Boss-Raid matches (default 0.0)")
    ap.add_argument("--long-game-prob", type=float, default=0.0, help="Probability that an Ancient Prince match runs at --long-game-turns (default 0.0; Wave 6 uses 0.15 at 250t)")
    ap.add_argument("--long-game-turns", type=int, default=250, help="Turn cap for --long-game-prob Ancient matches (default 250)")
    ap.add_argument("--cramped-prob", type=float, default=0.10, help="Probability of cramped map (WORLDSIZE_TINY with 6 players) on Prince matches (default 0.10)")
    ap.add_argument("--cap-minor-cadence", action=argparse.BooleanOptionalAction, default=True, help="Cap CS/Barb at <= 1.0x and Tactical/Diplo/Civics at <= 1.25x Major updates (default True)")
    ap.add_argument("--h6-max-ratio", type=float, default=0.15, help="Max non-override H6 rows as a fraction of H0..H5 rows (default 0.15; keeps 100%% of H6 overrides + plan_gru anchors)")
    ap.add_argument("--asym-cvar-weight", type=float, default=0.25, help="CVaR_0.25 risk-aware baseline blend weight on hard_scenario/boss_raid rows (default 0.25)")
    ap.add_argument("--league-snapshot-every", type=int, default=8, help="Promote a new major checkpoint into the active PFSP roster every N updates (default 8)")
    ap.add_argument("--league-max-active", type=int, default=16, help="Max non-pinned active PFSP opponents before pruning easiest entries (default 16)")
    ap.add_argument("--v-true-adjudicator", default="", help="Path to promoted V_true adjudicator .npz for zero-torch terminal win-probability rewards (must have promoted==True)")
    ap.add_argument("--save-fork-prob", type=float, default=0.0, help="Target share of paired-seed save-fork GRPO episodes (default 0.0)")
    ap.add_argument("--save-pool-manifest", default="", help="Path to JSON manifest of RootSaveRecord entries for save-fork GRPO")
    ap.add_argument("--fork-k", type=int, default=4, help="Number of CRN counterfactual branches per save-fork/CRN group (default 4)")
    ap.add_argument("--fork-horizon-turns", type=int, default=80, help="Additional turns played past root save_turn, capped at --fork-max-turns (default 80)")
    ap.add_argument("--fork-max-turns", type=int, default=450, help="Upper turn cap for save-fork rollouts (default 450, supporting T60-T380 & T180->T450 true-victory rollouts)")
    ap.add_argument("--victory-focus", action=argparse.BooleanOptionalAction, default=False, help="Wave 11 Experiment 1 Arm B: emphasize engine-declared true victories (+1.25/-0.50/-1.10) and attenuate external cutoff VTS (0.35x)")
    ap.add_argument("--enable-strat-memory", action=argparse.BooleanOptionalAction, default=False, help="Wave 11 Experiment 2: enable zero-init Major PlanMemoryGRU m[32] -> Tactical & Diplo W_strat adapter (default False)")
    ap.add_argument("--enable-new-hooks", action=argparse.BooleanOptionalAction, default=False, help="Wave 11 Experiment 3: enable 5th Tactical hook TH4_CITY_BOMBARD & 4th Diplo hook DH3_WAR_BRIBE (default False)")
    ap.add_argument("--screen-eval-every", type=int, default=0, help="Enqueue 36-game deterministic greedy mirror screening eval (12 Fair / 12 King:100 / 12 Emp:100) every N major updates (default 0 = disabled)")
    ap.add_argument("--crn-hard-grpo-prob", type=float, default=0.0, help="Target share of Turn-0 identical-map CRN GRPO episodes across --crn-hard-rungs (default 0.0)")
    ap.add_argument("--crn-hard-rungs", default="KING:100,EMPEROR:100,IMMORTAL:100,DEITY:100", help="Comma-separated HANDICAP:PCT rungs for Turn-0 CRN GRPO")
    ap.add_argument("--crn-hard-temp", type=float, default=0.75, help="Policy sampling temperature for Turn-0 CRN GRPO branches (default 0.75)")
    ap.add_argument("--crn-hard-turns", type=int, default=220, help="Turn horizon for Turn-0 CRN GRPO episodes (default 220)")

    # Buffer, lag & workers
    ap.add_argument("--max-policy-lag", type=int, default=12)
    ap.add_argument("--min-batch-games", type=int, default=32)
    ap.add_argument("--max-major-batch-games", type=int, default=64)
    ap.add_argument("--replay-ratio", type=float, default=1.0, help="Replay-to-fresh game ratio in major batch (default 1.0)")
    ap.add_argument("--max-major-steps", type=int, default=250000)
    ap.add_argument("--minor-min-batch-games", type=int, default=16)
    ap.add_argument("--max-buffer-games", type=int, default=512)
    ap.add_argument("--parse-workers", type=int, default=min(14, max(4, (os.cpu_count() or 8) - 6)))
    ap.add_argument("--max-pending-parses", type=int, default=192, help="Backpressure cap on queued episode parses (returns HTTP 503 when full)")
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--ema-tau", type=float, default=0.96, help="EMA (Polyak) shadow weight decay (0.0 disables EMA; default 0.96)")

    # Major Wave 6 SOTA RL hyperparameters (SPO + UPGO + Dual-Magnet piKL/R-NaD)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=0.9985, help="Default win discount gamma_win (default 0.9985)")
    ap.add_argument("--gamma-win", type=float, default=None, help="Optional explicit override for win discount gamma_win (defaults to --gamma)")
    ap.add_argument("--gamma-shape", type=float, default=0.992, help="Style shaping discount gamma_shape (default 0.992)")
    ap.add_argument("--init-beta", type=float, default=1.0)
    ap.add_argument("--use-spo", action=argparse.BooleanOptionalAction, default=True, help="Use Simple Policy Optimization (SPO, Xie et al. 2024) surrogate (default True)")
    ap.add_argument("--use-cispo", action=argparse.BooleanOptionalAction, default=False, help="Use CISPO + DAPO Clip-Higher (eps_lo=0.20, eps_hi=0.28) detached clipped IS weight (default False)")
    ap.add_argument("--reset-hooks", default="", help="Comma-separated major hook indices to surgically re-initialize after loading --init-weights (e.g. '0,4' or '0,4,6')")
    ap.add_argument("--parseval-coef", type=float, default=0.0, help="Parseval orthogonality regularization coefficient on column-normalized civ_emb (default 0.0; Wave 9A uses 1e-4)")
    ap.add_argument("--upgo-coef", type=float, default=0.10, help="AlphaStar UPGO positive-advantage loss coefficient (default 0.10)")
    ap.add_argument("--clip-eps", type=float, default=0.20)
    ap.add_argument("--clip-rho", type=float, default=1.50)
    ap.add_argument("--vf-coef", type=float, default=0.50)
    ap.add_argument("--vf-clip", type=float, default=0.20)
    ap.add_argument("--ent-coef", type=float, default=0.003)
    ap.add_argument("--kl-coef", type=float, default=0.03, help="Legacy KL arg (kept for CLI compat; Wave 6 uses --kl-fixed-coef + --kl-ema-coef)")
    ap.add_argument("--kl-fixed-coef", type=float, default=0.010, help="Dual-magnet fixed immutable pi_0 KL coefficient (default 0.010)")
    ap.add_argument("--kl-ema-coef", type=float, default=0.025, help="Dual-magnet moving pi_EMA KL coefficient (default 0.025)")
    ap.add_argument("--ema-anchor-refresh-every", type=int, default=12, help="Refresh moving EMA magnet (major_ema_anchor) every N updates (default 12)")
    ap.add_argument("--max-beta", type=float, default=3.0, help="Upper clamp for major residual beta scale (default 3.0)")
    ap.add_argument("--target-kl", type=float, default=0.025)
    ap.add_argument("--max-grad-norm", type=float, default=0.50)
    ap.add_argument("--max-critic-grad-norm", type=float, default=0.50)
    ap.add_argument("--moda-quantile-start", type=float, default=0.40)
    ap.add_argument("--moda-quantile-end", type=float, default=0.50)
    ap.add_argument("--alpha-start", type=float, default=0.55)
    ap.add_argument("--alpha-end", type=float, default=0.30)
    ap.add_argument("--min-alpha", type=float, default=0.15, help="Lower floor for adaptive personality weight alpha")
    ap.add_argument("--total-updates", type=int, default=120)

    # Minor (City-State & Barbarian) PPO hyperparameters
    ap.add_argument("--minor-epochs", type=int, default=2)
    ap.add_argument("--minor-batch-size", type=int, default=1024)
    ap.add_argument("--minor-lr", type=float, default=1e-3)
    ap.add_argument("--minor-gamma", type=float, default=0.97)
    ap.add_argument("--minor-init-beta", type=float, default=1.0)
    ap.add_argument("--minor-ent-coef", type=float, default=0.015)
    ap.add_argument("--minor-kl-coef", type=float, default=0.005)
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    server = CoEvLearnerServer(args)
    server.serve_until_stopped()


if __name__ == "__main__":
    main()
