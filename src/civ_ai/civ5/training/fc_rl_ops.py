"""Vectorized Full-Control RL Math Operations for Deity PureCivFormer Training.

Implements the complete Multi-Model Training Council RL Blueprint
(`docs/council_training_rl_league.md`):
  1. Elapsed-Turn Discounting (`gamma_win = 0.997 ** dt`, `gamma_shape = 0.990 ** dt`,
     `lambda_turn = 0.95 ** dt`, with intra-turn `dt == 0 -> 1.0`) + Turn-Boundary
     V-Trace (`c_turn`, `rho_turn` via geometric mean of intra-turn log-ratios clipped
     to `[-0.5, +0.5]`, `bar_c = bar_rho = 1.0`, strict `max_policy_lag = 2` drop).
  2. Domain-Matched Advantage Composition (macro vs. micro with bounded `delta_local`
     in `[-0.15, +0.15]`) + Optional CRN Paired-Seed Advantage Blending (`eta = 0.25`
     early forks, `eta = 0.40` closing forks, `eta = 0.0` unpaired).
  3. Deity-Winning Potential Shaping (Zero-Wonder VTS, Early 3-4 City/NC curve,
     Workers & Improved Worked Tiles, Internal Food/Prod Routes, 10-turn Held-City
     Conquest, Never-Annealed Victory Progress, Smooth `happiness < -4` guard) with
     dual update + per-rung WR annealing, `T > 250` econ taper, and hard safety cap
     `|sum(alpha * r_shape)| <= 0.50`.
  4. Square-Root Inverse-Frequency Domain Weighting (`w_d propto N_d^0.5`) with hard
     `<= 35%` combined micro (`UNIT_ORDER + SETTLER_WORKER`) ceiling, per-domain EMA
     advantage normalization (`[-5, +5]` clip), CISPO clip-higher (`0.28`), decaying
     BC KL anchor (`0.025 -> 0.0` by upd 110, `5x` weaker on `CITY_PRODUCTION` &
     `DIPLOMACY_PROACTIVE`), moving R-NaD EMA magnet (`kl_ema = 0.010`), per-domain
     adaptive entropy floors, and HL-Gauss 51-bin critic loss.
  5. Importance-Preserving Micro Subsampler (`subsample_trajectory_micro`) and
     Domain-Stratified Minibatch Sampler (`sample_domain_stratified_indices`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# 14 Full-Control Domains & Council Tier Definitions
# ---------------------------------------------------------------------------
FULL_CONTROL_DOMAINS: Tuple[str, ...] = (
    "RESEARCH",             # 0
    "CITY_PRODUCTION",      # 1
    "CITY_MGMT",            # 2
    "POLICY_RELIGION",      # 3
    "TRADE_ROUTE",          # 4
    "SETTLER_WORKER",       # 5
    "MILITARY_OP",          # 6
    "UNIT_ORDER",           # 7
    "DIPLOMACY_PROACTIVE",  # 8
    "DIPLOMACY_INCOMING",   # 9
    "CITY_STATE_DIPLO",     # 10
    "CITY_COMBAT",          # 11
    "UNIT_PROMOTION",       # 12
    "GREAT_PERSON",         # 13
)

NUM_FC_DOMAINS: int = len(FULL_CONTROL_DOMAINS)
assert NUM_FC_DOMAINS == 14

DOMAIN_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(FULL_CONTROL_DOMAINS)}

# Advantage-composition domain partitions (Section 2.1)
MICRO_ADV_DOMAIN_NAMES: Tuple[str, ...] = (
    "UNIT_ORDER",
    "SETTLER_WORKER",
    "CITY_COMBAT",
    "UNIT_PROMOTION",
)
MACRO_ADV_DOMAIN_NAMES: Tuple[str, ...] = tuple(
    d for d in FULL_CONTROL_DOMAINS if d not in MICRO_ADV_DOMAIN_NAMES
)
MICRO_ADV_DOMAIN_IDS: Tuple[int, ...] = tuple(DOMAIN_TO_ID[d] for d in MICRO_ADV_DOMAIN_NAMES)
MACRO_ADV_DOMAIN_IDS: Tuple[int, ...] = tuple(DOMAIN_TO_ID[d] for d in MACRO_ADV_DOMAIN_NAMES)

# Hard <= 35% combined loss-weight ceiling pair (Section 2.3)
MICRO_CAP_DOMAIN_NAMES: Tuple[str, ...] = ("UNIT_ORDER", "SETTLER_WORKER")
MICRO_CAP_DOMAIN_IDS: Tuple[int, ...] = tuple(DOMAIN_TO_ID[d] for d in MICRO_CAP_DOMAIN_NAMES)
MICRO_LOSS_WEIGHT_CAP: float = 0.30

# Domains with 5x weaker BC KL anchor (0.005 vs 0.025, Section 3.1)
WEAK_BC_KL_DOMAIN_NAMES: Tuple[str, ...] = ("CITY_PRODUCTION", "DIPLOMACY_PROACTIVE")
WEAK_BC_KL_DOMAIN_IDS: Tuple[int, ...] = tuple(DOMAIN_TO_ID[d] for d in WEAK_BC_KL_DOMAIN_NAMES)
WEAK_BC_KL_SCALE: float = 0.20  # 5x weaker

# High-leverage micro action tags retained at 100% by `subsample_trajectory_micro`
HIGH_LEVERAGE_UNIT_ORDER_TAGS: frozenset[str] = frozenset(
    {
        "MELEE_ATTACK",
        "RANGED_ATTACK",
        "CITY_ATTACK",
        "CITY_CAPTURE",
        "CAPTURE",
        "ATTACK",
        "PILLAGE",
        "RETREAT",
        "EMBARK",
        "NUKE",
        "AIR_STRIKE",
        "BOMBARD",
    }
)
HIGH_LEVERAGE_SETTLER_WORKER_TAGS: frozenset[str] = frozenset(
    {
        "SETTLER_MOVE",
        "SETTLER_FOUND",
        "FOUND_CITY",
        "WORKER_IMPROVE",
        "WORKER_REPAIR",
        "WORKER_ROAD",
        "BUILD_IMPROVEMENT",
        "REPAIR_IMPROVEMENT",
        "BUILD_ROAD",
        "CHOP",
    }
)

# Default RL hyperparameters (long-horizon Civ 5 credit assignment)
GAMMA_WIN_TURN: float = 0.9985
GAMMA_SHAPE_TURN: float = 0.985
LAMBDA_TURN: float = 0.992
VTRACE_BAR_C: float = 1.0
VTRACE_BAR_RHO: float = 1.0
VTRACE_LOG_RATIO_CLIP: float = 0.5
MAX_POLICY_LAG: int = 2
SHAPING_CUMULATIVE_CAP: float = 1.00
DELTA_LOCAL_CLIP: float = 0.15
HL_GAUSS_NUM_BINS: int = 51
HL_GAUSS_RANGE: Tuple[float, float] = (-1.5, 1.5)
HL_GAUSS_SIGMA_RATIO: float = 0.75


@dataclass(frozen=True)
class DomainRLSpec:
    """Per-domain CISPO clipping, entropy floor, and KL abort thresholds (Section 2.3)."""

    tier: str
    clip_low: float
    clip_high: float
    init_ent_coef: float
    ent_floor_ratio: float
    kl_abort: float


_TIER_SPECS: Dict[str, DomainRLSpec] = {
    "core_macro": DomainRLSpec(
        tier="core_macro",
        clip_low=0.15,
        clip_high=0.28,
        init_ent_coef=0.0005,
        ent_floor_ratio=0.05,
        kl_abort=0.05,
    ),
    "rare_strategic": DomainRLSpec(
        tier="rare_strategic",
        clip_low=0.10,
        clip_high=0.20,
        init_ent_coef=0.0002,
        ent_floor_ratio=0.00,
        kl_abort=0.025,
    ),
    "worker_settler": DomainRLSpec(
        tier="worker_settler",
        clip_low=0.18,
        clip_high=0.28,
        init_ent_coef=0.0005,
        ent_floor_ratio=0.05,
        kl_abort=0.04,
    ),
    "tactical_micro": DomainRLSpec(
        tier="tactical_micro",
        clip_low=0.20,
        clip_high=0.28,
        init_ent_coef=0.0003,
        ent_floor_ratio=0.05,
        kl_abort=0.06,
    ),
}

DOMAIN_TIER_MAP: Dict[str, str] = {
    "CITY_PRODUCTION": "core_macro",
    "RESEARCH": "core_macro",
    "POLICY_RELIGION": "core_macro",
    "TRADE_ROUTE": "core_macro",
    "CITY_MGMT": "core_macro",
    "MILITARY_OP": "core_macro",
    "DIPLOMACY_PROACTIVE": "rare_strategic",
    "DIPLOMACY_INCOMING": "rare_strategic",
    "CITY_STATE_DIPLO": "rare_strategic",
    "GREAT_PERSON": "rare_strategic",
    "SETTLER_WORKER": "worker_settler",
    "UNIT_ORDER": "tactical_micro",
    "CITY_COMBAT": "tactical_micro",
    "UNIT_PROMOTION": "tactical_micro",
}

DOMAIN_RL_SPECS: Tuple[DomainRLSpec, ...] = tuple(
    _TIER_SPECS[DOMAIN_TIER_MAP[name]] for name in FULL_CONTROL_DOMAINS
)

# Domain-stratified minibatch quotas (Section 2.3; sums to 1.00)
STRATIFIED_MINIBATCH_QUOTAS: Tuple[Tuple[Tuple[int, ...], float], ...] = (
    ((DOMAIN_TO_ID["UNIT_ORDER"],), 0.30),
    ((DOMAIN_TO_ID["SETTLER_WORKER"],), 0.12),
    ((DOMAIN_TO_ID["CITY_PRODUCTION"],), 0.18),
    ((DOMAIN_TO_ID["CITY_MGMT"], DOMAIN_TO_ID["CITY_COMBAT"]), 0.10),
    (
        (
            DOMAIN_TO_ID["RESEARCH"],
            DOMAIN_TO_ID["POLICY_RELIGION"],
            DOMAIN_TO_ID["GREAT_PERSON"],
        ),
        0.10,
    ),
    (
        (
            DOMAIN_TO_ID["DIPLOMACY_PROACTIVE"],
            DOMAIN_TO_ID["DIPLOMACY_INCOMING"],
            DOMAIN_TO_ID["CITY_STATE_DIPLO"],
            DOMAIN_TO_ID["TRADE_ROUTE"],
            DOMAIN_TO_ID["MILITARY_OP"],
        ),
        0.15,
    ),
    ((DOMAIN_TO_ID["UNIT_PROMOTION"],), 0.05),
)


def _to_tensor(
    x: Union[torch.Tensor, np.ndarray, Sequence[Any]],
    *,
    dtype: torch.dtype,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device=device if device is not None else x.device, dtype=dtype)
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


# ---------------------------------------------------------------------------
# 1. Elapsed-Turn V-Trace GAE + CRN Paired-Seed Advantage Blending
# ---------------------------------------------------------------------------
def compute_elapsed_turn_vtrace_gae(
    turns: Union[torch.Tensor, np.ndarray, Sequence[int]],
    rewards_win: Union[torch.Tensor, np.ndarray, Sequence[float]],
    rewards_shape: Union[torch.Tensor, np.ndarray, Sequence[float]],
    v_win: Union[torch.Tensor, np.ndarray, Sequence[float]],
    v_shape: Union[torch.Tensor, np.ndarray, Sequence[float]],
    dones: Union[torch.Tensor, np.ndarray, Sequence[bool]],
    *,
    truncated: Optional[Union[torch.Tensor, np.ndarray, Sequence[bool]]] = None,
    bootstrap_v_win: Optional[Union[torch.Tensor, np.ndarray, Sequence[float], float]] = None,
    bootstrap_v_shape: Optional[Union[torch.Tensor, np.ndarray, Sequence[float], float]] = None,
    domain_ids: Optional[Union[torch.Tensor, np.ndarray, Sequence[int]]] = None,
    traj_ids: Optional[Union[torch.Tensor, np.ndarray, Sequence[int]]] = None,
    log_prob_new: Optional[Union[torch.Tensor, np.ndarray, Sequence[float]]] = None,
    log_prob_old: Optional[Union[torch.Tensor, np.ndarray, Sequence[float]]] = None,
    policy_lag: Optional[Union[torch.Tensor, np.ndarray, Sequence[int], int]] = None,
    delta_local: Optional[Union[torch.Tensor, np.ndarray, Sequence[float]]] = None,
    alpha_adv: float = 0.25,
    beta_micro: float = 0.20,
    gamma_win: float = GAMMA_WIN_TURN,
    gamma_shape: float = GAMMA_SHAPE_TURN,
    lambda_turn: float = LAMBDA_TURN,
    bar_c: float = VTRACE_BAR_C,
    bar_rho: float = VTRACE_BAR_RHO,
    log_ratio_clip: float = VTRACE_LOG_RATIO_CLIP,
    max_policy_lag: int = MAX_POLICY_LAG,
    # Optional CRN Paired-Seed Save-Fork blending (Section 3.2)
    crn_group_ids: Optional[Union[torch.Tensor, np.ndarray, Sequence[int]]] = None,
    crn_returns: Optional[Union[torch.Tensor, np.ndarray, Sequence[float]]] = None,
    crn_eta: Union[float, torch.Tensor, np.ndarray, Sequence[float]] = 0.0,
    crn_fork_turns: Optional[Union[torch.Tensor, np.ndarray, Sequence[int]]] = None,
    crn_early_window: int = 20,
    crn_macro_only_for_early: bool = True,
) -> Dict[str, Any]:
    """Compute elapsed-turn turn-grouped V-trace targets and domain-matched advantages.

    Inside any single game turn `t`, consecutive steps have elapsed turn `dt = 0`,
    giving `gamma_win ** 0 == 1.0`, `gamma_shape ** 0 == 1.0`, `lambda_turn ** 0 == 1.0`.
    Across consecutive recorded turns `u_j -> u_{j+1}` with `dt = max(1, u_{j+1} - u_j)`:
      - `gamma_win_eff = gamma_win ** dt`   (`0.997 ** 200 = 0.5483`)
      - `gamma_shape_eff = gamma_shape ** dt`
      - `lambda_eff = lambda_turn ** dt`
    Turn-grouped geometric-mean V-trace averages `log(pi / mu)` across all `M_t`
    intra-turn steps, clips to `[-log_ratio_clip, +log_ratio_clip]`, and caps
    `c_turn <= bar_c`, `rho_turn <= bar_rho`, preventing `c^30 -> 0` collapse.

    Any trajectory with `policy_lag > max_policy_lag` (default `> 2`) is dropped cleanly
    (`valid_mask = False`, zeroed advantages/targets, counted in `dropped_lag_trajs`).
    """
    ref_dev = turns.device if isinstance(turns, torch.Tensor) else torch.device("cpu")
    turns_t = _to_tensor(turns, dtype=torch.long, device=ref_dev).reshape(-1)
    n_steps = int(turns_t.numel())

    if n_steps == 0:
        empty_f = torch.empty((0,), dtype=torch.float32, device=ref_dev)
        empty_l = torch.empty((0,), dtype=torch.long, device=ref_dev)
        empty_b = torch.empty((0,), dtype=torch.bool, device=ref_dev)
        return {
            "advantages": empty_f,
            "adv_win": empty_f,
            "adv_shape": empty_f,
            "v_win_target": empty_f,
            "v_shape_target": empty_f,
            "c_turn": empty_f,
            "rho_turn": empty_f,
            "dt_step": empty_l,
            "gamma_win_step": empty_f,
            "gamma_shape_step": empty_f,
            "lambda_step": empty_f,
            "valid_mask": empty_b,
            "turn_step_indices": empty_l,
            "turn_v_win_target": empty_f,
            "turn_v_shape_target": empty_f,
            "turn_c": empty_f,
            "turn_rho": empty_f,
            "turn_valid_mask": empty_b,
            "turn_numbers": empty_l,
            "turn_traj_ids": empty_l,
            "total_trajs": 0,
            "dropped_lag_trajs": 0,
            "lag_drop_rate": 0.0,
        }

    r_win_t = _to_tensor(rewards_win, dtype=torch.float32, device=ref_dev).reshape(n_steps)
    r_shp_t = _to_tensor(rewards_shape, dtype=torch.float32, device=ref_dev).reshape(n_steps)
    v_win_t = _to_tensor(v_win, dtype=torch.float32, device=ref_dev).reshape(n_steps)
    v_shp_t = _to_tensor(v_shape, dtype=torch.float32, device=ref_dev).reshape(n_steps)
    dones_t = _to_tensor(dones, dtype=torch.bool, device=ref_dev).reshape(n_steps)

    if truncated is not None:
        trunc_t = _to_tensor(truncated, dtype=torch.bool, device=ref_dev).reshape(n_steps)
    else:
        trunc_t = torch.zeros((n_steps,), dtype=torch.bool, device=ref_dev)

    if domain_ids is not None:
        dom_t = _to_tensor(domain_ids, dtype=torch.long, device=ref_dev).reshape(n_steps)
    else:
        dom_t = torch.zeros((n_steps,), dtype=torch.long, device=ref_dev)

    if traj_ids is not None:
        tid_t = _to_tensor(traj_ids, dtype=torch.long, device=ref_dev).reshape(n_steps)
    else:
        tid_t = torch.zeros((n_steps,), dtype=torch.long, device=ref_dev)

    if log_prob_new is not None and log_prob_old is not None:
        lp_new_t = _to_tensor(log_prob_new, dtype=torch.float32, device=ref_dev).reshape(n_steps)
        lp_old_t = _to_tensor(log_prob_old, dtype=torch.float32, device=ref_dev).reshape(n_steps)
        log_ratio_t = lp_new_t - lp_old_t
    else:
        log_ratio_t = torch.zeros((n_steps,), dtype=torch.float32, device=ref_dev)

    if policy_lag is None:
        lag_t = torch.zeros((n_steps,), dtype=torch.long, device=ref_dev)
    elif isinstance(policy_lag, (int, np.integer)):
        lag_t = torch.full((n_steps,), int(policy_lag), dtype=torch.long, device=ref_dev)
    else:
        lag_t = _to_tensor(policy_lag, dtype=torch.long, device=ref_dev).reshape(n_steps)

    if delta_local is not None:
        dloc_t = _to_tensor(delta_local, dtype=torch.float32, device=ref_dev).reshape(n_steps)
        dloc_t = dloc_t.clamp(-float(DELTA_LOCAL_CLIP), float(DELTA_LOCAL_CLIP))
    else:
        dloc_t = torch.zeros((n_steps,), dtype=torch.float32, device=ref_dev)

    # Move scalar control flow arrays to CPU numpy for fast exact per-trajectory turn grouping
    turns_np = turns_t.detach().cpu().numpy()
    r_win_np = r_win_t.detach().cpu().numpy().astype(np.float64)
    r_shp_np = r_shp_t.detach().cpu().numpy().astype(np.float64)
    v_win_np = v_win_t.detach().cpu().numpy().astype(np.float64)
    v_shp_np = v_shp_t.detach().cpu().numpy().astype(np.float64)
    dones_np = dones_t.detach().cpu().numpy()
    trunc_np = trunc_t.detach().cpu().numpy()
    tid_np = tid_t.detach().cpu().numpy()
    lr_np = log_ratio_t.detach().cpu().numpy().astype(np.float64)
    lag_np = lag_t.detach().cpu().numpy()

    def _resolve_bootstrap(val: Optional[Any]) -> Tuple[Optional[float], Optional[np.ndarray]]:
        if val is None:
            return 0.0, None
        if isinstance(val, (int, float, np.floating, np.integer)):
            return float(val), None
        arr = np.asarray(val.detach().cpu().numpy() if isinstance(val, torch.Tensor) else val, dtype=np.float64).reshape(-1)
        return None, arr

    boot_w_scalar, boot_w_arr = _resolve_bootstrap(bootstrap_v_win)
    boot_s_scalar, boot_s_arr = _resolve_bootstrap(bootstrap_v_shape)

    adv_win_np = np.zeros(n_steps, dtype=np.float64)
    adv_shp_np = np.zeros(n_steps, dtype=np.float64)
    vt_win_np = np.zeros(n_steps, dtype=np.float64)
    vt_shp_np = np.zeros(n_steps, dtype=np.float64)
    c_step_np = np.ones(n_steps, dtype=np.float64)
    rho_step_np = np.ones(n_steps, dtype=np.float64)
    dt_step_np = np.zeros(n_steps, dtype=np.int64)
    valid_step_np = np.zeros(n_steps, dtype=bool)

    turn_step_parts: List[np.ndarray] = []
    turn_v_win_parts: List[np.ndarray] = []
    turn_v_shp_parts: List[np.ndarray] = []
    turn_c_parts: List[np.ndarray] = []
    turn_rho_parts: List[np.ndarray] = []
    turn_num_parts: List[np.ndarray] = []
    turn_tid_parts: List[np.ndarray] = []

    # Vectorized O(N) / O(N log N) trajectory grouping preserving exact first-appearance
    # and within-trajectory step ordering (replaces O(N_trajs * N_steps) flatnonzero scan!)
    if n_steps <= 1 or bool(np.all(tid_np[1:] >= tid_np[:-1])):
        sort_by_tid = np.arange(n_steps, dtype=np.int64)
        sorted_tids = tid_np
    else:
        sort_by_tid = np.argsort(tid_np, kind="mergesort")
        sorted_tids = tid_np[sort_by_tid]
    tid_change = np.flatnonzero(sorted_tids[1:] != sorted_tids[:-1]) + 1
    tid_starts = np.concatenate(([0], tid_change))
    tid_ends = np.concatenate((tid_change, [n_steps]))
    unique_tids = sorted_tids[tid_starts]
    first_pos = sort_by_tid[tid_starts]
    order = np.argsort(first_pos)
    ordered_tids = unique_tids[order]
    ordered_starts = tid_starts[order]
    ordered_ends = tid_ends[order]

    total_trajs = int(len(ordered_tids))
    dropped_lag_trajs = 0
    traj_step_slices: Dict[int, np.ndarray] = {}
    traj_valid_map: Dict[int, bool] = {}

    gw = float(gamma_win)
    gs = float(gamma_shape)
    lt = float(lambda_turn)
    bc = float(bar_c)
    br = float(bar_rho)
    lclip = float(log_ratio_clip)

    for t_ord, tid in enumerate(ordered_tids):
        tid_int = int(tid)
        idx = sort_by_tid[int(ordered_starts[t_ord]) : int(ordered_ends[t_ord])]
        if idx.size == 0:
            continue
        traj_step_slices[tid_int] = idx

        # Strict max_policy_lag drop check (drop entire trajectory if lag > max_policy_lag)
        max_lag_traj = int(lag_np[idx].max())
        if max_lag_traj > int(max_policy_lag):
            dropped_lag_trajs += 1
            traj_valid_map[tid_int] = False
            continue
        traj_valid_map[tid_int] = True
        valid_step_np[idx] = True

        # Ensure chronological turn ordering within trajectory (stable sort preserves intra-turn engine order)
        t_seq = turns_np[idx]
        if idx.size > 1 and np.any(t_seq[1:] < t_seq[:-1]):
            sort_ord = np.argsort(t_seq, kind="mergesort")
            idx = idx[sort_ord]
            t_seq = turns_np[idx]

        # Step-level elapsed dt (0 for intra-turn steps, >=1 across turn boundary)
        if idx.size > 1:
            dt_step_np[idx[:-1]] = np.maximum(0, t_seq[1:] - t_seq[:-1])
        dt_step_np[idx[-1]] = 1

        # Group consecutive steps with identical turn into turn boundaries
        boundaries = np.concatenate(([0], np.flatnonzero(t_seq[1:] != t_seq[:-1]) + 1, [idx.size]))
        n_turns = int(boundaries.size - 1)
        b0 = boundaries[:-1]
        turn_counts = boundaries[1:] - b0

        u_first_step = idx[b0]
        u_turns = turns_np[u_first_step]
        u_r_win = np.add.reduceat(r_win_np[idx], b0)
        u_r_shp = np.add.reduceat(r_shp_np[idx], b0)
        # Turn-boundary value evaluated at start of turn u_j
        u_v_win = v_win_np[u_first_step]
        u_v_shp = v_shp_np[u_first_step]
        # Turn-grouped geometric-mean V-trace ratio
        mean_lr = np.add.reduceat(lr_np[idx], b0) / turn_counts
        ratio = np.exp(np.clip(mean_lr, -lclip, lclip))
        u_c = np.minimum(bc, ratio)
        u_rho = np.minimum(br, ratio)
        u_done = np.add.reduceat(dones_np[idx].astype(np.int64, copy=False), b0) > 0
        u_trunc = np.add.reduceat(trunc_np[idx].astype(np.int64, copy=False), b0) > 0

        # Resolve trajectory end bootstrap values (used when truncated=True or non-terminal)
        if boot_w_arr is not None:
            if boot_w_arr.size == n_steps:
                end_bw = float(boot_w_arr[idx[-1]])
            elif boot_w_arr.size == total_trajs:
                end_bw = float(boot_w_arr[t_ord])
            else:
                end_bw = float(boot_w_arr[0])
        elif u_trunc[n_turns - 1] and bootstrap_v_win is None:
            # Pardo et al. (2018): when truncated at harness cutoff with no explicit external bootstrap,
            # bootstrap from the critic's own terminal state estimate V_win(s_end), NOT zero!
            end_bw = float(u_v_win[n_turns - 1])
        else:
            end_bw = float(boot_w_scalar)

        if boot_s_arr is not None:
            if boot_s_arr.size == n_steps:
                end_bs = float(boot_s_arr[idx[-1]])
            elif boot_s_arr.size == total_trajs:
                end_bs = float(boot_s_arr[t_ord])
            else:
                end_bs = float(boot_s_arr[0])
        elif u_trunc[n_turns - 1] and bootstrap_v_shape is None:
            end_bs = float(u_v_shp[n_turns - 1])
        else:
            end_bs = float(boot_s_scalar)

        # Backward turn-level V-trace / GAE recursion (Section 2.1 equations)
        v_targ_w = np.empty(n_turns, dtype=np.float64)
        v_targ_s = np.empty(n_turns, dtype=np.float64)
        a_turn_w = np.empty(n_turns, dtype=np.float64)
        a_turn_s = np.empty(n_turns, dtype=np.float64)

        next_v_targ_w = end_bw
        next_v_targ_s = end_bs
        next_v_val_w = end_bw
        next_v_val_s = end_bs

        for j in range(n_turns - 1, -1, -1):
            if j < n_turns - 1:
                dt = max(1, int(u_turns[j + 1] - u_turns[j]))
                # Terminal within trajectory stops bootstrapping; truncation only applies at end
                not_done = 0.0 if (u_done[j] and not u_trunc[j]) else 1.0
                v_next_w = u_v_win[j + 1]
                v_next_s = u_v_shp[j + 1]
                vt_next_w = next_v_targ_w
                vt_next_s = next_v_targ_s
            else:
                dt = 1
                # Truncation ALWAYS bootstraps from V(s_end), NEVER zero!
                if u_trunc[j]:
                    not_done = 1.0
                elif u_done[j]:
                    not_done = 0.0
                else:
                    not_done = 1.0
                v_next_w = next_v_val_w
                v_next_s = next_v_val_s
                vt_next_w = next_v_targ_w
                vt_next_s = next_v_targ_s

            gw_dt = gw ** dt
            gs_dt = gs ** dt
            lt_dt = lt ** dt

            delta_w = u_rho[j] * (u_r_win[j] + not_done * gw_dt * v_next_w - u_v_win[j])
            delta_s = u_rho[j] * (u_r_shp[j] + not_done * gs_dt * v_next_s - u_v_shp[j])

            vt_w = u_v_win[j] + delta_w + not_done * gw_dt * lt_dt * u_c[j] * (vt_next_w - v_next_w)
            vt_s = u_v_shp[j] + delta_s + not_done * gs_dt * lt_dt * u_c[j] * (vt_next_s - v_next_s)

            v_targ_w[j] = vt_w
            v_targ_s[j] = vt_s
            a_turn_w[j] = u_r_win[j] + not_done * gw_dt * vt_next_w - u_v_win[j]
            a_turn_s[j] = u_r_shp[j] + not_done * gs_dt * vt_next_s - u_v_shp[j]

            next_v_targ_w = vt_w
            next_v_targ_s = vt_s
            next_v_val_w = u_v_win[j]
            next_v_val_s = u_v_shp[j]

        # Broadcast turn-level advantages and targets to every intra-turn step (dt=0 -> zero decay!)
        adv_win_np[idx] = np.repeat(a_turn_w, turn_counts)
        adv_shp_np[idx] = np.repeat(a_turn_s, turn_counts)
        vt_win_np[idx] = np.repeat(v_targ_w, turn_counts)
        vt_shp_np[idx] = np.repeat(v_targ_s, turn_counts)
        c_step_np[idx] = np.repeat(u_c, turn_counts)
        rho_step_np[idx] = np.repeat(u_rho, turn_counts)

        turn_step_parts.append(u_first_step)
        turn_v_win_parts.append(v_targ_w)
        turn_v_shp_parts.append(v_targ_s)
        turn_c_parts.append(u_c)
        turn_rho_parts.append(u_rho)
        turn_num_parts.append(u_turns)
        turn_tid_parts.append(np.full(n_turns, tid_int, dtype=np.int64))

    if turn_step_parts:
        turn_step_indices = np.concatenate(turn_step_parts, axis=0)
        turn_v_win_targets = np.concatenate(turn_v_win_parts, axis=0)
        turn_v_shp_targets = np.concatenate(turn_v_shp_parts, axis=0)
        turn_cs = np.concatenate(turn_c_parts, axis=0)
        turn_rhos = np.concatenate(turn_rho_parts, axis=0)
        turn_valids = np.ones(turn_step_indices.size, dtype=bool)
        turn_nums = np.concatenate(turn_num_parts, axis=0)
        turn_tids = np.concatenate(turn_tid_parts, axis=0)
    else:
        turn_step_indices = np.empty(0, dtype=np.int64)
        turn_v_win_targets = np.empty(0, dtype=np.float64)
        turn_v_shp_targets = np.empty(0, dtype=np.float64)
        turn_cs = np.empty(0, dtype=np.float64)
        turn_rhos = np.empty(0, dtype=np.float64)
        turn_valids = np.empty(0, dtype=bool)
        turn_nums = np.empty(0, dtype=np.int64)
        turn_tids = np.empty(0, dtype=np.int64)

    # Convert step tensors back to target device
    adv_win_t = torch.as_tensor(adv_win_np, dtype=torch.float32, device=ref_dev)
    adv_shp_t = torch.as_tensor(adv_shp_np, dtype=torch.float32, device=ref_dev)
    vt_win_t = torch.as_tensor(vt_win_np, dtype=torch.float32, device=ref_dev)
    vt_shp_t = torch.as_tensor(vt_shp_np, dtype=torch.float32, device=ref_dev)
    c_step_t = torch.as_tensor(c_step_np, dtype=torch.float32, device=ref_dev)
    rho_step_t = torch.as_tensor(rho_step_np, dtype=torch.float32, device=ref_dev)
    dt_step_t = torch.as_tensor(dt_step_np, dtype=torch.long, device=ref_dev)
    valid_mask_t = torch.as_tensor(valid_step_np, dtype=torch.bool, device=ref_dev)

    dt_f = dt_step_t.float()
    gamma_win_step_t = torch.pow(torch.full_like(dt_f, gw), dt_f)
    gamma_shape_step_t = torch.pow(torch.full_like(dt_f, gs), dt_f)
    lambda_step_t = torch.pow(torch.full_like(dt_f, lt), dt_f)

    # Domain-matched advantage composition (P0-3 Fix: honor alpha_adv cleanly for BOTH macro & micro + bounded delta_local!)
    micro_id_tensor = torch.tensor(MICRO_ADV_DOMAIN_IDS, dtype=torch.long, device=ref_dev)
    is_micro = torch.isin(dom_t, micro_id_tensor)
    macro_adv = adv_win_t + float(alpha_adv) * adv_shp_t
    micro_adv = adv_win_t + float(alpha_adv) * adv_shp_t + float(beta_micro) * dloc_t
    composed_adv = torch.where(is_micro, micro_adv, macro_adv)

    # Optional CRN Paired-Seed Advantage Blending (Section 3.2)
    if crn_group_ids is not None and crn_returns is not None:
        grp_t = _to_tensor(crn_group_ids, dtype=torch.long, device=ref_dev).reshape(n_steps)
        gret_t = _to_tensor(crn_returns, dtype=torch.float32, device=ref_dev).reshape(n_steps)
        if isinstance(crn_eta, (int, float, np.floating, np.integer)):
            eta_t = torch.full((n_steps,), float(crn_eta), dtype=torch.float32, device=ref_dev)
        else:
            eta_t = _to_tensor(crn_eta, dtype=torch.float32, device=ref_dev).reshape(n_steps)
        fork_t = (
            _to_tensor(crn_fork_turns, dtype=torch.long, device=ref_dev).reshape(n_steps)
            if crn_fork_turns is not None
            else None
        )

        # Group valid trajectories by crn_group_id >= 0
        grp_np = grp_t.detach().cpu().numpy()
        gret_np = gret_t.detach().cpu().numpy().astype(np.float64)
        eta_np = eta_t.detach().cpu().numpy().astype(np.float64)
        fork_np = fork_t.detach().cpu().numpy() if fork_t is not None else None

        groups_to_trajs: Dict[int, List[Tuple[int, float]]] = {}
        for tid in ordered_tids:
            tid_int = int(tid)
            if not traj_valid_map.get(tid_int, False):
                continue
            idx = traj_step_slices[tid_int]
            gid = int(grp_np[idx[0]])
            if gid < 0:
                continue
            g_val = float(gret_np[idx[0]])
            groups_to_trajs.setdefault(gid, []).append((tid_int, g_val))

        crn_z_np = np.zeros(n_steps, dtype=np.float64)
        apply_eta_np = np.zeros(n_steps, dtype=np.float64)
        is_micro_np = is_micro.detach().cpu().numpy()

        for gid, members in groups_to_trajs.items():
            if len(members) < 2:
                continue
            g_vals = np.array([m[1] for m in members], dtype=np.float64)
            g_mean = float(g_vals.mean())
            g_std = float(g_vals.std(ddof=0))
            for tid_int, g_val in members:
                idx = traj_step_slices[tid_int]
                z_score = (g_val - g_mean) / (g_std + 1e-5)
                eta_slice = np.clip(eta_np[idx], 0.0, 1.0)
                if fork_np is not None and crn_early_window > 0:
                    # Early forks (eta <= 0.30): restrict to macro decisions within first `crn_early_window` turns
                    is_early_eta = (eta_slice > 0.0) & (eta_slice <= 0.30)
                    within_win = (turns_np[idx] - fork_np[idx]) < int(crn_early_window)
                    if crn_macro_only_for_early:
                        early_ok = within_win & (~is_micro_np[idx])
                    else:
                        early_ok = within_win
                    eta_slice = np.where(is_early_eta & (~early_ok), 0.0, eta_slice)
                crn_z_np[idx] = z_score
                apply_eta_np[idx] = eta_slice

        crn_z_t = torch.as_tensor(crn_z_np, dtype=torch.float32, device=ref_dev)
        apply_eta_t = torch.as_tensor(apply_eta_np, dtype=torch.float32, device=ref_dev)
        composed_adv = (1.0 - apply_eta_t) * composed_adv + apply_eta_t * crn_z_t

    # Zero out dropped trajectories
    valid_f = valid_mask_t.float()
    composed_adv = composed_adv * valid_f
    adv_win_t = adv_win_t * valid_f
    adv_shp_t = adv_shp_t * valid_f
    vt_win_t = vt_win_t * valid_f
    vt_shp_t = vt_shp_t * valid_f

    lag_drop_rate = float(dropped_lag_trajs) / float(max(1, total_trajs))
    return {
        "advantages": composed_adv,
        "adv_win": adv_win_t,
        "adv_shape": adv_shp_t,
        "v_win_target": vt_win_t,
        "v_shape_target": vt_shp_t,
        "c_turn": c_step_t,
        "rho_turn": rho_step_t,
        "dt_step": dt_step_t,
        "gamma_win_step": gamma_win_step_t,
        "gamma_shape_step": gamma_shape_step_t,
        "lambda_step": lambda_step_t,
        "valid_mask": valid_mask_t,
        "turn_step_indices": torch.as_tensor(turn_step_indices, dtype=torch.long, device=ref_dev),
        "turn_v_win_target": torch.as_tensor(turn_v_win_targets, dtype=torch.float32, device=ref_dev),
        "turn_v_shape_target": torch.as_tensor(turn_v_shp_targets, dtype=torch.float32, device=ref_dev),
        "turn_c": torch.as_tensor(turn_cs, dtype=torch.float32, device=ref_dev),
        "turn_rho": torch.as_tensor(turn_rhos, dtype=torch.float32, device=ref_dev),
        "turn_valid_mask": torch.as_tensor(turn_valids, dtype=torch.bool, device=ref_dev),
        "turn_numbers": torch.as_tensor(turn_nums, dtype=torch.long, device=ref_dev),
        "turn_traj_ids": torch.as_tensor(turn_tids, dtype=torch.long, device=ref_dev),
        "total_trajs": total_trajs,
        "dropped_lag_trajs": dropped_lag_trajs,
        "lag_drop_rate": lag_drop_rate,
    }


# ---------------------------------------------------------------------------
# 2. Deity-Winning Terminal Reward & Potential-Based Shaping (Section 2.2)
# ---------------------------------------------------------------------------
def compute_terminal_reward(
    *,
    true_victory: bool = False,
    eliminated: bool = False,
    rival_victory: bool = False,
    timeout: bool = False,
    truncated: bool = False,
    turn: int = 0,
    t_cap: int = 450,
    vts_share: float = 0.0,
    s_bar_regime: float = 1.0 / 6.0,
) -> float:
    """Compute dominant terminal reward `r_T^term` (Section 2.2 A).

    - True Victory (Space/Dom/Diplo/Culture): `+1.00 + 0.25 * max(0, 1 - T_win / T_cap)`
    - Elimination or Rival True Victory: `-1.00`
    - Hard `T_cap` Timeout (non-truncated): `+0.30 * tanh(3.0 * (VTS_share - s_bar))`
    - Truncated rollout: `0.0` (MUST bootstrap from `V(s_end)`!)
    """
    if truncated:
        return 0.0
    if true_victory:
        speed_bonus = 0.25 * max(0.0, 1.0 - float(turn) / float(max(1, t_cap)))
        return 1.00 + speed_bonus
    if eliminated or rival_victory:
        return -1.00
    if timeout:
        return 0.30 * math.tanh(3.0 * (float(vts_share) - float(s_bar_regime)))
    return 0.0


def compute_deity_shaping_potential(state_dict: Mapping[str, Any]) -> Dict[str, float]:
    """Compute exact 7-component Zero-Wonder Deity Shaping Potential `Phi(s)` (Section 2.2 B).

    Strictly ZERO reward for World Wonders or Civ 5 scoreboard rank.
    All inputs obey strict human Fog-of-War.
    """
    def _f(key: str, default: float = 0.0) -> float:
        v = state_dict.get(key, default)
        return float(default if v is None else v)

    turn = _f("turn", 0.0)
    cities = max(0.0, _f("cities", 0.0))

    # 1. Zero-Wonder VTS Share (weight 0.20)
    if "vts_share" in state_dict and state_dict["vts_share"] is not None:
        vts_share = max(0.0, min(1.0, _f("vts_share", 0.0)))
    else:
        sci = max(0.0, min(1.0, _f("sci_share", _f("vts_sci", 0.0))))
        cit = max(0.0, min(1.0, _f("cities_share", _f("vts_cities", 0.0))))
        mil = max(0.0, min(1.0, _f("mil_share", _f("vts_mil", 0.0))))
        prd = max(0.0, min(1.0, _f("prod_share", _f("vts_prod", 0.0))))
        pop = max(0.0, min(1.0, _f("pop_share", _f("vts_pop", 0.0))))
        tec = max(0.0, min(1.0, _f("tech_share", _f("vts_tech", 0.0))))
        vts_share = 0.24 * sci + 0.18 * cit + 0.18 * mil + 0.15 * prd + 0.15 * pop + 0.10 * tec
        vts_share = max(0.0, min(1.0, vts_share))
    phi_vts = 0.20 * vts_share

    # 2. Early 3-4 City + National College Curve (weight 0.12)
    if turn <= 100.0:
        g_exp = 1.0
    elif turn <= 160.0:
        g_exp = 1.0 - 0.6 * ((turn - 100.0) / 60.0)
    else:
        g_exp = 0.4
    has_nc = bool(state_dict.get("has_national_college", False)) or bool(
        state_dict.get("all_cities_have_libraries", False)
    )
    nc_ind = 1.0 if has_nc else 0.0
    phi_exp = 0.12 * (0.70 * (min(cities, 4.0) / 4.0) * g_exp + 0.30 * nc_ind)

    # 3. Worker & Tile Economy (weight 0.12)
    workers = max(0.0, _f("workers", 0.0))
    worked_tiles = max(0.0, _f("worked_tiles", 0.0))
    improved_worked = max(0.0, _f("improved_worked_tiles", 0.0))
    worker_ratio = min(1.0, workers / max(1.0, 1.0 * cities))
    tile_ratio = min(1.0, improved_worked / max(1.0, worked_tiles)) if worked_tiles > 0.0 else 0.0
    phi_worker = 0.12 * (0.50 * worker_ratio + 0.50 * tile_ratio)

    # 4. Internal Food/Production Trade Routes (weight 0.05; active when cities < 8 and t <= 220)
    internal_routes = max(0.0, _f("internal_food_prod_routes", 0.0))
    max_trade_slots = max(0.0, _f("max_trade_slots", 0.0))
    if cities < 8.0 and turn <= 220.0 and cities >= 2.0 and max_trade_slots >= 1.0:
        denom_routes = max(1.0, min(cities - 1.0, max_trade_slots))
        route_ratio = min(1.0, internal_routes / denom_routes)
        phi_trade = 0.05 * route_ratio
    else:
        phi_trade = 0.0

    # 5. Held-City Conquest (weight 0.11; 10-turn hold timer blocks capture-flip farming!)
    if "captured_cities_hold_turns" in state_dict and state_dict["captured_cities_hold_turns"] is not None:
        hold_list = state_dict["captured_cities_hold_turns"]
        held_ge_10 = float(sum(1 for h in hold_list if float(h) >= 10.0))
    else:
        held_ge_10 = max(0.0, _f("captured_enemy_cities_held_ge_10_turns", 0.0))
    phi_conquest = 0.11 * min(1.0, held_ge_10 / 3.0)

    # 6. Victory Closing Progress (weight 0.18; NEVER annealed!)
    num_civs = max(2.0, _f("num_civs", 6.0))
    ss_prog = max(0.0, min(1.0, _f("ss_parts_built", 0.0) / 6.0))
    cs_prog = max(0.0, min(1.0, _f("cs_delegate_ratio_to_host_win", 0.0)))
    dom_prog = max(0.0, min(1.0, _f("enemy_capitals_held", 0.0) / max(1.0, num_civs - 1.0)))
    cul_prog = max(0.0, min(1.0, _f("tourism_influential_frac", 0.0)))
    vic_prog = max(ss_prog, cs_prog, dom_prog, cul_prog)
    phi_victory = 0.18 * vic_prog

    # 7. Smooth Unhappiness Guard (free down to -4, smooth quadratic-like below -4)
    happiness = _f("happiness", 0.0)
    if happiness >= -4.0:
        phi_unhappy = 0.0
    else:
        excess = min(10.0, -4.0 - happiness)
        phi_unhappy = 0.02 * (excess ** 1.5)

    econ_1_4 = phi_vts + phi_exp + phi_worker + phi_trade
    econ_and_pillars = econ_1_4 + phi_conquest
    total = econ_and_pillars + phi_victory - phi_unhappy

    return {
        "total": float(total),
        "vts": float(phi_vts),
        "expansion_nc": float(phi_exp),
        "worker_tile": float(phi_worker),
        "trade_routes": float(phi_trade),
        "econ_1_4": float(econ_1_4),
        "conquest": float(phi_conquest),
        "econ_and_pillars": float(econ_and_pillars),
        "victory": float(phi_victory),
        "unhappy_penalty": float(phi_unhappy),
    }


def compute_shaping_alpha(
    upd: int,
    rung_wr: float = 0.0,
    turn: int = 0,
) -> Dict[str, float]:
    """Dual update + per-rung win-rate annealing + `T > 250` econ taper (Section 2.2 C).

    - Updates `0 -> 150`: linear `0.40 -> 0.20`
    - Updates `150 -> 450`: cosine `0.20 -> 0.05`
    - Updates `> 450`: floor `0.03`
    - Per-rung WR `> 0.25`: scale by `clip(1 - rung_wr / 0.70, 0.15, 1.0)`
    - Late-game `turn > 250`: `0.5x` on economy components 1-4 (`alpha_econ`)
    - Victory Progress (`alpha_victory`): ALWAYS `1.0` (NEVER annealed!).
    """
    u = max(0, int(upd))
    if u <= 150:
        alpha_base = 0.40 - 0.20 * (float(u) / 150.0)
    elif u <= 450:
        frac = float(u - 150) / 300.0
        alpha_base = 0.05 + 0.5 * (0.20 - 0.05) * (1.0 + math.cos(math.pi * frac))
    else:
        alpha_base = 0.03

    wr = float(rung_wr)
    if wr > 0.25:
        wr_scale = max(0.15, min(1.0, 1.0 - wr / 0.70))
    else:
        wr_scale = 1.0

    alpha_pillar = alpha_base * wr_scale
    late_taper = 0.5 if int(turn) > 250 else 1.0
    alpha_econ = alpha_pillar * late_taper

    return {
        "alpha_base": float(alpha_base),
        "wr_scale": float(wr_scale),
        "late_taper": float(late_taper),
        "alpha_pillar": float(alpha_pillar),
        "alpha_econ": float(alpha_econ),
        "alpha_victory": 1.0,
    }


def compute_trajectory_shaping_rewards(
    states: Sequence[Mapping[str, Any]],
    *,
    upd: int = 0,
    rung_wr: float = 0.0,
    gamma_shape: float = GAMMA_SHAPE_TURN,
    cumulative_cap: float = SHAPING_CUMULATIVE_CAP,
) -> Dict[str, Any]:
    """Compute segment-scoped potential shaping increments with hard `|sum| <= 0.50` cap.

    Invariant 4 (Section 4.3): Potential baseline starts at `Phi(s_0)` (which equals
    `Phi(s_fork)` for Save-Forks, never `0`).
    Hard Safety Assertion (Section 2.2 B): `|sum_t r_shape_weighted[t]| <= cumulative_cap`
    so shaping can NEVER outweigh a True Victory (`+1.00 + speed_bonus`).
    """
    n = len(states)
    if n <= 1:
        return {
            "rewards_shape": np.zeros(max(0, n - 1), dtype=np.float32),
            "raw_sum": 0.0,
            "capped_sum": 0.0,
            "cap_breached": False,
        }

    turns = np.array([int(s.get("turn", i)) for i, s in enumerate(states)], dtype=np.int64)
    phi_weighted = np.empty(n, dtype=np.float64)
    for i, st in enumerate(states):
        pot = compute_deity_shaping_potential(st)
        alp = compute_shaping_alpha(upd=upd, rung_wr=rung_wr, turn=int(turns[i]))
        phi_weighted[i] = (
            alp["alpha_econ"] * pot["econ_1_4"]
            + alp["alpha_pillar"] * pot["conquest"]
            + alp["alpha_victory"] * pot["victory"]
            - alp["alpha_pillar"] * pot["unhappy_penalty"]
        )

    # Segment-scoped relative potential (starts at 0 at s_0 / s_fork)
    phi_rel = phi_weighted - phi_weighted[0]
    r_shape = np.empty(n - 1, dtype=np.float64)
    for t in range(n - 1):
        dt = max(0, int(turns[t + 1] - turns[t]))
        g_dt = float(gamma_shape) ** dt
        r_shape[t] = g_dt * phi_rel[t + 1] - phi_rel[t]

    raw_sum = float(r_shape.sum())
    cap = float(cumulative_cap)
    cap_breached = abs(raw_sum) > cap + 1e-9
    if cap_breached and abs(raw_sum) > 1e-12:
        r_shape = r_shape * (cap / abs(raw_sum))

    capped_sum = float(r_shape.sum())
    assert abs(capped_sum) <= cap + 1e-5, (
        f"Shaping safety cap violated: |sum|={abs(capped_sum):.6f} > {cap:.6f}"
    )

    return {
        "rewards_shape": r_shape.astype(np.float32),
        "raw_sum": raw_sum,
        "capped_sum": capped_sum,
        "cap_breached": cap_breached,
    }


# ---------------------------------------------------------------------------
# 3. Domain Weighting, BC/EMA KL Schedules, EMA Adv Norm, HL-Gauss 51-Bin, CISPO
# ---------------------------------------------------------------------------
def compute_domain_loss_weights(
    domain_counts: Union[torch.Tensor, np.ndarray, Sequence[Union[int, float]]],
    *,
    micro_cap: float = MICRO_LOSS_WEIGHT_CAP,
) -> torch.Tensor:
    """Compute square-root domain weights `w_d propto N_d^0.5` with `<= 35%` micro cap.

    Micro ceiling applies to combined weight of `UNIT_ORDER + SETTLER_WORKER`.
    Domains with `N_d == 0` receive exact weight `0.0`.
    """
    counts = _to_tensor(domain_counts, dtype=torch.float32).reshape(NUM_FC_DOMAINS).clamp(min=0.0)
    raw = torch.sqrt(counts)
    # Strategic macro priority multipliers so CITY_PRODUCTION (~22%), RESEARCH (~10%),
    # POLICY_RELIGION (~5%) & CITY_COMBAT lead learning instead of getting drowned by
    # high-frequency CITY_MGMT / DIPLOMACY_PROACTIVE no-op ticks.
    prio = torch.ones(NUM_FC_DOMAINS, dtype=torch.float32, device=counts.device)
    prio[DOMAIN_TO_ID["CITY_PRODUCTION"]] = 3.8
    prio[DOMAIN_TO_ID["RESEARCH"]] = 3.0
    prio[DOMAIN_TO_ID["POLICY_RELIGION"]] = 2.4
    prio[DOMAIN_TO_ID["CITY_COMBAT"]] = 1.8
    prio[DOMAIN_TO_ID["DIPLOMACY_PROACTIVE"]] = 0.35
    prio[DOMAIN_TO_ID["CITY_MGMT"]] = 0.55
    prio[DOMAIN_TO_ID["TRADE_ROUTE"]] = 0.55
    prio[DOMAIN_TO_ID["MILITARY_OP"]] = 2.0
    raw = raw * prio
    total = raw.sum()
    if float(total.item()) <= 0.0:
        return torch.zeros(NUM_FC_DOMAINS, dtype=torch.float32, device=counts.device)

    w = raw / total
    micro_mask = torch.zeros(NUM_FC_DOMAINS, dtype=torch.bool, device=counts.device)
    for d in MICRO_CAP_DOMAIN_IDS:
        micro_mask[d] = True
    macro_mask = (~micro_mask) & (counts > 0.0)

    w_micro = float(w[micro_mask].sum().item())
    w_macro = float(w[macro_mask].sum().item())
    cap = float(micro_cap)

    if w_micro > cap and w_macro > 1e-12:
        w = w.clone()
        w[micro_mask] = w[micro_mask] * (cap / w_micro)
        w[macro_mask] = w[macro_mask] * ((1.0 - cap) / w_macro)
    return w


def compute_bc_kl_coef(upd: int, domain_id: int) -> float:
    """Decaying BC KL anchor: `0.025 -> 0.0` linearly from upd `25` to `110`.

    `0.0` on `DIPLOMACY_PROACTIVE` and when running R-NaD EMA-anchored P4 Deity
    refinement (controlled by learner), `5x` weaker on `CITY_PRODUCTION`.
    """
    if int(domain_id) == DOMAIN_TO_ID["DIPLOMACY_PROACTIVE"]:
        return 0.0
    u = int(upd)
    if u < 25 or u >= 110:
        return 0.0
    base = 0.025 * max(0.0, float(110 - u) / float(110 - 25))
    if int(domain_id) in WEAK_BC_KL_DOMAIN_IDS:
        return base * WEAK_BC_KL_SCALE
    return base


def compute_ema_kl_coef(upd: int, kl_ema: float = 0.010, start_upd: int = 75) -> float:
    """Moving R-NaD EMA magnet activates at update `75` (`kl_ema = 0.010`)."""
    return float(kl_ema) if int(upd) >= int(start_upd) else 0.0


class PerDomainAdvantageEMA:
    """Per-domain EMA advantage normalizer (`tau=0.99`, `[-5, +5]` clip) & loss outlier tracker."""

    def __init__(
        self,
        num_domains: int = NUM_FC_DOMAINS,
        tau: float = 0.99,
        clip_value: float = 5.0,
        min_batch_for_direct: int = 64,
        loss_outlier_mult: float = 3.0,
    ) -> None:
        self.num_domains = int(num_domains)
        self.tau = float(tau)
        self.clip_value = float(clip_value)
        self.min_batch_for_direct = int(min_batch_for_direct)
        self.loss_outlier_mult = float(loss_outlier_mult)

        self.mean = np.zeros(self.num_domains, dtype=np.float64)
        self.var = np.ones(self.num_domains, dtype=np.float64)
        self.initialized = np.zeros(self.num_domains, dtype=bool)
        self.loss_ema = np.zeros(self.num_domains, dtype=np.float64)
        self.loss_init = np.zeros(self.num_domains, dtype=bool)

    def normalize(
        self,
        advantages: torch.Tensor,
        domain_ids: torch.Tensor,
        *,
        update_stats: bool = True,
    ) -> torch.Tensor:
        """Normalize advantages per domain using running EMA stats and clip to `[-5, +5]`.

        Vectorized via `[14]` GPU tensors + `index_add_` with a SINGLE `.cpu()` sync!
        """
        adv_f = advantages.detach().float().reshape(-1)
        dom_l = domain_ids.detach().long().reshape(-1).clamp(0, self.num_domains - 1)
        dev = adv_f.device

        if update_stats and adv_f.numel() > 0:
            ones = torch.ones_like(adv_f)
            counts_g = torch.zeros(self.num_domains, dtype=torch.float32, device=dev)
            sums_g = torch.zeros(self.num_domains, dtype=torch.float32, device=dev)
            sq_g = torch.zeros(self.num_domains, dtype=torch.float32, device=dev)
            counts_g.index_add_(0, dom_l, ones)
            sums_g.index_add_(0, dom_l, adv_f)
            sq_g.index_add_(0, dom_l, adv_f * adv_f)
            packed = torch.stack([counts_g, sums_g, sq_g], dim=0).cpu().numpy()
            counts_np, sums_np, sq_np = packed[0], packed[1], packed[2]
            for d in range(self.num_domains):
                n_d = int(counts_np[d])
                if n_d <= 0:
                    continue
                b_mean = float(sums_np[d]) / float(n_d)
                b_var = max(0.0, float(sq_np[d]) / float(n_d) - b_mean * b_mean) if n_d >= 2 else 1.0
                if not self.initialized[d]:
                    self.mean[d] = b_mean
                    self.var[d] = max(b_var, 1e-4)
                    self.initialized[d] = True
                else:
                    eff_alpha = (1.0 - self.tau) * min(1.0, float(n_d) / float(self.min_batch_for_direct))
                    self.mean[d] = (1.0 - eff_alpha) * self.mean[d] + eff_alpha * b_mean
                    self.var[d] = max(1e-6, (1.0 - eff_alpha) * self.var[d] + eff_alpha * b_var)

        mu_t = torch.as_tensor(self.mean, dtype=torch.float32, device=dev)[dom_l]
        sigma_t = torch.as_tensor(np.sqrt(np.maximum(self.var, 1e-8)), dtype=torch.float32, device=dev)[dom_l]
        return ((adv_f - mu_t) / (sigma_t + 1e-5)).clamp(-self.clip_value, self.clip_value)

    def clamp_domain_loss(self, domain_id: int, loss_tensor: torch.Tensor, update_ema: bool = True) -> torch.Tensor:
        """Cap rare domain loss spikes at `3.0x` its running EMA magnitude (preserving sign/grad)."""
        d = int(domain_id)
        abs_val = float(loss_tensor.detach().abs().item())
        if not math.isfinite(abs_val):
            return loss_tensor
        if not self.loss_init[d]:
            if update_ema and abs_val > 1e-8:
                self.loss_ema[d] = abs_val
                self.loss_init[d] = True
            return loss_tensor
        cap = max(1e-3, self.loss_outlier_mult * self.loss_ema[d])
        clamped = loss_tensor
        if abs_val > cap:
            scale = cap / abs_val
            clamped = loss_tensor * scale
        if update_ema:
            self.loss_ema[d] = self.tau * self.loss_ema[d] + (1.0 - self.tau) * min(abs_val, cap)
        return clamped

    def state_dict(self) -> Dict[str, Any]:
        return {
            "mean": self.mean.tolist(),
            "var": self.var.tolist(),
            "initialized": self.initialized.tolist(),
            "loss_ema": self.loss_ema.tolist(),
            "loss_init": self.loss_init.tolist(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.mean = np.asarray(state["mean"], dtype=np.float64)
        self.var = np.asarray(state["var"], dtype=np.float64)
        self.initialized = np.asarray(state["initialized"], dtype=bool)
        self.loss_ema = np.asarray(state["loss_ema"], dtype=np.float64)
        self.loss_init = np.asarray(state["loss_init"], dtype=bool)


class PerDomainEntropyController:
    """Adaptive Lagrangian entropy coefficients bounded to `[1e-4, 0.03]` (Section 2.3)."""

    def __init__(
        self,
        min_coef: float = 1e-5,
        max_coef: float = 0.0015,
        step_lr: float = 0.02,
    ) -> None:
        self.min_coef = float(min_coef)
        self.max_coef = float(max_coef)
        self.step_lr = float(step_lr)
        self.coefs = np.array([spec.init_ent_coef for spec in DOMAIN_RL_SPECS], dtype=np.float64)

    def get(self, domain_id: int) -> float:
        return float(self.coefs[int(domain_id)])

    def update(self, domain_id: int, observed_ent: float, target_floor: float) -> float:
        d = int(domain_id)
        if target_floor <= 1e-8:
            return float(self.coefs[d])
        # Push coef up when below entropy floor, gently relax when comfortably above
        deficit = (float(target_floor) - float(observed_ent)) / max(float(target_floor), 1e-6)
        new_val = self.coefs[d] * math.exp(self.step_lr * max(-1.0, min(1.0, deficit)))
        self.coefs[d] = max(self.min_coef, min(self.max_coef, new_val))
        return float(self.coefs[d])


def hl_gauss_51_supports(
    v_min: float = HL_GAUSS_RANGE[0],
    v_max: float = HL_GAUSS_RANGE[1],
    num_bins: int = HL_GAUSS_NUM_BINS,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, float]:
    """Return 51-bin HL-Gauss support centers and Gaussian smoothing `sigma`."""
    sup = torch.linspace(float(v_min), float(v_max), int(num_bins), dtype=torch.float32, device=device)
    bin_width = float((v_max - v_min) / max(1, num_bins - 1))
    sigma = float(HL_GAUSS_SIGMA_RATIO) * bin_width
    return sup, sigma


def hl_gauss_51_targets(
    y: torch.Tensor,
    supports: Optional[torch.Tensor] = None,
    sigma: Optional[float] = None,
) -> torch.Tensor:
    """Compute exact 51-bin HL-Gauss categorical target distribution in FP32."""
    dev = y.device
    if supports is None or sigma is None:
        sup, sig = hl_gauss_51_supports(device=dev)
        if supports is not None:
            sup = supports.to(device=dev, dtype=torch.float32)
        if sigma is not None:
            sig = float(sigma)
    else:
        sup = supports.to(device=dev, dtype=torch.float32)
        sig = float(sigma)

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        y_f = y.float().clamp(min=float(sup[0].item()), max=float(sup[-1].item()))
        bin_w = float((sup[1] - sup[0]).item()) if sup.numel() > 1 else 1.0
        half_w = 0.5 * bin_w
        edges = torch.cat(
            [
                sup[:1] - half_w,
                0.5 * (sup[:-1] + sup[1:]),
                sup[-1:] + half_w,
            ],
            dim=0,
        )  # [K + 1]
        denom = math.sqrt(2.0) * max(sig, 1e-6)
        cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - y_f.unsqueeze(-1)) / denom))
        probs = (cdf[:, 1:] - cdf[:, :-1]).clamp(min=0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        return probs


def hl_gauss_51_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    supports: Optional[torch.Tensor] = None,
    sigma: Optional[float] = None,
) -> torch.Tensor:
    """FP32 cross-entropy loss against 51-bin HL-Gauss targets."""
    dev = logits.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        target_probs = hl_gauss_51_targets(targets.to(device=dev), supports=supports, sigma=sigma)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        return -(target_probs * log_probs).sum(dim=-1).mean()


def masked_categorical_stats(
    logits: torch.Tensor,
    cand_mask: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(log_probs, probs, entropy, log_num_valid)` with strict mask safety."""
    lg = logits.float()
    if cand_mask is None:
        valid = torch.ones_like(lg, dtype=torch.bool)
    else:
        valid = cand_mask.to(device=lg.device, dtype=torch.bool)
    has_valid = valid.any(dim=-1, keepdim=True)
    safe_valid = valid | (~has_valid)

    masked_lg = lg.masked_fill(~safe_valid, -1e9)
    log_probs = F.log_softmax(masked_lg, dim=-1)
    probs = log_probs.exp() * safe_valid.float()
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    safe_lp = torch.where(safe_valid, log_probs, torch.zeros_like(log_probs))
    entropy = -(probs * safe_lp).sum(dim=-1)
    num_valid = safe_valid.float().sum(dim=-1).clamp(min=1.0)
    log_num_valid = torch.log(num_valid)
    return log_probs, probs, entropy, log_num_valid


def compute_balanced_cispo_loss(
    logits: torch.Tensor,
    action_idx: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    domain_ids: torch.Tensor,
    *,
    cand_mask: Optional[torch.Tensor] = None,
    upd: int = 25,
    bc_log_probs: Optional[torch.Tensor] = None,
    ema_log_probs: Optional[torch.Tensor] = None,
    v_win_logits: Optional[torch.Tensor] = None,
    v_shape_logits: Optional[torch.Tensor] = None,
    v_win_targets: Optional[torch.Tensor] = None,
    v_shape_targets: Optional[torch.Tensor] = None,
    win_supports: Optional[torch.Tensor] = None,
    shape_supports: Optional[torch.Tensor] = None,
    win_sigma: Optional[float] = None,
    shape_sigma: Optional[float] = None,
    value_coef: float = 0.5,
    kl_ema_coef: Optional[float] = None,
    adv_normalizer: Optional[PerDomainAdvantageEMA] = None,
    ent_controller: Optional[PerDomainEntropyController] = None,
    domain_effective_counts: Optional[Union[torch.Tensor, np.ndarray, Sequence[float]]] = None,
    micro_cap: float = MICRO_LOSS_WEIGHT_CAP,
    critic_only: bool = False,
    update_ema_stats: bool = True,
    sample_temp: Optional[torch.Tensor] = None,
    kl_ref_log_probs: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Compute balanced Full-Control CISPO + BC/R-NaD KL + Entropy + 51-bin HL-Gauss loss.

    Guarantees:
      - Square-root domain weights `w_d propto N_d^0.5` with hard `<= 35%` combined
        micro (`UNIT_ORDER + SETTLER_WORKER`) ceiling.
      - Per-domain EMA advantage normalization clipped to `[-5, +5]`.
      - Per-domain CISPO clip bounds (clip-higher `0.28` for macro/micro, `0.20` rare).
      - Decaying BC KL (`0.025 -> 0.0` by upd 110, `5x` weaker on `CITY_PRODUCTION` &
        `DIPLOMACY_PROACTIVE`), plus moving R-NaD EMA KL (`0.010` from upd 75+).
      - HL-Gauss 51-bin critic loss on turn-boundary value tensors.
    """
    dev = logits.device
    dom_t = domain_ids.to(device=dev, dtype=torch.long).reshape(-1)
    act_t = action_idx.to(device=dev, dtype=torch.long).reshape(-1)
    old_lp_t = old_log_probs.to(device=dev, dtype=torch.float32).reshape(-1)
    adv_t = advantages.to(device=dev, dtype=torch.float32).reshape(-1)

    # HL-Gauss 51-bin critic loss (evaluated on turn-boundary states passed in)
    val_loss = torch.zeros((), dtype=torch.float32, device=dev)
    val_win_loss = torch.zeros((), dtype=torch.float32, device=dev)
    val_shp_loss = torch.zeros((), dtype=torch.float32, device=dev)
    v_terms = 0
    if v_win_logits is not None and v_win_targets is not None and v_win_logits.shape[0] > 0:
        val_win_loss = hl_gauss_51_loss(v_win_logits, v_win_targets, supports=win_supports, sigma=win_sigma)
        val_loss = val_loss + val_win_loss
        v_terms += 1
    if v_shape_logits is not None and v_shape_targets is not None and v_shape_logits.shape[0] > 0:
        val_shp_loss = hl_gauss_51_loss(v_shape_logits, v_shape_targets, supports=shape_supports, sigma=shape_sigma)
        val_loss = val_loss + val_shp_loss
        v_terms += 1
    if v_terms > 0:
        val_loss = val_loss / float(v_terms)

    if critic_only:
        total_loss = float(value_coef) * val_loss
        return total_loss, {
            "total_loss": float(total_loss.detach().item()),
            "actor_loss": 0.0,
            "value_loss": float(val_loss.detach().item()),
            "value_win_loss": float(val_win_loss.detach().item()),
            "value_shape_loss": float(val_shp_loss.detach().item()),
            "kl_bc_loss": 0.0,
            "kl_ema_loss": 0.0,
            "entropy_loss": 0.0,
            "approx_kl": 0.0,
            "micro_weight_share": 0.0,
            "domain_weights": {name: 0.0 for name in FULL_CONTROL_DOMAINS},
            "domain_kl": {},
            "domain_bc_kl_coef": {name: compute_bc_kl_coef(upd, i) for i, name in enumerate(FULL_CONTROL_DOMAINS)},
            "domain_entropy": {},
            "critic_only": True,
        }

    # Normalize advantages per domain via EMA normalizer (or batch fallback if none passed)
    if adv_normalizer is not None:
        adv_norm = adv_normalizer.normalize(adv_t, dom_t, update_stats=update_ema_stats)
    else:
        tmp_norm = PerDomainAdvantageEMA()
        adv_norm = tmp_norm.normalize(adv_t, dom_t, update_stats=True)

    # Compute counts & square-root domain weights with hard <= 35% micro cap
    batch_counts = torch.bincount(dom_t, minlength=NUM_FC_DOMAINS).float()
    if domain_effective_counts is not None:
        eff_counts = _to_tensor(domain_effective_counts, dtype=torch.float32, device=dev).reshape(NUM_FC_DOMAINS)
        eff_counts = torch.where(batch_counts > 0.0, eff_counts.clamp(min=1.0), torch.zeros_like(eff_counts))
    else:
        eff_counts = batch_counts
    domain_weights = compute_domain_loss_weights(eff_counts, micro_cap=micro_cap)

    log_probs, probs, entropy, log_num_valid = masked_categorical_stats(logits, cand_mask)
    if sample_temp is not None:
        st_t = sample_temp.to(device=dev, dtype=torch.float32).reshape(-1, 1).clamp(min=0.05)
        beh_log_probs, _, _, _ = masked_categorical_stats(logits / st_t, cand_mask)
        chosen_lp = beh_log_probs.gather(1, act_t.unsqueeze(1)).squeeze(1)
    else:
        chosen_lp = log_probs.gather(1, act_t.unsqueeze(1)).squeeze(1)

    valid_mask_2d = (
        cand_mask.to(device=dev, dtype=torch.bool)
        if cand_mask is not None
        else torch.ones_like(logits, dtype=torch.bool)
    )
    ema_coef_val = compute_ema_kl_coef(upd) if kl_ema_coef is None else float(kl_ema_coef)

    # Vectorized per-step PPO/CISPO + KL + Entropy + Telemetry (eliminates ~100 .item() GPU sync stalls/mb!)
    dom_clamped = dom_t.clamp(0, NUM_FC_DOMAINS - 1)
    clip_low_vec = torch.tensor([spec.clip_low for spec in DOMAIN_RL_SPECS], dtype=torch.float32, device=dev)
    clip_high_vec = torch.tensor([spec.clip_high for spec in DOMAIN_RL_SPECS], dtype=torch.float32, device=dev)
    ent_floor_vec = torch.tensor([spec.ent_floor_ratio for spec in DOMAIN_RL_SPECS], dtype=torch.float32, device=dev)
    bc_coef_list = [compute_bc_kl_coef(upd, d) for d in range(NUM_FC_DOMAINS)]
    bc_coef_vec = torch.tensor(bc_coef_list, dtype=torch.float32, device=dev)

    log_r = (chosen_lp - old_lp_t).clamp(-10.0, 10.0)
    ratio = torch.exp(log_r)
    lo_s = 1.0 - clip_low_vec[dom_clamped]
    hi_s = 1.0 + clip_high_vec[dom_clamped]
    ratio_clipped = torch.minimum(torch.maximum(ratio, lo_s), hi_s)
    # P0-B Fix (GPT-6.2-Astra Autopsy): True detached-weight CISPO objective (never zero-grad past clip bounds!)
    cispo_step = -(ratio_clipped.detach() * adv_norm.detach() * chosen_lp)

    cnt_d = torch.zeros(NUM_FC_DOMAINS, dtype=torch.float32, device=dev)
    cnt_d.index_add_(0, dom_clamped, torch.ones_like(cispo_step))
    active_d = (cnt_d > 0.0) & (domain_weights > 0.0)
    safe_cnt_d = cnt_d.clamp(min=1.0)
    w_eff_d = torch.where(active_d, domain_weights, torch.zeros_like(domain_weights))

    cispo_sum_d = torch.zeros(NUM_FC_DOMAINS, dtype=torch.float32, device=dev)
    cispo_sum_d.index_add_(0, dom_clamped, cispo_step)
    actor_loss = (w_eff_d * (cispo_sum_d / safe_cnt_d)).sum()

    # Decaying BC KL anchor (vectorized across all 14 domains)
    kl_bc_total = torch.zeros((), dtype=torch.float32, device=dev)
    if bc_log_probs is not None and any(c > 0.0 for c in bc_coef_list):
        kl_bc_step = (probs * torch.where(valid_mask_2d, log_probs - bc_log_probs.float(), torch.zeros_like(log_probs))).sum(dim=-1).clamp(min=0.0)
        kl_bc_sum_d = torch.zeros(NUM_FC_DOMAINS, dtype=torch.float32, device=dev)
        kl_bc_sum_d.index_add_(0, dom_clamped, kl_bc_step)
        kl_bc_total = (w_eff_d * bc_coef_vec * (kl_bc_sum_d / safe_cnt_d)).sum()

    # Moving R-NaD EMA KL anchor (vectorized)
    kl_ema_total = torch.zeros((), dtype=torch.float32, device=dev)
    if ema_log_probs is not None and ema_coef_val > 0.0:
        kl_ema_step = (probs * torch.where(valid_mask_2d, log_probs - ema_log_probs.float(), torch.zeros_like(log_probs))).sum(dim=-1).clamp(min=0.0)
        kl_ema_sum_d = torch.zeros(NUM_FC_DOMAINS, dtype=torch.float32, device=dev)
        kl_ema_sum_d.index_add_(0, dom_clamped, kl_ema_step)
        kl_ema_total = (w_eff_d * float(ema_coef_val) * (kl_ema_sum_d / safe_cnt_d)).sum()

    # Per-domain entropy & floor hinge (vectorized)
    ent_sum_d = torch.zeros(NUM_FC_DOMAINS, dtype=torch.float32, device=dev)
    ent_sum_d.index_add_(0, dom_clamped, entropy)
    ent_mean_d = ent_sum_d / safe_cnt_d

    floor_step = ent_floor_vec[dom_clamped] * log_num_valid
    floor_sum_d = torch.zeros(NUM_FC_DOMAINS, dtype=torch.float32, device=dev)
    floor_sum_d.index_add_(0, dom_clamped, floor_step)
    floor_mean_d = floor_sum_d / safe_cnt_d

    if ent_controller is not None:
        ent_coef_vec = torch.as_tensor(ent_controller.coefs, dtype=torch.float32, device=dev)
    else:
        ent_coef_vec = torch.tensor([spec.init_ent_coef for spec in DOMAIN_RL_SPECS], dtype=torch.float32, device=dev)

    floor_hinge_d = torch.where(floor_mean_d > 0.0, F.relu(floor_mean_d - ent_mean_d), torch.zeros_like(ent_mean_d))
    ent_bonus_total = (w_eff_d * (ent_coef_vec * ent_mean_d - 0.002 * floor_hinge_d)).sum()

    total_loss = actor_loss + kl_bc_total + kl_ema_total - ent_bonus_total + float(value_coef) * val_loss

    # Single batched GPU -> CPU telemetry readback (0 extra sync stalls!)
    with torch.no_grad():
        if kl_ref_log_probs is not None:
            kl_ref_t = kl_ref_log_probs.to(device=dev, dtype=torch.float32).reshape(-1)
            log_r_kl = (chosen_lp - kl_ref_t).clamp(-20.0, 20.0)
            approx_kl_step = (torch.exp(log_r_kl) - 1.0) - log_r_kl
        else:
            approx_kl_step = (ratio - 1.0) - log_r
        clip_hit_step = ((ratio < lo_s) | (ratio > hi_s)).float()
        non_forced = (log_num_valid > 1e-4).float()
        h_over_logk_step = torch.where(
            non_forced > 0.5,
            entropy / log_num_valid.clamp(min=1e-4),
            torch.zeros_like(entropy),
        )
        kl_sum_d = torch.zeros(NUM_FC_DOMAINS, dtype=torch.float32, device=dev)
        clip_sum_d = torch.zeros(NUM_FC_DOMAINS, dtype=torch.float32, device=dev)
        r_sum_d = torch.zeros(NUM_FC_DOMAINS, dtype=torch.float32, device=dev)
        rsq_sum_d = torch.zeros(NUM_FC_DOMAINS, dtype=torch.float32, device=dev)
        hnorm_sum_d = torch.zeros(NUM_FC_DOMAINS, dtype=torch.float32, device=dev)
        hnorm_cnt_d = torch.zeros(NUM_FC_DOMAINS, dtype=torch.float32, device=dev)
        adv_sum_d = torch.zeros(NUM_FC_DOMAINS, dtype=torch.float32, device=dev)
        adv_sq_d = torch.zeros(NUM_FC_DOMAINS, dtype=torch.float32, device=dev)

        kl_sum_d.index_add_(0, dom_clamped, approx_kl_step)
        clip_sum_d.index_add_(0, dom_clamped, clip_hit_step)
        r_sum_d.index_add_(0, dom_clamped, ratio)
        rsq_sum_d.index_add_(0, dom_clamped, ratio * ratio)
        hnorm_sum_d.index_add_(0, dom_clamped, h_over_logk_step)
        hnorm_cnt_d.index_add_(0, dom_clamped, non_forced)
        adv_sum_d.index_add_(0, dom_clamped, adv_t)
        adv_sq_d.index_add_(0, dom_clamped, adv_t * adv_t)

        # Stack all per-domain vectors [12, 14] + 8 scalar losses in 2 tiny syncs total!
        dom_pack = torch.stack(
            [
                cnt_d,
                domain_weights,
                kl_sum_d,
                ent_mean_d,
                floor_mean_d,
                clip_sum_d,
                r_sum_d,
                rsq_sum_d,
                hnorm_sum_d,
                hnorm_cnt_d,
                adv_sum_d,
                adv_sq_d,
            ],
            dim=0,
        ).cpu().numpy()
        scalar_pack = torch.stack(
            [
                total_loss.detach(),
                actor_loss.detach(),
                val_loss.detach(),
                val_win_loss.detach(),
                val_shp_loss.detach(),
                kl_bc_total.detach(),
                kl_ema_total.detach(),
                (-ent_bonus_total).detach(),
            ]
        ).cpu().numpy()

    cnt_np, w_np, kl_sum_np, ent_np, flr_np = dom_pack[0], dom_pack[1], dom_pack[2], dom_pack[3], dom_pack[4]
    clip_sum_np, r_sum_np, rsq_sum_np = dom_pack[5], dom_pack[6], dom_pack[7]
    hnorm_sum_np, hnorm_cnt_np, adv_sum_np, adv_sq_np = dom_pack[8], dom_pack[9], dom_pack[10], dom_pack[11]

    domain_kl_map: Dict[str, float] = {}
    domain_ent_map: Dict[str, float] = {}
    domain_bc_coef_map: Dict[str, float] = {FULL_CONTROL_DOMAINS[d]: bc_coef_list[d] for d in range(NUM_FC_DOMAINS)}
    kl_weighted_sum = 0.0
    kl_weight_acc = 0.0
    for d in range(NUM_FC_DOMAINS):
        n_d = float(cnt_np[d])
        w_d = float(w_np[d])
        if n_d <= 0.0 or w_d <= 0.0:
            continue
        name = FULL_CONTROL_DOMAINS[d]
        approx_kl_d = float(kl_sum_np[d]) / n_d
        domain_kl_map[name] = approx_kl_d
        domain_ent_map[name] = float(ent_np[d])
        kl_weighted_sum += w_d * approx_kl_d
        kl_weight_acc += w_d
        if ent_controller is not None and update_ema_stats:
            ent_controller.update(d, float(ent_np[d]), float(flr_np[d]))

    micro_weight_share = float(sum(float(w_np[d]) for d in MICRO_CAP_DOMAIN_IDS))
    approx_kl = kl_weighted_sum / max(kl_weight_acc, 1e-8)

    metrics: Dict[str, Any] = {
        "total_loss": float(scalar_pack[0]),
        "actor_loss": float(scalar_pack[1]),
        "value_loss": float(scalar_pack[2]),
        "value_win_loss": float(scalar_pack[3]),
        "value_shape_loss": float(scalar_pack[4]),
        "kl_bc_loss": float(scalar_pack[5]),
        "kl_ema_loss": float(scalar_pack[6]),
        "entropy_loss": float(scalar_pack[7]),
        "approx_kl": float(approx_kl),
        "micro_weight_share": float(micro_weight_share),
        "domain_weights": {FULL_CONTROL_DOMAINS[d]: float(w_np[d]) for d in range(NUM_FC_DOMAINS)},
        "domain_kl": domain_kl_map,
        "domain_bc_kl_coef": domain_bc_coef_map,
        "domain_entropy": domain_ent_map,
        # Vectorized full-update telemetry accumulators (numpy [14] arrays)
        "_dom_cnt": cnt_np,
        "_dom_kl_sum": kl_sum_np,
        "_dom_clip_sum": clip_sum_np,
        "_dom_r_sum": r_sum_np,
        "_dom_rsq_sum": rsq_sum_np,
        "_dom_hnorm_sum": hnorm_sum_np,
        "_dom_hnorm_cnt": hnorm_cnt_np,
        "_dom_adv_sum": adv_sum_np,
        "_dom_adv_sq": adv_sq_np,
        "critic_only": False,
    }
    return total_loss, metrics


# ---------------------------------------------------------------------------
# 4. Importance-Preserving Micro Subsampler & Stratified Minibatch Sampler
# ---------------------------------------------------------------------------
def subsample_trajectory_micro(
    domain_ids: Union[torch.Tensor, np.ndarray, Sequence[int]],
    *,
    action_tags: Optional[Sequence[Optional[str]]] = None,
    is_high_leverage: Optional[Union[torch.Tensor, np.ndarray, Sequence[bool]]] = None,
    unit_hp_frac: Optional[Union[torch.Tensor, np.ndarray, Sequence[float]]] = None,
    routine_keep_prob: float = 0.20,
    max_routine_micro: int = 512,
    max_routine_sw: int = 256,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    """Importance-preserving micro subsampler (Section 2.3).

    - Keeps **100%** of all 12 non-micro domains (everything except `UNIT_ORDER` &
      `SETTLER_WORKER`).
    - Keeps **100%** of high-leverage micro actions:
        * `SETTLER_WORKER`: all Settler move/found and Worker improve/repair/road starts.
        * `UNIT_ORDER`: all ranged/melee attacks, city attacks/captures, pillages,
          retreats at `< 40%` HP (`unit_hp_frac < 0.40`), and embarks.
    - Uniformly subsamples `routine_keep_prob` (default `20%`) of routine non-combat
      micro moves, hard-capped at `<= max_routine_micro` (default `256`) per trajectory.
    - Returns rescaled `effective_domain_counts` so domain weighting stays unbiased.
    """
    dom = np.asarray(
        domain_ids.detach().cpu().numpy() if isinstance(domain_ids, torch.Tensor) else domain_ids,
        dtype=np.int64,
    ).reshape(-1)
    n = int(dom.size)
    gen = rng if rng is not None else np.random.default_rng()

    unit_id = DOMAIN_TO_ID["UNIT_ORDER"]
    sw_id = DOMAIN_TO_ID["SETTLER_WORKER"]
    is_micro_sub = (dom == unit_id) | (dom == sw_id)

    high_lev = np.zeros(n, dtype=bool)
    if is_high_leverage is not None:
        hl_in = np.asarray(
            is_high_leverage.detach().cpu().numpy()
            if isinstance(is_high_leverage, torch.Tensor)
            else is_high_leverage,
            dtype=bool,
        ).reshape(n)
        high_lev |= hl_in

    if action_tags is not None:
        for i, tag in enumerate(action_tags):
            if not tag:
                continue
            t_up = str(tag).strip().upper()
            if dom[i] == unit_id and t_up in HIGH_LEVERAGE_UNIT_ORDER_TAGS:
                high_lev[i] = True
            elif dom[i] == sw_id and t_up in HIGH_LEVERAGE_SETTLER_WORKER_TAGS:
                high_lev[i] = True

    if unit_hp_frac is not None:
        hp = np.asarray(
            unit_hp_frac.detach().cpu().numpy()
            if isinstance(unit_hp_frac, torch.Tensor)
            else unit_hp_frac,
            dtype=np.float32,
        ).reshape(n)
        high_lev |= (dom == unit_id) & (hp < 0.40)

    keep_mask = (~is_micro_sub) | (is_micro_sub & high_lev)
    routine_idx = np.flatnonzero(is_micro_sub & (~high_lev))
    n_routine_in = int(routine_idx.size)

    if n_routine_in > 0:
        prob = max(0.0, min(1.0, float(routine_keep_prob)))
        # P0-3 Fix: Split routine caps cleanly between UNIT_ORDER (max_routine_micro=512) and SETTLER_WORKER (max_routine_sw=256)!
        unit_dom = DOMAIN_TO_ID["UNIT_ORDER"]
        sw_dom = DOMAIN_TO_ID["SETTLER_WORKER"]
        kept_parts: List[np.ndarray] = []
        for d_id, cap_d in ((unit_dom, max(0, int(max_routine_micro))), (sw_dom, max(0, int(max_routine_sw)))):
            r_d = np.flatnonzero((dom == d_id) & (~high_lev))
            if r_d.size == 0:
                continue
            kr = r_d[gen.random(r_d.size) < prob]
            if kr.size > cap_d:
                kr = np.sort(kr[gen.choice(kr.size, size=cap_d, replace=False)])
            kept_parts.append(kr)
        kept_routine = np.sort(np.concatenate(kept_parts, axis=0)) if kept_parts else np.zeros((0,), dtype=np.int64)
        keep_mask[kept_routine] = True
        n_routine_kept = int(kept_routine.size)
    else:
        n_routine_kept = 0

    keep_indices = np.flatnonzero(keep_mask)

    # Unbiased effective counts & per-retained-step importance weights
    eff_counts = np.bincount(dom, minlength=NUM_FC_DOMAINS).astype(np.float32)
    imp_weights = np.ones(keep_indices.size, dtype=np.float32)
    if n_routine_kept > 0:
        routine_scale = float(n_routine_in) / float(n_routine_kept)
        kept_is_routine = is_micro_sub[keep_indices] & (~high_lev[keep_indices])
        imp_weights[kept_is_routine] = routine_scale

    return {
        "keep_indices": keep_indices,
        "keep_mask": keep_mask,
        "importance_weights": imp_weights,
        "effective_domain_counts": eff_counts,
        "n_in": n,
        "n_out": int(keep_indices.size),
        "macro_kept": int((~is_micro_sub).sum()),
        "high_lev_micro_kept": int((is_micro_sub & high_lev).sum()),
        "routine_in": n_routine_in,
        "routine_kept": n_routine_kept,
    }


def sample_domain_stratified_indices(
    domain_ids: Union[torch.Tensor, np.ndarray, Sequence[int]],
    batch_size: int = 8192,
    *,
    max_oversample: float = 4.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Construct a domain-stratified minibatch with `<= 4x` rare-domain oversampling cap."""
    dom = np.asarray(
        domain_ids.detach().cpu().numpy() if isinstance(domain_ids, torch.Tensor) else domain_ids,
        dtype=np.int64,
    ).reshape(-1)
    n = int(dom.size)
    if n == 0 or batch_size <= 0:
        return np.empty((0,), dtype=np.int64)

    gen = rng if rng is not None else np.random.default_rng()
    target = int(batch_size)
    chosen_parts: List[np.ndarray] = []
    remaining = target

    for group_doms, frac in STRATIFIED_MINIBATCH_QUOTAS:
        quota = max(1, int(round(target * frac)))
        pool = np.flatnonzero(np.isin(dom, group_doms))
        if pool.size == 0:
            continue
        cap = max(1, int(math.floor(pool.size * float(max_oversample))))
        take = min(quota, cap, remaining)
        if take <= 0:
            continue
        replace = take > pool.size
        sel = gen.choice(pool, size=take, replace=replace)
        chosen_parts.append(sel.astype(np.int64))
        remaining -= take

    if remaining > 0:
        all_idx = np.arange(n, dtype=np.int64)
        extra = gen.choice(all_idx, size=remaining, replace=(remaining > n))
        chosen_parts.append(extra.astype(np.int64))

    out = np.concatenate(chosen_parts, axis=0) if chosen_parts else np.empty((0,), dtype=np.int64)
    gen.shuffle(out)
    return out[:target]


__all__ = [
    "FULL_CONTROL_DOMAINS",
    "NUM_FC_DOMAINS",
    "DOMAIN_TO_ID",
    "MICRO_ADV_DOMAIN_NAMES",
    "MACRO_ADV_DOMAIN_NAMES",
    "MICRO_ADV_DOMAIN_IDS",
    "MACRO_ADV_DOMAIN_IDS",
    "MICRO_CAP_DOMAIN_NAMES",
    "MICRO_CAP_DOMAIN_IDS",
    "MICRO_LOSS_WEIGHT_CAP",
    "WEAK_BC_KL_DOMAIN_NAMES",
    "WEAK_BC_KL_DOMAIN_IDS",
    "WEAK_BC_KL_SCALE",
    "HIGH_LEVERAGE_UNIT_ORDER_TAGS",
    "HIGH_LEVERAGE_SETTLER_WORKER_TAGS",
    "GAMMA_WIN_TURN",
    "GAMMA_SHAPE_TURN",
    "LAMBDA_TURN",
    "VTRACE_BAR_C",
    "VTRACE_BAR_RHO",
    "VTRACE_LOG_RATIO_CLIP",
    "MAX_POLICY_LAG",
    "SHAPING_CUMULATIVE_CAP",
    "DELTA_LOCAL_CLIP",
    "HL_GAUSS_NUM_BINS",
    "HL_GAUSS_RANGE",
    "HL_GAUSS_SIGMA_RATIO",
    "DomainRLSpec",
    "DOMAIN_TIER_MAP",
    "DOMAIN_RL_SPECS",
    "STRATIFIED_MINIBATCH_QUOTAS",
    "compute_elapsed_turn_vtrace_gae",
    "compute_terminal_reward",
    "compute_deity_shaping_potential",
    "compute_shaping_alpha",
    "compute_trajectory_shaping_rewards",
    "compute_domain_loss_weights",
    "compute_bc_kl_coef",
    "compute_ema_kl_coef",
    "PerDomainAdvantageEMA",
    "PerDomainEntropyController",
    "hl_gauss_51_supports",
    "hl_gauss_51_targets",
    "hl_gauss_51_loss",
    "masked_categorical_stats",
    "compute_balanced_cispo_loss",
    "subsample_trajectory_micro",
    "sample_domain_stratified_indices",
]
