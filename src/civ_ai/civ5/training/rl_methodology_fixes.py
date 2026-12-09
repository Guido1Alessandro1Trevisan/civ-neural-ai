"""RL Methodology & Credit-Assignment Fixes (`src/civ_ai/civ5/training/rl_methodology_fixes.py`).

Addresses 3 critical long-horizon off-policy RL gaps identified in the methodology audit:

1. **Per-Turn GAE(lambda) with Long-Horizon Discount (`gamma_turn=0.9985, lam=0.95`):**
   Computes Generalized Advantage Estimation at *turn* granularity (not per micro-decision),
   handling variable-turn concatenated trajectories and broadcasting turn-level advantages
   and returns back to all per-decision entries taken during each turn. At `gamma=0.9985`,
   Turn-1 openings retain `0.9985^320 = 61.9%` of terminal win credit instead of collapsing
   to `0.992^320 = 7.7%` (or `<0.01%` under per-decision discounting).

2. **Reference-Normalized Counterfactual DPO Loss (`compute_ref_normalized_cf_dpo_loss`):**
   Replaces raw `log pi(a_w|s_w) - log pi(a_l|s_l)` with exact reference-normalized DPO
   log-ratios:
       `(log pi(a_w|s_w) - log pi_ref(a_w|s_w)) - (log pi(a_l|s_l) - log pi_ref(a_l|s_l))`
   so cross-state differences in legal action branching factor `K` (`log(1/K)`) cancel out
   mathematically, and forced moves (`K < 2`) are cleanly masked out.

3. **Exact Behavior `old_logp` + V-Trace Truncation + Moving `pi_{k-1}` Trust Region:**
   Provides exact off-policy importance ratio `exp(cur_logp - behavior_old_logp)` with
   optional V-trace truncation `min(rho_bar, ratio)`, row-wise behavior `old_logp`
   resolution, and `moving_prev` (`pi_{k-1}`) trust-region anchor resolution so iterative
   RL waves are not permanently trapped inside frozen `Arm D`'s 0%-Deity KL basin.
"""
from __future__ import annotations

import contextlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

if TYPE_CHECKING:
    import torch as _torch

try:
    import torch
    import torch.nn.functional as F
    _HAS_TORCH: bool = True
except ImportError:  # pragma: no cover - CPU-only controller without PyTorch
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False


DEFAULT_GAMMA_TURN: float = 0.9985
DEFAULT_GAE_LAMBDA: float = 0.95
DEFAULT_CF_DPO_BETA: float = 0.25
DEFAULT_CF_DPO_MARGIN: float = 0.15
VALID_ANCHOR_MODES: Tuple[str, ...] = ("frozen_ref", "moving_prev", "dual_anchor")
_ANCHOR_MODE_ALIASES: Dict[str, str] = {
    "frozen_ref": "frozen_ref",
    "arm_d": "frozen_ref",
    "moving_prev": "moving_prev",
    "dual_anchor": "dual_anchor",
}

if TYPE_CHECKING:
    ArrayLike = Union[np.ndarray, _torch.Tensor, Sequence[float]]
else:
    ArrayLike = Any


def _is_torch_tensor(x: Any) -> bool:
    return _HAS_TORCH and isinstance(x, torch.Tensor)


def _require_torch(fn_name: str) -> None:
    if not _HAS_TORCH:
        raise RuntimeError(f"{fn_name} requires PyTorch, which is not installed in this environment")


# ============================================================================
# 1. Per-Turn GAE(lambda) & Multi-Decision-Per-Turn Broadcast
# ============================================================================

def broadcast_turn_to_decisions(
    turn_array: Union[np.ndarray, torch.Tensor, Sequence[float]],
    decision_turn_indices: Union[np.ndarray, torch.Tensor, Sequence[int]],
) -> Union[np.ndarray, torch.Tensor]:
    """Broadcast a 1D per-turn array `[T]` back to per-decision array `[N]`.

    Preserves NumPy array vs PyTorch tensor type, device, and dtype.
    """
    is_torch = _is_torch_tensor(turn_array)
    if is_torch:
        t_arr = turn_array
        if t_arr.ndim != 1:
            raise ValueError(f"turn_array must be 1D, got shape {tuple(t_arr.shape)}")
        idx = (
            decision_turn_indices.to(device=t_arr.device, dtype=torch.long)
            if _is_torch_tensor(decision_turn_indices)
            else torch.as_tensor(decision_turn_indices, device=t_arr.device, dtype=torch.long)
        )
        if idx.ndim != 1:
            raise ValueError(f"decision_turn_indices must be 1D, got shape {tuple(idx.shape)}")
        if idx.numel() == 0:
            return torch.empty((0,), dtype=t_arr.dtype, device=t_arr.device)
        t_len = int(t_arr.shape[0])
        if t_len == 0:
            raise ValueError("Cannot broadcast from an empty turn_array to non-empty decision_turn_indices")
        idx_min = int(idx.min().item())
        idx_max = int(idx.max().item())
        if idx_min < 0 or idx_max >= t_len:
            raise ValueError(
                f"decision_turn_indices out of bounds [0, {t_len - 1}]: min={idx_min}, max={idx_max}"
            )
        return t_arr.index_select(0, idx)

    t_np = np.asarray(turn_array)
    if t_np.ndim != 1:
        raise ValueError(f"turn_array must be 1D, got shape {t_np.shape}")
    idx_np = np.asarray(decision_turn_indices, dtype=np.int64)
    if idx_np.ndim != 1:
        raise ValueError(f"decision_turn_indices must be 1D, got shape {idx_np.shape}")
    if idx_np.size == 0:
        return np.empty((0,), dtype=t_np.dtype)
    t_len = int(t_np.shape[0])
    if t_len == 0:
        raise ValueError("Cannot broadcast from an empty turn_array to non-empty decision_turn_indices")
    idx_min = int(idx_np.min())
    idx_max = int(idx_np.max())
    if idx_min < 0 or idx_max >= t_len:
        raise ValueError(
            f"decision_turn_indices out of bounds [0, {t_len - 1}]: min={idx_min}, max={idx_max}"
        )
    return t_np[idx_np]


def compute_turn_gae(
    turn_rewards: ArrayLike,
    turn_values: ArrayLike,
    dones: ArrayLike,
    gamma: float = DEFAULT_GAMMA_TURN,
    lam: float = DEFAULT_GAE_LAMBDA,
    normalize: bool = True,
    *,
    next_values: Optional[ArrayLike] = None,
    episode_ids: Optional[Union[np.ndarray, torch.Tensor, Sequence[int]]] = None,
    decision_turn_indices: Optional[Union[np.ndarray, torch.Tensor, Sequence[int]]] = None,
    clip_adv: Optional[float] = None,
    eps: float = 1e-8,
) -> Tuple[Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor]]:
    """Compute per-turn GAE(lambda) with long-horizon turn discount (`gamma=0.9985, lam=0.95`).

    Handles variable-length concatenated episodes via `dones` (and optional `episode_ids`
    for truncated non-terminal episode boundaries) and optionally broadcasts turn-level
    advantages and unnormalized returns back to per-decision arrays via `decision_turn_indices`.

    Returns:
        `(advantages, returns)` matching the input container type (`torch.Tensor` if
        `turn_rewards` is a `torch.Tensor`, otherwise `np.ndarray`).
        Note: `returns = raw_turn_advantages + turn_values` is ALWAYS unnormalized so the
        critic value head fits true discounted returns.
    """
    gamma_f = float(gamma)
    lam_f = float(lam)
    eps_f = float(eps)
    if not (0.0 <= gamma_f <= 1.0):
        raise ValueError(f"gamma must be in [0, 1], got {gamma}")
    if not (0.0 <= lam_f <= 1.0):
        raise ValueError(f"lam must be in [0, 1], got {lam}")
    if eps_f <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps}")

    is_torch = _is_torch_tensor(turn_rewards)
    out_device = turn_rewards.device if is_torch else None
    if is_torch:
        out_torch_dtype = turn_rewards.dtype if turn_rewards.is_floating_point() else torch.float32
        r_np = turn_rewards.detach().cpu().numpy().astype(np.float64, copy=False)
    else:
        r_raw = np.asarray(turn_rewards)
        out_np_dtype = np.float64 if r_raw.dtype == np.float64 else np.float32
        r_np = r_raw.astype(np.float64, copy=False)

    v_np = (
        turn_values.detach().cpu().numpy().astype(np.float64, copy=False)
        if _is_torch_tensor(turn_values)
        else np.asarray(turn_values, dtype=np.float64)
    )
    d_np = (
        dones.detach().cpu().numpy().astype(np.bool_, copy=False)
        if _is_torch_tensor(dones)
        else np.asarray(dones, dtype=np.bool_)
    )

    if r_np.ndim != 1 or v_np.ndim != 1 or d_np.ndim != 1:
        raise ValueError(
            f"turn_rewards, turn_values, and dones must be 1D, got shapes {r_np.shape}, {v_np.shape}, {d_np.shape}"
        )
    t_len = int(r_np.shape[0])
    if v_np.shape[0] != t_len or d_np.shape[0] != t_len:
        raise ValueError(
            f"Length mismatch: turn_rewards={t_len}, turn_values={v_np.shape[0]}, dones={d_np.shape[0]}"
        )

    nv_np: Optional[np.ndarray] = None
    if next_values is not None:
        nv_np = (
            next_values.detach().cpu().numpy().astype(np.float64, copy=False)
            if _is_torch_tensor(next_values)
            else np.asarray(next_values, dtype=np.float64)
        )
        if nv_np.ndim != 1 or nv_np.shape[0] != t_len:
            raise ValueError(f"next_values must have shape ({t_len},), got {nv_np.shape}")

    ep_np: Optional[np.ndarray] = None
    if episode_ids is not None:
        ep_np = (
            episode_ids.detach().cpu().numpy().reshape(-1)
            if _is_torch_tensor(episode_ids)
            else np.asarray(episode_ids).reshape(-1)
        )
        if ep_np.shape[0] != t_len:
            raise ValueError(f"episode_ids length {ep_np.shape[0]} != turn_rewards length {t_len}")

    if t_len == 0:
        empty_adv = np.empty((0,), dtype=np.float64)
        empty_ret = np.empty((0,), dtype=np.float64)
        if decision_turn_indices is not None:
            empty_adv = broadcast_turn_to_decisions(empty_adv, decision_turn_indices)
            empty_ret = broadcast_turn_to_decisions(empty_ret, decision_turn_indices)
        if is_torch:
            return (
                torch.from_numpy(empty_adv).to(device=out_device, dtype=out_torch_dtype),
                torch.from_numpy(empty_ret).to(device=out_device, dtype=out_torch_dtype),
            )
        return empty_adv.astype(out_np_dtype), empty_ret.astype(out_np_dtype)

    # Exact backward GAE(lambda) recursion in FP64 (zero numerical drift over 300-500+ turns)
    turn_adv = np.empty((t_len,), dtype=np.float64)
    gae = 0.0
    for t in range(t_len - 1, -1, -1):
        is_done = bool(d_np[t])
        is_ep_boundary = (t == t_len - 1) or (ep_np is not None and ep_np[t] != ep_np[t + 1])
        nonterminal = 0.0 if is_done else 1.0

        if is_done:
            v_next = 0.0
        elif nv_np is not None:
            v_next = float(nv_np[t])
        elif is_ep_boundary:
            v_next = 0.0
        else:
            v_next = float(v_np[t + 1])

        gae_next = 0.0 if (is_done or is_ep_boundary) else gae
        delta = float(r_np[t]) + gamma_f * v_next * nonterminal - float(v_np[t])
        gae = delta + gamma_f * lam_f * nonterminal * gae_next
        turn_adv[t] = gae

    turn_ret = turn_adv + v_np

    # Optional multi-decision-per-turn broadcast back to per-decision arrays
    if decision_turn_indices is not None:
        idx_np = (
            decision_turn_indices.detach().cpu().numpy().astype(np.int64, copy=False)
            if _is_torch_tensor(decision_turn_indices)
            else np.asarray(decision_turn_indices, dtype=np.int64)
        )
        adv_out = np.asarray(broadcast_turn_to_decisions(turn_adv, idx_np), dtype=np.float64)
        ret_out = np.asarray(broadcast_turn_to_decisions(turn_ret, idx_np), dtype=np.float64)
    else:
        adv_out = turn_adv.copy()
        ret_out = turn_ret

    if normalize:
        if adv_out.size > 1:
            mean = float(np.mean(adv_out))
            std = float(np.std(adv_out))
            if std > 0.0:
                adv_out = (adv_out - mean) / (std + eps_f)
            else:
                adv_out = adv_out - mean
        elif adv_out.size == 1:
            adv_out = np.zeros_like(adv_out)

    if clip_adv is not None:
        c = abs(float(clip_adv))
        adv_out = np.clip(adv_out, -c, c)

    if is_torch:
        return (
            torch.from_numpy(adv_out).to(device=out_device, dtype=out_torch_dtype),
            torch.from_numpy(ret_out).to(device=out_device, dtype=out_torch_dtype),
        )
    return adv_out.astype(out_np_dtype), ret_out.astype(out_np_dtype)


def compute_decision_level_turn_gae(
    decision_rewards: ArrayLike,
    decision_values: ArrayLike,
    decision_turns: Union[np.ndarray, torch.Tensor, Sequence[int]],
    decision_dones: ArrayLike,
    *,
    episode_ids: Optional[Union[np.ndarray, torch.Tensor, Sequence[int]]] = None,
    gamma: float = DEFAULT_GAMMA_TURN,
    lam: float = DEFAULT_GAE_LAMBDA,
    normalize: bool = True,
    value_agg: str = "first",
    clip_adv: Optional[float] = None,
    eps: float = 1e-8,
) -> Tuple[Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor]]:
    """Collapse per-decision Civ 5 trajectories into per-turn buckets, run per-turn GAE, and broadcast back.

    Multiple micro-decisions sharing the same `(episode_id, turn)` share one turn step:
      - `turn_reward` = sum of `decision_rewards` in that `(episode_id, turn)`
      - `turn_value`  = first decision's `V(s)` (`value_agg="first"`, start-of-turn value)
                        or mean (`value_agg="mean"`)
      - `turn_done`   = any `decision_dones` in that `(episode_id, turn)`
    Then `compute_turn_gae` runs at turn granularity (`gamma=0.9985`) and broadcasts the
    resulting `(advantages, returns)` back to all `N` decisions.
    """
    if value_agg not in ("first", "mean"):
        raise ValueError(f"value_agg must be 'first' or 'mean', got {value_agg!r}")

    is_torch = _is_torch_tensor(decision_rewards)
    out_device = decision_rewards.device if is_torch else None
    out_torch_dtype = (
        decision_rewards.dtype if (is_torch and decision_rewards.is_floating_point()) else (torch.float32 if _HAS_TORCH else None)
    )

    r_np = (
        decision_rewards.detach().cpu().numpy().astype(np.float64, copy=False)
        if is_torch
        else np.asarray(decision_rewards, dtype=np.float64)
    )
    out_np_dtype = (
        np.float64
        if (not is_torch and np.asarray(decision_rewards).dtype == np.float64)
        else np.float32
    )
    v_np = (
        decision_values.detach().cpu().numpy().astype(np.float64, copy=False)
        if _is_torch_tensor(decision_values)
        else np.asarray(decision_values, dtype=np.float64)
    )
    t_np = (
        decision_turns.detach().cpu().numpy().astype(np.int64, copy=False)
        if _is_torch_tensor(decision_turns)
        else np.asarray(decision_turns, dtype=np.int64)
    )
    d_np = (
        decision_dones.detach().cpu().numpy().astype(np.bool_, copy=False)
        if _is_torch_tensor(decision_dones)
        else np.asarray(decision_dones, dtype=np.bool_)
    )
    n = int(r_np.shape[0])
    if v_np.shape != (n,) or t_np.shape != (n,) or d_np.shape != (n,):
        raise ValueError("All per-decision inputs must be 1D arrays of identical length")

    if n == 0:
        empty = np.empty((0,), dtype=out_np_dtype)
        if is_torch:
            t_empty = torch.empty((0,), dtype=out_torch_dtype, device=out_device)
            return t_empty, t_empty.clone()
        return empty, empty.copy()

    if episode_ids is None:
        ep_np = np.zeros((n,), dtype=np.int64)
    else:
        ep_np = (
            episode_ids.detach().cpu().numpy().astype(np.int64, copy=False).reshape(-1)
            if _is_torch_tensor(episode_ids)
            else np.asarray(episode_ids, dtype=np.int64).reshape(-1)
        )
        if ep_np.shape[0] != n:
            raise ValueError(f"episode_ids length {ep_np.shape[0]} != decision length {n}")

    # Group into chronologically sorted (episode_id, turn) buckets
    ep_order: Dict[int, int] = {}
    for eid in ep_np.tolist():
        if eid not in ep_order:
            ep_order[eid] = len(ep_order)
    ep_rank = np.array([ep_order[eid] for eid in ep_np.tolist()], dtype=np.int64)

    # Sort indices stably by (episode_first_seen_order, turn)
    sort_idx = np.lexsort((t_np, ep_rank))
    ep_sorted = ep_np[sort_idx]
    t_sorted = t_np[sort_idx]

    # Identify unique (episode_id, turn) runs
    is_new = np.empty((n,), dtype=np.bool_)
    is_new[0] = True
    if n > 1:
        is_new[1:] = (ep_sorted[1:] != ep_sorted[:-1]) | (t_sorted[1:] != t_sorted[:-1])
    bucket_starts = np.flatnonzero(is_new)
    n_turns = int(bucket_starts.size)

    turn_rewards = np.zeros((n_turns,), dtype=np.float64)
    turn_values = np.zeros((n_turns,), dtype=np.float64)
    turn_dones = np.zeros((n_turns,), dtype=np.bool_)
    turn_ep_ids = np.zeros((n_turns,), dtype=np.int64)
    dec_to_turn = np.empty((n,), dtype=np.int64)

    for b in range(n_turns):
        s = int(bucket_starts[b])
        e = int(bucket_starts[b + 1]) if (b + 1 < n_turns) else n
        orig_idxs = sort_idx[s:e]
        dec_to_turn[orig_idxs] = b
        turn_ep_ids[b] = int(ep_sorted[s])
        turn_rewards[b] = float(np.sum(r_np[orig_idxs]))
        if value_agg == "first":
            turn_values[b] = float(v_np[orig_idxs[0]])
        else:
            turn_values[b] = float(np.mean(v_np[orig_idxs]))
        turn_dones[b] = bool(np.any(d_np[orig_idxs]))

    adv, ret = compute_turn_gae(
        turn_rewards,
        turn_values,
        turn_dones,
        gamma=gamma,
        lam=lam,
        normalize=normalize,
        episode_ids=turn_ep_ids,
        decision_turn_indices=dec_to_turn,
        clip_adv=clip_adv,
        eps=eps,
    )
    if is_torch:
        return (
            torch.from_numpy(np.asarray(adv, dtype=np.float64)).to(device=out_device, dtype=out_torch_dtype),
            torch.from_numpy(np.asarray(ret, dtype=np.float64)).to(device=out_device, dtype=out_torch_dtype),
        )
    return np.asarray(adv, dtype=out_np_dtype), np.asarray(ret, dtype=out_np_dtype)


# ============================================================================
# 2. Reference-Normalized CF-DPO Loss (Zero Action-Count K Bias)
# ============================================================================

def _ref_cf_dpo_chunk_loss(
    delta_c: torch.Tensor,
    sc_c: torch.Tensor,
    vm_c: torch.Tensor,
    gid_c: torch.Tensor,
    *,
    beta_f: float,
    margin_f: float,
    score_temp_f: Optional[float],
) -> Tuple[torch.Tensor, int]:
    """Compute exact per-group weighted reference-normalized CF-DPO loss sum on a bounded chunk."""
    m = int(delta_c.shape[0])
    zero = delta_c.sum() * 0.0
    if m < 2:
        return zero, 0

    same_g = gid_c.unsqueeze(1) == gid_c.unsqueeze(0)
    ds = sc_c.unsqueeze(1) - sc_c.unsqueeze(0)
    pair_mask = same_g & vm_c.unsqueeze(1) & vm_c.unsqueeze(0) & (ds > margin_f)
    if not bool(pair_mask.any().item()):
        return zero, 0

    if score_temp_f is not None:
        w = torch.where(pair_mask, torch.sigmoid(ds / score_temp_f), torch.zeros_like(ds))
    else:
        w = pair_mask.to(dtype=torch.float32)

    # Exact DPO preference logit: beta * ((log pi(a_w|s_w) - log pi_ref(a_w|s_w)) - (log pi(a_l|s_l) - log pi_ref(a_l|s_l)))
    d_delta = delta_c.unsqueeze(1) - delta_c.unsqueeze(0)
    pl = torch.where(pair_mask, F.softplus(-beta_f * d_delta), torch.zeros_like(d_delta))

    uniq_g, inv = torch.unique(gid_c, return_inverse=True)
    n_g = int(uniq_g.shape[0])
    row_w = w.sum(dim=1)
    row_wl = (w * pl).sum(dim=1)
    g_w = torch.zeros((n_g,), dtype=torch.float32, device=delta_c.device)
    g_wl = torch.zeros((n_g,), dtype=torch.float32, device=delta_c.device)
    g_w.scatter_add_(0, inv, row_w)
    g_wl.scatter_add_(0, inv, row_wl)
    active = g_w > 0.0
    n_active = int(active.sum().item())
    if n_active == 0:
        return zero, 0
    return (g_wl[active] / g_w[active]).sum(), n_active


def compute_ref_normalized_cf_dpo_loss(
    cur_logp: torch.Tensor,
    ref_logp: Optional[torch.Tensor],
    group_ids: Optional[torch.Tensor],
    outcomes: torch.Tensor,
    beta: float = DEFAULT_CF_DPO_BETA,
    margin: float = DEFAULT_CF_DPO_MARGIN,
    action_counts: Optional[torch.Tensor] = None,
    *,
    valid_mask: Optional[torch.Tensor] = None,
    score_temp: Optional[float] = 0.25,
    max_group_size: int = 256,
) -> torch.Tensor:
    """Strict-FP32 Reference-Normalized Counterfactual DPO Loss (invariant to action count `K`).

    Compares reference-normalized log-likelihood ratios across paired counterfactual branches:
        `delta_i = log pi(a_i | s_i) - log pi_ref(a_i | s_i)`
        `loss_wl = softplus(-beta * (delta_w - delta_l))`
    for active ordered pairs `(w, l)` in the same counterfactual group satisfying
    `outcomes[w] > outcomes[l] + margin`.

    Why this fixes cross-state `K` bias:
      In raw `log pi(a|s)` ranking, a state with `K_w = 20` legal actions has baseline
      `log(1/20) = -3.00`, while a state with `K_l = 2` legal actions has baseline
      `log(1/2) = -0.69`, introducing a `-2.31` spurious bias purely from branching factor `K`.
      Subtracting `log pi_ref(a|s)` cancels the state-dependent partition/branching offset
      `log(1/K)` exactly, so `delta_w - delta_l` measures pure policy shift relative to `pi_ref`.

    If `action_counts` (`K_i`, number of legal actions per decision) is provided:
      - Decisions with `action_counts < 2` (forced single-action moves) are masked out.
      - If `ref_logp is None`, falls back to the analytical uniform baseline `-log(K_i)`
        so `delta_i = cur_logp_i + log(K_i)`.
    """
    _require_torch("compute_ref_normalized_cf_dpo_loss")
    beta_f = float(beta)
    margin_f = float(margin)
    score_temp_f = float(score_temp) if score_temp is not None else None
    if beta_f <= 0.0:
        raise ValueError(f"beta must be > 0, got {beta}")
    if margin_f < 0.0:
        raise ValueError(f"margin must be >= 0, got {margin}")
    if score_temp_f is not None and score_temp_f <= 0.0:
        raise ValueError(f"score_temp must be > 0, got {score_temp}")
    if ref_logp is None and action_counts is None:
        raise ValueError(
            "compute_ref_normalized_cf_dpo_loss requires ref_logp (or action_counts for uniform fallback)"
        )

    dev = cur_logp.device
    ac_ctx = (
        torch.amp.autocast(device_type=dev.type, enabled=False)
        if dev.type in ("cuda", "cpu")
        else contextlib.nullcontext()
    )
    with ac_ctx:
        lp = cur_logp.float()
        sc = outcomes.to(device=dev, dtype=torch.float32)
        if lp.shape != sc.shape:
            raise ValueError(f"cur_logp shape {tuple(lp.shape)} != outcomes shape {tuple(sc.shape)}")
        if lp.numel() == 0:
            return lp.sum() * 0.0

        if ref_logp is not None:
            ref_lp = ref_logp.detach().to(device=dev, dtype=torch.float32)
            if ref_lp.shape != lp.shape:
                raise ValueError(f"ref_logp shape {tuple(ref_lp.shape)} != cur_logp shape {tuple(lp.shape)}")
            delta = lp - ref_lp
        else:
            assert action_counts is not None
            k_t = action_counts.to(device=dev, dtype=torch.float32)
            if k_t.shape != lp.shape:
                raise ValueError(
                    f"action_counts shape {tuple(k_t.shape)} != cur_logp shape {tuple(lp.shape)}"
                )
            delta = lp + torch.log(k_t.clamp(min=1.0))

        vm = torch.isfinite(delta) & torch.isfinite(sc)
        if valid_mask is not None:
            vm_in = valid_mask.to(device=dev, dtype=torch.bool)
            if vm_in.shape != lp.shape:
                raise ValueError(f"valid_mask shape {tuple(vm_in.shape)} != cur_logp shape {tuple(lp.shape)}")
            vm = vm & vm_in
        if action_counts is not None:
            k_mask = action_counts.to(device=dev) >= 2
            if k_mask.shape != lp.shape:
                raise ValueError(
                    f"action_counts shape {tuple(k_mask.shape)} != cur_logp shape {tuple(lp.shape)}"
                )
            vm = vm & k_mask

        delta_safe = torch.where(vm, delta, torch.zeros_like(delta))
        sc_safe = torch.where(vm, sc, torch.zeros_like(sc))
        zero_loss = delta_safe.sum() * 0.0

        # 2D path: (G, B) groups of B branches each
        if lp.ndim == 2:
            if lp.shape[1] < 2:
                return zero_loss
            ds = sc_safe.unsqueeze(2) - sc_safe.unsqueeze(1)
            pair_mask = vm.unsqueeze(2) & vm.unsqueeze(1) & (ds > margin_f)
            if not bool(pair_mask.any().item()):
                return zero_loss
            if score_temp_f is not None:
                w = torch.where(pair_mask, torch.sigmoid(ds / score_temp_f), torch.zeros_like(ds))
            else:
                w = pair_mask.to(dtype=torch.float32)
            d_delta = delta_safe.unsqueeze(2) - delta_safe.unsqueeze(1)
            pl = torch.where(pair_mask, F.softplus(-beta_f * d_delta), torch.zeros_like(d_delta))
            g_w = w.sum(dim=(1, 2))
            g_wl = (w * pl).sum(dim=(1, 2))
            active = g_w > 0.0
            if not bool(active.any().item()):
                return zero_loss
            return (g_wl[active] / g_w[active]).mean()

        if lp.ndim != 1:
            raise ValueError(f"compute_ref_normalized_cf_dpo_loss expects 1D or 2D tensors, got {lp.ndim}D")

        n = int(lp.shape[0])
        if n < 2 or int(vm.sum().item()) < 2:
            return zero_loss

        if group_ids is None:
            gid = torch.zeros((n,), dtype=torch.long, device=dev)
        else:
            gid = group_ids.to(device=dev, dtype=torch.long)
            if gid.shape != lp.shape:
                raise ValueError(f"group_ids shape {tuple(gid.shape)} != cur_logp shape {tuple(lp.shape)}")

        if n <= 1024:
            loss_sum, n_active = _ref_cf_dpo_chunk_loss(
                delta_safe, sc_safe, vm, gid,
                beta_f=beta_f, margin_f=margin_f, score_temp_f=score_temp_f,
            )
            return (loss_sum / float(n_active)) if n_active > 0 else zero_loss

        # Large-batch path: sort by group_id so identical groups stay contiguous in bounded memory
        order = torch.argsort(gid)
        gid_s = gid[order]
        delta_s = delta_safe[order]
        sc_s = sc_safe[order]
        vm_s = vm[order]
        _, counts = torch.unique_consecutive(gid_s, return_counts=True)
        counts_list = counts.tolist()
        total_loss = zero_loss
        total_active = 0
        pos = 0
        chunk_start = 0
        chunk_len = 0
        cap = max(2, int(max_group_size))

        for c in counts_list:
            if c > cap:
                if chunk_len > 0:
                    ls, na = _ref_cf_dpo_chunk_loss(
                        delta_s[chunk_start : chunk_start + chunk_len],
                        sc_s[chunk_start : chunk_start + chunk_len],
                        vm_s[chunk_start : chunk_start + chunk_len],
                        gid_s[chunk_start : chunk_start + chunk_len],
                        beta_f=beta_f, margin_f=margin_f, score_temp_f=score_temp_f,
                    )
                    total_loss = total_loss + ls
                    total_active += na
                    chunk_len = 0
                sub = torch.linspace(pos, pos + c - 1, steps=cap, device=dev).long()
                ls, na = _ref_cf_dpo_chunk_loss(
                    delta_s[sub], sc_s[sub], vm_s[sub], gid_s[sub],
                    beta_f=beta_f, margin_f=margin_f, score_temp_f=score_temp_f,
                )
                total_loss = total_loss + ls
                total_active += na
                pos += c
                chunk_start = pos
                continue

            if chunk_len > 0 and chunk_len + c > 1024:
                ls, na = _ref_cf_dpo_chunk_loss(
                    delta_s[chunk_start : chunk_start + chunk_len],
                    sc_s[chunk_start : chunk_start + chunk_len],
                    vm_s[chunk_start : chunk_start + chunk_len],
                    gid_s[chunk_start : chunk_start + chunk_len],
                    beta_f=beta_f, margin_f=margin_f, score_temp_f=score_temp_f,
                )
                total_loss = total_loss + ls
                total_active += na
                chunk_start = pos
                chunk_len = 0

            if chunk_len == 0:
                chunk_start = pos
            chunk_len += c
            pos += c

        if chunk_len > 0:
            ls, na = _ref_cf_dpo_chunk_loss(
                delta_s[chunk_start : chunk_start + chunk_len],
                sc_s[chunk_start : chunk_start + chunk_len],
                vm_s[chunk_start : chunk_start + chunk_len],
                gid_s[chunk_start : chunk_start + chunk_len],
                beta_f=beta_f, margin_f=margin_f, score_temp_f=score_temp_f,
            )
            total_loss = total_loss + ls
            total_active += na

        return (total_loss / float(total_active)) if total_active > 0 else zero_loss


# ============================================================================
# 3. Exact Behavior old_logp, V-Trace Truncation & Moving pi_{k-1} Anchor
# ============================================================================

def compute_clipped_is_ratio(
    cur_logp: torch.Tensor,
    old_logp: torch.Tensor,
    *,
    clip_eps: float = 0.15,
    rho_bar: Optional[float] = None,
    log_ratio_clamp: float = 10.0,
) -> Dict[str, torch.Tensor]:
    """Compute exact off-policy importance ratio `exp(cur_logp - old_logp)` in FP32.

    Supports:
      - Standard PPO clipping `[1 - clip_eps, 1 + clip_eps]`
      - Optional V-trace truncation `vtrace_rho = min(rho_bar, ratio)` when `rho_bar` is set.
    """
    _require_torch("compute_clipped_is_ratio")
    if clip_eps < 0.0:
        raise ValueError(f"clip_eps must be >= 0, got {clip_eps}")
    if rho_bar is not None and float(rho_bar) <= 0.0:
        raise ValueError(f"rho_bar must be > 0, got {rho_bar}")

    log_ratio = (cur_logp.float() - old_logp.detach().float()).clamp(-float(log_ratio_clamp), float(log_ratio_clamp))
    ratio = log_ratio.exp()
    if rho_bar is not None:
        vtrace_rho = ratio.clamp(max=float(rho_bar))
    else:
        vtrace_rho = ratio
    clipped_ratio = ratio.clamp(1.0 - float(clip_eps), 1.0 + float(clip_eps))
    vtrace_clipped_ratio = vtrace_rho.clamp(1.0 - float(clip_eps), 1.0 + float(clip_eps))
    return {
        "log_ratio": log_ratio,
        "ratio": ratio,
        "vtrace_rho": vtrace_rho,
        "clipped_ratio": clipped_ratio,
        "vtrace_clipped_ratio": vtrace_clipped_ratio,
    }


def compute_ppo_clipped_surrogate(
    cur_logp: Union[np.ndarray, torch.Tensor],
    old_logp: Union[np.ndarray, torch.Tensor],
    advantages: Union[np.ndarray, torch.Tensor],
    *,
    clip_eps: float = 0.15,
    log_ratio_clamp: float = 10.0,
) -> Union[np.ndarray, torch.Tensor]:
    """Compute per-row PPO clipped surrogate loss `-min(ratio * adv, clip(ratio) * adv)`.

    Always uses UNCLAMPED `ratio = exp(cur_logp - old_logp)` (never V-Trace `vtrace_rho`)
    so negative-advantage samples (`adv < 0`) with `ratio > 1 + clip_eps` always receive
    a live negative-policy-gradient signal instead of zero gradient.
    """
    if clip_eps < 0.0:
        raise ValueError(f"clip_eps must be >= 0, got {clip_eps}")
    if _is_torch_tensor(cur_logp):
        is_out = compute_clipped_is_ratio(
            cur_logp,
            old_logp,  # type: ignore[arg-type]
            clip_eps=clip_eps,
            rho_bar=None,
            log_ratio_clamp=log_ratio_clamp,
        )
        adv_t = advantages.to(device=cur_logp.device, dtype=torch.float32) if _is_torch_tensor(advantages) else torch.as_tensor(advantages, device=cur_logp.device, dtype=torch.float32)
        return -torch.minimum(is_out["ratio"] * adv_t, is_out["clipped_ratio"] * adv_t)
    cur_np = np.asarray(cur_logp, dtype=np.float64)
    old_np = np.asarray(old_logp, dtype=np.float64)
    adv_np = np.asarray(advantages, dtype=np.float64)
    log_ratio = np.clip(cur_np - old_np, -float(log_ratio_clamp), float(log_ratio_clamp))
    ratio = np.exp(log_ratio)
    r_clip = np.clip(ratio, 1.0 - float(clip_eps), 1.0 + float(clip_eps))
    return -np.minimum(ratio * adv_np, r_clip * adv_np)


def extract_behavior_old_logp(
    data: Mapping[str, np.ndarray],
    n_samples: int,
    *,
    device: torch.device,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Extract recorded behavior policy `data['old_logp']` and finite validity mask."""
    _require_torch("extract_behavior_old_logp")
    if "old_logp" not in data:
        return None, None
    raw = np.asarray(data["old_logp"], dtype=np.float32).reshape(int(n_samples))
    valid = np.isfinite(raw) & (raw <= 1e-4)
    if not bool(valid.any()):
        return None, None
    safe_lp = np.where(valid, raw, 0.0).astype(np.float32, copy=False)
    return (
        torch.from_numpy(safe_lp).to(device=device, dtype=torch.float32),
        torch.from_numpy(valid.astype(np.bool_, copy=False)).to(device=device, dtype=torch.bool),
    )


def merge_behavior_and_init_logp(
    init_model_logp: torch.Tensor,
    behavior_old_lp: Optional[torch.Tensor],
    behavior_valid: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, str, float]:
    """Use exact behavior `old_logp` where valid, falling back to `init_model_logp` only if absent."""
    _require_torch("merge_behavior_and_init_logp")
    n = int(init_model_logp.numel())
    if behavior_old_lp is None or behavior_valid is None or n == 0:
        return init_model_logp, "init_model_recomputed", 0.0
    n_valid = int(behavior_valid.sum().item())
    if n_valid == 0:
        return init_model_logp, "init_model_recomputed", 0.0
    merged = torch.where(behavior_valid, behavior_old_lp, init_model_logp)
    frac = float(n_valid) / float(n)
    source = "behavior_npz" if n_valid == n else "mixed_behavior_init"
    return merged, source, frac


def resolve_trust_region_anchor(
    anchor_mode: str,
    *,
    init_cvfc: Union[str, Path],
    ref_cvfc: Optional[Union[str, Path]] = None,
    prev_cvfc: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Resolve the active KL / CF-DPO trust-region anchor checkpoint path(s).

    Modes:
      - `"frozen_ref"`: anchor to `ref_cvfc` if provided, else `init_cvfc` (legacy behavior).
      - `"moving_prev"`: anchor to `prev_cvfc` if provided, else `init_cvfc` (`pi_{k-1}`),
        so iterative waves move the trust region forward with `pi_{k-1}` instead of staying
        trapped inside a frozen `Arm D` `0%`-Deity basin even when `--ref-cvfc` is passed.
      - `"dual_anchor"`: moving trust-region anchor `pi_{k-1}` (`prev_cvfc` if provided, else
        `init_cvfc`) for general compounding across all subsystems, PLUS preserved frozen anchor
        `pi_0` (`ref_cvfc` if provided, else `init_cvfc`, e.g. frozen `Arm D`) for unconditional
        `SUB 12` & peace-gated `SUB 1` safety locking.
    """
    mode_raw = str(anchor_mode).strip().lower()
    if mode_raw not in _ANCHOR_MODE_ALIASES:
        raise ValueError(
            f"Unknown anchor_mode {anchor_mode!r}; expected one of {VALID_ANCHOR_MODES} (or alias 'arm_d')"
        )
    mode = _ANCHOR_MODE_ALIASES[mode_raw]

    init_p = Path(init_cvfc)
    ref_p = Path(ref_cvfc) if (ref_cvfc is not None and str(ref_cvfc).strip()) else None
    prev_p = Path(prev_cvfc) if (prev_cvfc is not None and str(prev_cvfc).strip()) else None

    if mode == "moving_prev":
        moving_p = prev_p if prev_p is not None else init_p
        frozen_p: Optional[Path] = None
        anchor_p = moving_p
    elif mode == "dual_anchor":
        moving_p = prev_p if prev_p is not None else init_p
        frozen_p = ref_p if ref_p is not None else init_p
        anchor_p = moving_p
    else:
        moving_p = init_p
        frozen_p = ref_p if ref_p is not None else init_p
        anchor_p = frozen_p

    same_as_init = anchor_p.resolve() == init_p.resolve()
    same_frozen_as_init = (frozen_p.resolve() == init_p.resolve()) if frozen_p is not None else False
    return {
        "anchor_mode": mode,
        "requested_anchor_mode": mode_raw,
        "effective_anchor_path": anchor_p,
        "same_anchor_as_init": same_as_init,
        "frozen_ref_path": ref_p,
        "moving_anchor_path": moving_p,
        "frozen_anchor_path": frozen_p,
        "same_frozen_as_init": same_frozen_as_init,
    }


__all__ = [
    "DEFAULT_CF_DPO_BETA",
    "DEFAULT_CF_DPO_MARGIN",
    "DEFAULT_GAE_LAMBDA",
    "DEFAULT_GAMMA_TURN",
    "VALID_ANCHOR_MODES",
    "broadcast_turn_to_decisions",
    "compute_clipped_is_ratio",
    "compute_decision_level_turn_gae",
    "compute_ppo_clipped_surrogate",
    "compute_ref_normalized_cf_dpo_loss",
    "compute_turn_gae",
    "extract_behavior_old_logp",
    "merge_behavior_and_init_logp",
    "resolve_trust_region_anchor",
]
