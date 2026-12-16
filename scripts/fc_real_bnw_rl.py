#!/usr/bin/env python3
"""Zero-Sim-Gap Real-BNW On-Policy Fleet PPO / CISPO Collector & Trainer (`scripts/fc_real_bnw_rl.py`).

Two clean subcommands:
  1. `collect` (runs on `civ5-controller`, pure NumPy, drives N Spot CPU VMs with unconditional auto-stop):
     - Runs fresh on-policy stochastic (`--temp 0.20`) unmodified-BNW games across any difficulty mix
       (e.g. `prince:18,king:24,emperor:12,deity:6`, plus optional `--include-selfplay 18`).
     - Computes exact per-turn Real-BNW discounted returns combining:
         * Official terminal outcome (`+1.0` Win, `+0.40` Non-Time bonus, `-1.0` Loss / Eliminated)
         * Real-empire zero-wonder potential delta (cities, pop, science, production, techs, workers)
         * Explicit anti-bankruptcy penalty (`-0.015` per bankrupt turn) & city-loss penalty (`-0.12` per city lost)
         * Space funnel bonus (`+0.25` Apollo, `+0.20` per SS part built/added)
     - Packs exact `PureCivFormer` tensors + exact C++ `old_logp` + `returns` + `turn_rewards` into `.npz`.

  2. `train` (runs on `civ5-rl-learner`, 1xA100 per arm in Discovery Mode or multi-epoch PPO/CISPO):
     - Trains `PureCivFormer Deep-128` directly on the collected on-policy Real-BNW `.npz` batch
       with strict FP32 PPO/CISPO ratio clipping against exact C++ `old_logp`, HL-Gauss value head,
       optional `--space-bank` supervised CE (Apollo / SS parts), and optional `--preserve-bank`
       Real-BNW Policy Preservation KL (`--preserve-coef`).
     - Exports `.cvfc v1` with ZERO architecture or FoW change (`cp_leak = 0`).
"""
from __future__ import annotations

import argparse
import bisect
import concurrent.futures
import contextlib
import csv
import gzip
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for p in (str(SCRIPTS_DIR), str(SRC_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import fc_build_preserve_bank as bm  # noqa: E402
import fc_eval  # noqa: E402
import fc_eval_fleet as fleet  # noqa: E402
from civ_ai.civ5.training.rl_methodology_fixes import (  # noqa: E402
    DEFAULT_BPTT_BURN_IN,
    DEFAULT_BPTT_LEN,
    DEFAULT_CF_DPO_BETA,
    DEFAULT_CF_DPO_MARGIN,
    DEFAULT_GAE_LAMBDA,
    DEFAULT_GAMMA_TURN,
    VALID_ANCHOR_MODES,
    build_recurrent_turn_chunks,
    compute_clipped_is_ratio,
    compute_clipped_pbrs_decision_deltas,
    compute_decision_level_turn_gae,
    compute_ref_normalized_cf_dpo_loss,
    compute_turn_gae,
    extract_behavior_old_logp,
    extract_episode_turn_first_indices,
    merge_behavior_and_init_logp,
    pack_recurrent_chunk_minibatches,
    resolve_trust_region_anchor,
)


DIFF_HANDICAP = {
    "prince": "HANDICAP_PRINCE",
    "king": "HANDICAP_KING",
    "emperor": "HANDICAP_EMPEROR",
    "immortal": "HANDICAP_IMMORTAL",
    "deity": "HANDICAP_DEITY",
    "selfplay": "HANDICAP_PRINCE",
}


DIFF_TO_ID = {
    "prince": 0,
    "king": 1,
    "emperor": 2,
    "immortal": 3,
    "deity": 4,
    "selfplay": 5,
}

DEFAULT_RL_V_WIN_MIN: float = -1.5
DEFAULT_RL_V_WIN_MAX: float = 3.8
DEFAULT_MEM_DRIFT_COEF: float = 0.02
DEFAULT_SUB_BALANCE_ALPHA: float = 0.70
SUB_PG_WEIGHT_MIN: float = 0.15
SUB_PG_WEIGHT_MAX: float = 6.00
DEFAULT_RL_CRITIC_GRAD_SCALE: float = 0.1
DEFAULT_RL_CRITIC_GRAD_SCALE_BPTT: float = 0.015
DEFAULT_CRN_GRPO_MIN_EPISODES: int = 4
DEFAULT_CRN_GRPO_WEIGHT: float = 0.25
DEFAULT_VAL_MAX_SUB_KL_MIN_SAMPLES: int = 32
DEFAULT_VAL_MAX_SUB_KL_FULL_WEIGHT_SAMPLES: int = 128


def compute_turn_inverse_decision_weights(
    episode_ids: Optional[Any],
    turns: Optional[Any],
    *,
    n_samples: Optional[int] = None,
) -> np.ndarray:
    """Compute per-row `1.0 / decisions_in_turn` weights grouped strictly by `(episode_id, turn)`.

    Ensures a 25-unit late war turn has exact total weight `1.0` (matching a 1-decision
    founding/tech turn) for `v_loss`, `cap_risk_bce`, and `diff_adv` normalization.
    """
    if turns is None:
        n = int(n_samples or (len(episode_ids) if episode_ids is not None else 0))
        return np.ones((n,), dtype=np.float32)

    if hasattr(turns, "detach"):
        t_np = turns.detach().cpu().numpy().astype(np.int64, copy=False).reshape(-1)
    else:
        t_np = np.asarray(turns, dtype=np.int64).reshape(-1)
    n = int(t_np.shape[0])
    if n == 0:
        return np.empty((0,), dtype=np.float32)

    if episode_ids is None:
        ep_np = np.zeros((n,), dtype=np.int64)
    elif hasattr(episode_ids, "detach"):
        ep_np = episode_ids.detach().cpu().numpy().astype(np.int64, copy=False).reshape(-1)
    else:
        ep_np = np.asarray(episode_ids, dtype=np.int64).reshape(-1)
    if ep_np.shape[0] != n:
        raise ValueError(f"episode_ids length {ep_np.shape[0]} != turns length {n}")

    order = np.lexsort((t_np, ep_np))
    ep_s = ep_np[order]
    t_s = t_np[order]
    is_new = np.empty((n,), dtype=np.bool_)
    is_new[0] = True
    if n > 1:
        is_new[1:] = (ep_s[1:] != ep_s[:-1]) | (t_s[1:] != t_s[:-1])
    starts = np.flatnonzero(is_new)
    counts = np.diff(np.append(starts, n)).astype(np.float32)
    inv_sorted = np.repeat(1.0 / np.maximum(counts, np.float32(1.0)), counts.astype(np.int64))
    w = np.empty((n,), dtype=np.float32)
    w[order] = inv_sorted
    return w


def compute_sub_pg_weights(
    sid_tr: Any,
    *,
    n_subsystems: int = 15,
    alpha: float = DEFAULT_SUB_BALANCE_ALPHA,
    clamp_min: float = SUB_PG_WEIGHT_MIN,
    clamp_max: float = SUB_PG_WEIGHT_MAX,
) -> Any:
    """Compute sample-mean-normalized inverse-frequency per-subsystem PG weights."""
    import torch

    n_sub = int(n_subsystems)
    is_torch_sid = hasattr(sid_tr, "device") and not isinstance(sid_tr, np.ndarray)
    dev = sid_tr.device if is_torch_sid else torch.device("cpu")
    weights = torch.ones((n_sub,), dtype=torch.float32, device=dev)
    alpha_f = float(alpha)
    if alpha_f <= 0.0:
        return weights
    sid_l = sid_tr.long().clamp(0, n_sub - 1) if is_torch_sid else torch.as_tensor(sid_tr, dtype=torch.long).clamp(0, n_sub - 1)
    if int(sid_l.numel()) == 0:
        return weights
    counts = torch.bincount(sid_l, minlength=n_sub).float()
    pos = counts > 0
    if not bool(pos.any().item()):
        return weights
    mean_c = counts[pos].mean().clamp(min=1.0)
    w_raw = torch.where(pos, (mean_c / counts.clamp(min=1.0)).pow(alpha_f), torch.ones_like(counts))
    w_raw = w_raw.clamp(float(clamp_min), float(clamp_max))
    mean_w = w_raw[sid_l].mean().clamp(min=1e-6)
    return (w_raw / mean_w).to(dev)


def compute_ppo_pg_row(
    ratio: Any,
    r_clip: Any,
    vtrace_rho: Any,
    adv_eff: Any,
    *,
    clip_eps: float,
    clip_eps_high: Optional[float] = None,
    rho_bar: Optional[float] = None,
    behavior_temp: Optional[Any] = None,
) -> Any:
    """Compute temperature-invariant, V-Trace-bounded PPO/DAPO clipped surrogate per row.

    - Multiplies `pg_row` by detached `behavior_temp` so differentiating `new_lp_beh = log_softmax(logits / T)`
      cancels the `1/T` gradient amplification across `T in [0.15, 0.35]` and matches `ema_kl`/`ent` at `T=1.0`.
    - Supports DAPO Clip-Higher via optional `clip_eps_high` (asymmetric `[1 - clip_eps, 1 + clip_eps_high]`).
    - When `rho_bar > 0`, caps positive clipping at `min(1 + clip_eps_high, rho_bar)` and bounds extreme off-policy
      negative-advantage gradients by detached `min(1, rho_bar / ratio)` while ALWAYS preserving a live
      negative gradient when `adv_eff < 0` and `ratio >= 1 - clip_eps`.
    """
    import torch

    eps_lo = float(clip_eps)
    eps_hi = float(clip_eps if clip_eps_high is None else clip_eps_high)
    has_rho = rho_bar is not None and float(rho_bar) > 0.0
    if has_rho:
        rho_f = float(rho_bar)
        r_hi = min(1.0 + eps_hi, rho_f)
        r_lo = min(max(0.0, 1.0 - eps_lo), r_hi)
        r_clip_ppo = ratio.clamp(r_lo, r_hi)
        vt_scale = (vtrace_rho / ratio.clamp(min=1e-8)).detach()
        use_unclipped = torch.where(adv_eff >= 0.0, ratio <= r_hi, ratio >= r_lo)
        pg_row = -torch.where(use_unclipped, (vt_scale * ratio) * adv_eff, r_clip_ppo.detach() * adv_eff)
    else:
        pg_row = -torch.minimum(ratio * adv_eff, r_clip * adv_eff)
    if behavior_temp is not None:
        bt_scale = behavior_temp.detach().to(device=pg_row.device, dtype=pg_row.dtype).clamp(min=1e-3)
        pg_row = pg_row * bt_scale
    return pg_row


def compute_cispo_pg_row(
    r_clip_vt: Any,
    adv_eff: Any,
    new_lp_beh: Any,
    *,
    ratio: Optional[Any] = None,
    clip_eps: Optional[float] = None,
    behavior_temp: Optional[Any] = None,
) -> Any:
    """Compute temperature-invariant, behavior-consistent CISPO surrogate per row.

    Matches `compute_ppo_pg_row` by differentiating `T.detach() * log_softmax(logits / T)[a]`
    so the score function aligns with the behavior-policy IS ratio `r_clip_vt = clip(pi_T / mu_T)`,
    cancels `1/T` gradient amplification across `T in [0.15, 0.35]`, and vanishes cleanly on
    saturated decisions (`pi_T(top1) -> 1`) instead of injecting `T=1.0` ghost gradients.

    Bug #223 fix: when `ratio` and `clip_eps` are supplied, enforce an exact lower trust-region
    cutoff (`weight = 0` when `adv_eff < 0` and `ratio < 1 - clip_eps`) so negative-advantage rows
    cannot push `new_lp_beh -> -inf` with a constant `1 - clip_eps` multiplier after leaving the
    lower trust region, while retaining CISPO's bounded upper-clipped gradient for `adv_eff > 0`.
    """
    import torch

    w = r_clip_vt.detach()
    if ratio is not None and clip_eps is not None:
        r_lo = max(0.0, 1.0 - float(clip_eps))
        neg_below_lo = (adv_eff.detach() < 0.0) & (ratio.detach() < r_lo)
        w = torch.where(neg_below_lo, torch.zeros_like(w), w)
    pg_row = -(w * adv_eff.detach() * new_lp_beh)
    if behavior_temp is not None:
        bt_scale = behavior_temp.detach().to(device=pg_row.device, dtype=pg_row.dtype).clamp(min=1e-3)
        pg_row = pg_row * bt_scale
    return pg_row


def compute_awr_pg_row(
    adv_eff: Any,
    new_lp_beh: Any,
    *,
    awr_beta: float,
    vtrace_rho: Optional[Any] = None,
    behavior_temp: Optional[Any] = None,
    active: Optional[Any] = None,
) -> Any:
    """Compute temperature-invariant, behavior-consistent AWR surrogate per row."""
    import torch

    awr_adv = (adv_eff * vtrace_rho.detach()) if vtrace_rho is not None else adv_eff
    w_awr = torch.exp((awr_adv.detach() * float(awr_beta)).clamp(-4.0, 3.0))
    if active is not None:
        w_awr = w_awr.masked_fill(~active, 0.)
        mean_weight = w_awr.sum() / active.sum().clamp_min(1)
    else:
        mean_weight = w_awr.mean()
    w_awr = w_awr / mean_weight.clamp(min=1e-6)
    pg_row = -(w_awr * new_lp_beh)
    if behavior_temp is not None:
        bt_scale = behavior_temp.detach().to(device=pg_row.device, dtype=pg_row.dtype).clamp(min=1e-3)
        pg_row = pg_row * bt_scale
    return pg_row


def _behavior_log_distribution(scaled: Any, mask: Any, uniform_eps: Optional[Any]) -> Any:
    """Apply the actor's legal-only exploration after temperature scaling."""
    import torch
    import torch.nn.functional as F

    lp = F.log_softmax(scaled.masked_fill(~mask, -1e9), dim=-1)
    if uniform_eps is None:
        return lp
    eps = uniform_eps.detach().float().reshape(-1, 1)
    count = mask.sum(-1, keepdim=True).clamp_min(1)
    mixed = torch.logaddexp(lp + torch.log1p(-eps), torch.log(eps / count))
    return mixed.masked_fill(~mask, -1e9)


def compute_behavior_entropy_bonus(
    logits: Any,
    cand_mask: Any,
    behavior_temp: Optional[Any] = None,
    uniform_eps: Optional[Any] = None,
) -> Tuple[Any, Any]:
    """Compute temperature-matched PPO entropy bonus & diagnostic behavior entropy (Bug #23).

    When rollouts are collected at `behavior_temp = T` (e.g. `T in [0.15, 0.35]`), `pg_loss`
    differentiates `log_softmax(logits / T)` scaled by `T.detach()`, so confident states with
    `gap / T >> 1` have near-zero PPO gradient (`1 - pi_T(top1) < 1e-6`). Computing the entropy
    bonus at `T = 1.0` creates an unopposed ghost gradient (`10^3-10^11x` larger than PPO on
    sharp subsystems like `SUB_CITY_PURCHASE`/`SUB_CITY_CITIZENS`), monotonically melting logit
    margins (`H: 0.60 -> 1.19`) across iterations.

    Instead, compute entropy on the exact behavior distribution `pi_T = softmax(logits / T)` and
    scale each row by `T.detach()` so `d(T * H(pi_T))/dz` is strictly temperature-invariant and
    automatically vanishes alongside `d(pg_loss)/dz` on saturated decisions.

    Returns `(ent_bonus_scalar, raw_behavior_entropy_scalar)`. When `behavior_temp is None`,
    reduces identically to standard `T = 1.0` entropy.
    """
    import torch

    lg_f = logits.float()
    cm_b = cand_mask.bool()
    if behavior_temp is not None:
        bt = behavior_temp.detach().to(device=lg_f.device, dtype=lg_f.dtype).reshape(-1)
        bt = torch.where(torch.isfinite(bt) & (bt > 0.0), bt, torch.ones_like(bt)).clamp(min=1e-3)
        lg_eff = lg_f / bt.unsqueeze(-1)
    else:
        bt = None
        lg_eff = lg_f
    lp_b = _behavior_log_distribution(lg_eff, cm_b, uniform_eps)
    p_b = lp_b.exp()
    ent_row = -torch.where(cm_b, p_b * lp_b, torch.zeros_like(p_b)).sum(dim=-1)
    raw_beh_ent = ent_row.mean()
    if bt is not None:
        ent_bonus = (ent_row * bt).mean()
    else:
        ent_bonus = raw_beh_ent
    return ent_bonus, raw_beh_ent


def compute_shrunk_max_sub_kl(
    sub_kl_by_id: Mapping[int, float],
    sub_cnt_by_id: Union[Mapping[int, int], Sequence[int], np.ndarray],
    *,
    min_samples: int = DEFAULT_VAL_MAX_SUB_KL_MIN_SAMPLES,
    full_weight_samples: int = DEFAULT_VAL_MAX_SUB_KL_FULL_WEIGHT_SAMPLES,
) -> Tuple[float, int, Dict[int, float]]:
    """Compute min-sample shrunk max per-subsystem KL (`cnt >= min_samples`, shrunk by `min(1.0, cnt / full_weight_samples)`)."""
    min_n = max(1, int(min_samples))
    full_n = float(max(min_n, int(full_weight_samples)))
    shrunk: Dict[int, float] = {}
    for sid_i, v in sub_kl_by_id.items():
        if v is None:
            continue
        vf = float(v)
        if not math.isfinite(vf):
            continue
        sid_int = int(sid_i)
        if isinstance(sub_cnt_by_id, Mapping):
            cnt = int(sub_cnt_by_id.get(sid_int, 0))
        else:
            cnt = int(sub_cnt_by_id[sid_int]) if 0 <= sid_int < len(sub_cnt_by_id) else 0
        if cnt >= min_n:
            shrunk[sid_int] = round(vf * min(1.0, float(cnt) / full_n), 6)
    if not shrunk:
        return 0.0, -1, shrunk
    max_sid = max(shrunk, key=shrunk.__getitem__)
    return round(float(shrunk[max_sid]), 6), int(max_sid), shrunk


def reduce_pg_rows(pg_row, weights=None, active=None):
    """Only dynamic sampling changes the reduction. Preserve genuine zero advantages."""
    if active is None:
        return pg_row.mean() if weights is None else (pg_row * weights).mean()
    retained = active.to(pg_row.dtype)
    if weights is not None:
        retained = retained * weights
    return (pg_row * retained).sum() / retained.sum().clamp_min(1e-8)


def logged_plan_commitments(data, n, n_plans, device):
    """Only explicit sampled decisions can support categorical PPO.

    Current FCT1 stores a continuous mixture, never a draw. A sampler must
    supply both aligned columns, with -1 for rows holding an earlier choice.
    """
    import torch

    if "sampled_plan_idx" not in data or "plan_behavior_logp" not in data:
        return None
    idx = np.asarray(data["sampled_plan_idx"])
    lp = np.asarray(data["plan_behavior_logp"])
    if (idx.shape != (n,) or lp.shape != (n,) or idx.dtype.kind not in "iu"
            or lp.dtype.kind != "f" or np.any(idx < -1) or np.any(idx >= n_plans)):
        return None
    sampled = idx >= 0
    lp = lp.astype(np.float32, copy=False)
    if not sampled.any() or not np.isfinite(lp[sampled]).all() or np.any(lp[sampled] > 0):
        return None
    return (torch.as_tensor(idx, dtype=torch.long, device=device),
            torch.as_tensor(np.where(sampled, lp, 0.), device=device))


def normalize_training_advantages(train_idx: Any, raw_adv: Any, ret: Any, diff_id: Any,
                                  seed_t: Any, episode_id_t: Any, **options: Any) -> Tuple[Any, Dict[str, Any]]:
    """Compute statistics and CRN groups on the training partition only."""
    if train_idx.numel() == raw_adv.numel():
        return compute_normalized_advantages(raw_adv, ret, diff_id, seed_t, episode_id_t, **options)
    args = (raw_adv, ret, diff_id, seed_t, episode_id_t)
    subset = [x[train_idx] if x is not None else None for x in args]
    kwargs = {k: v[train_idx] if k.endswith("_t") and v is not None else v for k, v in options.items()}
    train_adv, stats = compute_normalized_advantages(*subset, **kwargs)
    if options.get("pg_active_t") is not None:
        options["pg_active_t"].zero_().index_copy_(0, train_idx, kwargs["pg_active_t"])
    # Minibatches index the original rows. Held-out rows are never optimized.
    return raw_adv.new_zeros(raw_adv.shape).index_copy_(0, train_idx, train_adv), stats


def normalize_training_plan_advantages(raw, revisions, train_idx):
    """Keep held-out PLAN revisions out of the training mean, scale and loss."""
    import torch

    mask = torch.zeros_like(revisions, dtype=torch.bool)
    mask[train_idx] = revisions[train_idx].bool()
    out = torch.zeros_like(raw)
    values = raw[mask]
    if values.numel() >= 2:
        values = (values - values.mean()) / (values.std(unbiased=False) + 1e-6)
    out[mask] = values.clamp(-4.0, 4.0)
    return out, mask


def compute_normalized_advantages(
    raw_adv: Any,
    ret: Any,
    diff_id: Any,
    seed_t: Any,
    episode_id_t: Optional[Any] = None,
    *,
    crn_grpo: bool = True,
    min_group_decisions: int = 32,
    min_group_episodes: int = DEFAULT_CRN_GRPO_MIN_EPISODES,
    crn_grpo_weight: float = DEFAULT_CRN_GRPO_WEIGHT,
    dr_grpo: bool = False,
    dynamic_sampling_min_std: float = 0.0,
    pg_active_t: Optional[Any] = None,
    done_t: Optional[Any] = None,
    cf_score_t: Optional[Any] = None,
    turn_t: Optional[Any] = None,
    turn_weights_t: Optional[Any] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Normalize advantages safely with turn-uniform `diff_adv` and episode-level CRN-GRPO / Dr.GRPO.

    - Weights `diff_adv` mean & std by `1.0 / decisions_in_turn` (per `(episode_id, turn)`)
      when turn metadata or `turn_weights_t` is provided so 25-unit war turns do not dominate
      1-decision founding/tech turns.
    - Single-episode and partial-replicate (`n_eps_g < min_group_episodes`, default `4`)
      `(diff_id, seed)` groups fall back cleanly to per-difficulty `diff_adv` to avoid
      streaming partial-group bias.
    - Complete CRN groups (`n_eps_g >= min_group_episodes` and `cnt_g >= min_group_decisions`):
      - When `dynamic_sampling_min_std > 0`, drops degenerate zero-variance groups (`std_ep < min_std`)
        by setting `adv[m_g] = 0.0` (DAPO Dynamic Sampling) so dead groups do not dilute active gradients.
      - When `dr_grpo=True`, centers `(ep_outcomes - mean_ep)` WITHOUT per-group std division
        (divided only by a single batch-wide RMS scale >= 0.25), eliminating GRPO difficulty/noise bias.
      - Blends episode-uniform CRN-GRPO/Dr.GRPO with per-difficulty GAE via
        `w_grpo * grpo_g + (1 - w_grpo) * crit_g`.
    """
    import torch

    n = int(raw_adv.numel())
    if pg_active_t is not None:
        pg_active_t.fill_(True)
    if n == 0:
        return torch.zeros_like(raw_adv), {
            "crn_grpo_multi_ep_frac": 0.0,
            "crn_grpo_multi_ep_groups": 0,
            "crn_grpo_fallback_diff_frac": 0.0,
            "dr_grpo": bool(dr_grpo),
            "dynamic_sampling_min_std": float(dynamic_sampling_min_std),
            "dynamic_sampling_dropped_groups": 0,
            "dynamic_sampling_dropped_frac": 0.0,
        }

    raw_f = raw_adv.float()
    ret_f = ret.float()
    diff_l = diff_id.long()
    seed_l = seed_t.long()
    ep_l = episode_id_t.long() if episode_id_t is not None else None
    done_b = done_t.bool() if done_t is not None else None
    cf_f = cf_score_t.float() if cf_score_t is not None else None
    turn_l = turn_t.long() if turn_t is not None else None

    if turn_weights_t is not None:
        w_f = turn_weights_t.to(device=raw_f.device, dtype=raw_f.dtype).reshape(-1)
        w_f = torch.where(torch.isfinite(w_f) & (w_f > 0.0), w_f, torch.ones_like(w_f))
    elif ep_l is not None and turn_l is not None:
        w_np = compute_turn_inverse_decision_weights(ep_l, turn_l, n_samples=n)
        w_f = torch.from_numpy(w_np).to(device=raw_f.device, dtype=raw_f.dtype)
    else:
        w_f = torch.ones((n,), device=raw_f.device, dtype=raw_f.dtype)

    def _weighted_mean_std(vals: Any, weights: Any) -> Tuple[Any, Any]:
        w_sum = weights.sum().clamp(min=1e-8)
        mean_v = (vals * weights).sum() / w_sum
        if int(vals.numel()) >= 2:
            var_v = (((vals - mean_v) ** 2) * weights).sum() / w_sum
            std_v = torch.sqrt(var_v.clamp(min=0.0))
        else:
            std_v = torch.zeros((), device=vals.device, dtype=vals.dtype)
        return mean_v, std_v

    def _difficulty_advantages(active: Any) -> Any:
        # Exclude dropped groups from both the per-difficulty baseline and
        # the global fallback used by small, partially collected groups.
        g_mean, g_std = _weighted_mean_std(raw_f[active], w_f[active])

        diff_adv = torch.zeros_like(raw_f)
        for did_v in torch.unique(diff_l[active]).tolist():
            m_d = active & (diff_l == int(did_v))
            cnt_d = int(m_d.sum().item())
            n_ep_d = int(torch.unique(ep_l[m_d]).numel()) if ep_l is not None else 0
            if cnt_d >= 16 or (n_ep_d >= 2 and cnt_d >= 2):
                a_d = raw_f[m_d]
                mean_d, std_d = _weighted_mean_std(a_d, w_f[m_d])
                diff_adv[m_d] = (a_d - mean_d) / (std_d + 1e-6)
            else:
                diff_adv[m_d] = (raw_f[m_d] - g_mean) / (g_std + 1e-6)

        return diff_adv

    active = torch.ones_like(raw_f, dtype=torch.bool)
    if not crn_grpo:
        diff_adv = _difficulty_advantages(active)
        return diff_adv.clamp(-4.0, 4.0).to(dtype=raw_adv.dtype), {
            "crn_grpo_multi_ep_frac": 0.0,
            "crn_grpo_multi_ep_groups": 0,
            "crn_grpo_fallback_diff_frac": 1.0,
            "dr_grpo": bool(dr_grpo),
            "dynamic_sampling_min_std": float(dynamic_sampling_min_std),
            "dynamic_sampling_dropped_groups": 0,
            "dynamic_sampling_dropped_frac": 0.0,
        }

    group_adv = torch.zeros_like(raw_f)
    grouped = torch.zeros_like(active)
    group_key = diff_l * 100_000_000 + seed_l
    multi_ep_samples = 0
    multi_ep_groups = 0
    fallback_diff_samples = 0
    dropped_zero_var_groups = 0
    dropped_zero_var_samples = 0
    min_dec = int(min_group_decisions)
    min_eps = int(min_group_episodes)
    w_grpo = max(0.0, min(1.0, float(crn_grpo_weight)))
    w_crit = 1.0 - w_grpo
    dyn_min_std = max(0.0, float(dynamic_sampling_min_std))
    use_dr_grpo = bool(dr_grpo)
    dr_pending: List[Tuple[Any, Any, Any]] = []
    dr_centered_chunks: List[Any] = []

    for gk in torch.unique(group_key).tolist():
        m_g = group_key == int(gk)
        cnt_g = int(m_g.sum().item())
        ep_ids_g: Optional[Any] = None
        if ep_l is not None:
            ep_ids_g = ep_l[m_g]
            uniq_eps, ep_inv = torch.unique(ep_ids_g, return_inverse=True)
            n_eps_g = int(uniq_eps.numel())
        elif done_b is not None:
            dg = done_b[m_g]
            if bool((~dg).any().item()):
                ep_start = torch.zeros_like(dg)
                if cnt_g > 1:
                    ep_start[1:] = dg[:-1] & (~dg[1:])
                ep_ids_g = torch.cumsum(ep_start.long(), dim=0)
            else:
                ep_ids_g = torch.arange(cnt_g, device=raw_f.device, dtype=torch.long)
            uniq_eps, ep_inv = torch.unique(ep_ids_g, return_inverse=True)
            n_eps_g = int(uniq_eps.numel())
        else:
            n_eps_g = 0
            ep_inv = None

        if cnt_g >= min_dec and n_eps_g >= min_eps and ep_ids_g is not None and ep_inv is not None:
            # Compute ONE episode-level scalar outcome R_ep per distinct episode (NEVER normalize
            # mixed-turn remaining returns ret_f[m_g] across turns t=0..360!).
            r_g = ret_f[m_g]
            cf_g = cf_f[m_g] if cf_f is not None else None
            # A cutoff score omits future value. Use opening returns for the
            # whole CRN group if any replica requires truncation bootstrap, so
            # completed and incomplete replicas are compared on the same scale.
            if cf_g is not None and done_b is not None:
                terminals = torch.zeros(n_eps_g, device=raw_f.device, dtype=torch.long)
                terminals.scatter_add_(0, ep_inv, done_b[m_g].long())
                if bool((terminals == 0).any()):
                    cf_g = None
            t_g = turn_l[m_g] if turn_l is not None else None
            ep_outcomes = torch.empty((n_eps_g,), device=raw_f.device, dtype=raw_f.dtype)
            for k_ep in range(n_eps_g):
                m_ep = ep_inv == k_ep
                if cf_g is not None:
                    ep_outcomes[k_ep] = cf_g[m_ep].mean()
                elif t_g is not None:
                    t_ep = t_g[m_ep]
                    r_ep = r_g[m_ep]
                    min_t = t_ep.min()
                    ep_outcomes[k_ep] = r_ep[t_ep == min_t].mean()
                else:
                    ep_outcomes[k_ep] = r_g[m_ep][0]
            # Episode-uniform mean & std across the K distinct episodes (NOT decision-count weighted!)
            mean_ep = ep_outcomes.mean()
            std_ep = ep_outcomes.std(unbiased=False) if n_eps_g >= 2 else torch.zeros((), device=raw_f.device, dtype=raw_f.dtype)
            if dyn_min_std > 0.0 and float(std_ep.item()) < dyn_min_std:
                # DAPO Dynamic Sampling: zero out degenerate zero-variance CRN groups completely
                active[m_g] = False
                if pg_active_t is not None:
                    pg_active_t[m_g] = False
                dropped_zero_var_groups += 1
                dropped_zero_var_samples += cnt_g
                continue
            grouped[m_g] = True
            if use_dr_grpo:
                centered_ep = ep_outcomes - mean_ep
                dr_pending.append((m_g, ep_inv, centered_ep))
                dr_centered_chunks.append(centered_ep)
            else:
                grpo_ep = (ep_outcomes - mean_ep) / (std_ep + 0.10)
                group_adv[m_g] = grpo_ep[ep_inv]
            multi_ep_samples += cnt_g
            multi_ep_groups += 1
        else:
            fallback_diff_samples += cnt_g

    dr_global_scale = 1.0
    if use_dr_grpo and dr_pending:
        all_c = torch.cat(dr_centered_chunks, dim=0)
        rms = float(torch.sqrt((all_c ** 2).mean().clamp(min=0.0)).item())
        dr_global_scale = max(0.25, rms)
        for m_g, ep_inv, centered_ep in dr_pending:
            group_adv[m_g] = (centered_ep / dr_global_scale)[ep_inv]

    diff_adv = _difficulty_advantages(active)
    adv = torch.where(grouped, w_grpo * group_adv + w_crit * diff_adv, diff_adv)
    adv = adv.clamp(-4.0, 4.0).to(dtype=raw_adv.dtype)
    stats = {
        "crn_grpo_multi_ep_frac": round(float(multi_ep_samples) / float(max(1, n)), 5),
        "crn_grpo_multi_ep_groups": int(multi_ep_groups),
        "crn_grpo_fallback_diff_frac": round(float(fallback_diff_samples) / float(max(1, n)), 5),
        "dr_grpo": bool(use_dr_grpo),
        "dr_grpo_global_scale": round(float(dr_global_scale), 5),
        "dynamic_sampling_min_std": float(dyn_min_std),
        "dynamic_sampling_dropped_groups": int(dropped_zero_var_groups),
        "dynamic_sampling_dropped_frac": round(float(dropped_zero_var_samples) / float(max(1, n)), 5),
    }
    return adv, stats


def validation_openings(data: Mapping[str, np.ndarray], n: int) -> np.ndarray:
    """Legacy full-game batches use their rollout seeds."""
    key = "source_seed" if "source_seed" in data else "seed"
    return data[key].astype(np.int64, copy=False) if key in data else np.arange(n, dtype=np.int64)


def build_stratified_seed_val_split(
    seeds_np: np.ndarray,
    *,
    val_frac: float,
    rng_seed: int,
    official_outcome: Optional[np.ndarray] = None,
    returns: Optional[np.ndarray] = None,
    diff_ids: Optional[np.ndarray] = None,
    min_train_samples: int = 64,
    min_val_samples: int = 32,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Build a strictly seed-grouped, difficulty- and outcome-stratified train/val index split (zero map leak)."""
    seeds = np.asarray(seeds_np, dtype=np.int64).reshape(-1)
    n = int(seeds.shape[0])
    uniq_seeds = np.unique(seeds)
    n_uniq = int(uniq_seeds.size)
    empty_val = np.empty((0,), dtype=np.int64)
    full_tr = np.arange(n, dtype=np.int64)
    base_info: Dict[str, Any] = {
        "val_n_seeds": 0,
        "train_n_seeds": n_uniq,
        "val_pos_seeds": 0,
        "val_neg_seeds": 0,
        "stratified": False,
        "diff_stratified": False,
    }
    if not (0.0 < float(val_frac) < 0.5) or n == 0 or n_uniq < 5:
        return full_tr, empty_val, base_info

    min_val_s = 4 if n_uniq >= 10 else 1
    max_val_s = max(min_val_s, n_uniq // 3)
    n_val_s = min(max_val_s, max(min_val_s, int(round(n_uniq * float(val_frac)))))
    n_val_s = min(n_val_s, n_uniq - 1)

    seed_pos_flags: Optional[np.ndarray] = None
    if official_outcome is not None:
        oo = np.asarray(official_outcome, dtype=np.float32).reshape(-1)
        if oo.shape[0] == n:
            flags = np.array([bool(np.any(oo[seeds == s] > 0.0)) for s in uniq_seeds], dtype=np.bool_)
            if bool(flags.any()) and bool((~flags).any()):
                seed_pos_flags = flags
    if seed_pos_flags is None and returns is not None:
        ret_np = np.asarray(returns, dtype=np.float64).reshape(-1)
        if ret_np.shape[0] == n:
            seed_means = np.array([float(np.mean(ret_np[seeds == s])) for s in uniq_seeds], dtype=np.float64)
            med = float(np.median(seed_means))
            flags = seed_means > med
            if not (bool(flags.any()) and bool((~flags).any())):
                flags = seed_means >= med
            if not (bool(flags.any()) and bool((~flags).any())):
                order = np.argsort(seed_means, kind="mergesort")
                flags = np.zeros((n_uniq,), dtype=np.bool_)
                flags[order[n_uniq // 2 :]] = True
            if bool(flags.any()) and bool((~flags).any()):
                seed_pos_flags = flags

    rng_sp = np.random.default_rng(int(rng_seed) + 9973)
    cand_val = rng_sp.choice(uniq_seeds, size=n_val_s, replace=False)

    stratified_used = False
    diff_stratified_used = False
    pos_seed_set: set[int] = set()
    if seed_pos_flags is not None:
        pos_seed_set = set(uniq_seeds[seed_pos_flags].tolist())

    # Optional difficulty-aware stratification so held-out val metrics represent ALL difficulties in the batch
    seed_diffs: Optional[np.ndarray] = None
    if diff_ids is not None:
        d_arr = np.asarray(diff_ids, dtype=np.int64).reshape(-1)
        if d_arr.shape[0] == n:
            sd = np.array([int(d_arr[seeds == s][0]) for s in uniq_seeds], dtype=np.int64)
            uniq_d = np.unique(sd)
            if int(uniq_d.size) >= 2:
                seed_diffs = sd

    if seed_diffs is not None:
        uniq_d = np.unique(seed_diffs)
        # Allocate val seeds across difficulties proportionally (guaranteeing >=1 for each diff with >=2 seeds)
        alloc: Dict[int, int] = {}
        elig_d = [int(dv) for dv in uniq_d.tolist() if int(np.sum(seed_diffs == dv)) >= 2]
        # Even one validation slot can consume the only opening of a
        # difficulty. Protect singletons regardless of holdout size and
        # avoid always choosing the lowest difficulty IDs for small batches.
        if not elig_d:
            return full_tr, empty_val, base_info
        if n_val_s < len(elig_d):
            rng_sp.shuffle(elig_d)
        rem_v = n_val_s
        for dv in elig_d:
            if rem_v > 0:
                alloc[dv] = 1
                rem_v -= 1
        # Distribute remaining slots proportionally to remaining train-eligible capacity
        for dv in sorted(int(x) for x in uniq_d.tolist()):
            alloc.setdefault(dv, 0)
        if rem_v > 0:
            caps = {dv: max(0, int(np.sum(seed_diffs == dv)) - 1 - alloc[dv]) for dv in alloc}
            cap_sum = sum(caps.values())
            if cap_sum > 0:
                fracs = {dv: (rem_v * caps[dv] / float(cap_sum)) for dv in alloc}
                for dv in alloc:
                    add_k = min(caps[dv], int(math.floor(fracs[dv])))
                    alloc[dv] += add_k
                    rem_v -= add_k
                if rem_v > 0:
                    order_d = sorted(alloc.keys(), key=lambda dv: (-(fracs[dv] - math.floor(fracs[dv])), -caps[dv], dv))
                    for dv in order_d:
                        if rem_v <= 0:
                            break
                        if alloc[dv] < int(np.sum(seed_diffs == dv)) - 1:
                            alloc[dv] += 1
                            rem_v -= 1
        val_seeds: set[int] = set()
        for dv in sorted(alloc.keys()):
            k_d = alloc[dv]
            if k_d <= 0:
                continue
            pool_d = uniq_seeds[seed_diffs == dv]
            if seed_pos_flags is not None and k_d >= 2:
                m_pos_d = seed_pos_flags[seed_diffs == dv]
                pos_d = pool_d[m_pos_d]
                neg_d = pool_d[~m_pos_d]
                if int(pos_d.size) > 0 and int(neg_d.size) > 0:
                    k_pos = max(1, min(int(round(k_d * float(pos_d.size) / float(pool_d.size))), int(pos_d.size), k_d - 1))
                    k_pos = max(k_pos, k_d - int(neg_d.size))
                    k_neg = k_d - k_pos
                    val_seeds.update(rng_sp.choice(pos_d, size=k_pos, replace=False).tolist())
                    val_seeds.update(rng_sp.choice(neg_d, size=k_neg, replace=False).tolist())
                    stratified_used = True
                    continue
            val_seeds.update(rng_sp.choice(pool_d, size=min(k_d, int(pool_d.size)), replace=False).tolist())
        # Balance outcomes only within the allocated difficulty slots. Moving
        # a singleton difficulty into validation would remove its entire
        # curriculum contribution from both the actor and critic updates.
        if seed_pos_flags is not None and len(val_seeds) >= 2:
            held = np.isin(uniq_seeds, list(val_seeds))
            held_flags = seed_pos_flags[held]
            if held_flags.all() or not held_flags.any():
                eligible = (~held & (seed_pos_flags != held_flags[0])
                            & np.isin(seed_diffs, seed_diffs[held]))
                if eligible.any():
                    pick = int(rng_sp.choice(np.flatnonzero(eligible)))
                    drop = int(np.flatnonzero(held & (seed_diffs == seed_diffs[pick]))[0])
                    val_seeds.remove(int(uniq_seeds[drop]))
                    val_seeds.add(int(uniq_seeds[pick]))
                    stratified_used = True
        diff_stratified_used = True
    elif seed_pos_flags is not None and n_val_s >= 2:
        pos_seeds = uniq_seeds[seed_pos_flags]
        neg_seeds = uniq_seeds[~seed_pos_flags]
        n_pos = int(pos_seeds.size)
        n_neg = int(neg_seeds.size)
        if n_pos > 0 and n_neg > 0:
            n_val_pos = int(round(n_val_s * (float(n_pos) / float(n_uniq))))
            n_val_pos = max(1, min(n_val_pos, n_pos, n_val_s - 1))
            n_val_pos = max(n_val_pos, n_val_s - n_neg)
            n_val_neg = n_val_s - n_val_pos
            cand_pos = sum(1 for s in cand_val.tolist() if int(s) in pos_seed_set)
            if cand_pos == n_val_pos:
                val_seeds = set(cand_val.tolist())
            else:
                pick_pos = rng_sp.choice(pos_seeds, size=n_val_pos, replace=False)
                pick_neg = rng_sp.choice(neg_seeds, size=n_val_neg, replace=False)
                val_seeds = set(pick_pos.tolist()) | set(pick_neg.tolist())
            stratified_used = True
        else:
            val_seeds = set(cand_val.tolist())
    else:
        val_seeds = set(cand_val.tolist())

    val_mask_np = np.isin(seeds, list(val_seeds))
    tr_np = np.nonzero(~val_mask_np)[0].astype(np.int64, copy=False)
    va_np = np.nonzero(val_mask_np)[0].astype(np.int64, copy=False)
    if int(tr_np.size) < int(min_train_samples) or int(va_np.size) < int(min_val_samples):
        return full_tr, empty_val, base_info

    val_pos_cnt = sum(1 for s in val_seeds if int(s) in pos_seed_set)
    val_neg_cnt = len(val_seeds) - val_pos_cnt
    return tr_np, va_np, {
        "val_n_seeds": int(len(val_seeds)),
        "train_n_seeds": int(n_uniq - len(val_seeds)),
        "val_pos_seeds": int(val_pos_cnt),
        "val_neg_seeds": int(val_neg_cnt),
        "stratified": bool(stratified_used),
        "diff_stratified": bool(diff_stratified_used),
    }


def build_ppo_optimizer_param_groups(
    model: Any,
    *,
    base_lr: float,
    bptt_len: int,
) -> Tuple[List[Dict[str, Any]], List[Any], Dict[str, float]]:
    """Build disjoint AdamW param groups with dedicated regularized critic & BPTT mem_gru LRs."""
    base_lr_f = float(base_lr)
    critic_lr = min(8e-5, max(3e-5, 3.0 * base_lr_f))
    use_mem_group = int(bptt_len) > 1
    mem_gru_lr = (0.5 * base_lr_f) if use_mem_group else base_lr_f

    th = getattr(model, "training_heads", None)
    critic_ids = {id(p) for p in th.parameters() if p.requires_grad} if th is not None else set()
    mg = getattr(model, "mem_gru", None)
    mem_ids = (
        {id(p) for p in mg.parameters() if p.requires_grad and id(p) not in critic_ids}
        if (use_mem_group and mg is not None)
        else set()
    )

    actor_params: List[Any] = []
    mem_params: List[Any] = []
    critic_params: List[Any] = []
    seen_ids: set[int] = set()
    for p in model.parameters():
        if not p.requires_grad:
            continue
        pid = id(p)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        if pid in critic_ids:
            critic_params.append(p)
        elif pid in mem_ids:
            mem_params.append(p)
        else:
            actor_params.append(p)

    param_groups: List[Dict[str, Any]] = []
    if actor_params:
        param_groups.append(
            {"params": actor_params, "lr": base_lr_f, "weight_decay": 1e-4, "name": "actor_backbone"}
        )
    if mem_params:
        param_groups.append(
            {"params": mem_params, "lr": mem_gru_lr, "weight_decay": 1e-4, "name": "mem_gru"}
        )
    if critic_params:
        param_groups.append(
            {"params": critic_params, "lr": critic_lr, "weight_decay": 1e-2, "name": "critic_heads"}
        )
    trainable = actor_params + mem_params + critic_params
    return param_groups, trainable, {
        "actor_lr": base_lr_f,
        "critic_lr": critic_lr,
        "mem_gru_lr": mem_gru_lr,
    }


def resolve_rl_critic_grad_scale(
    bptt_len: int,
    explicit_scale: Optional[float] = None,
) -> float:
    """Resolve critic-to-world-trunk `grad_scale_factor` (Bug #22 fix).

    Under contiguous BPTT chunks (`bptt_len > 1`), same-episode return errors add coherently
    across ~100-170 consecutive decisions per chunk, amplifying 51-bin HL-Gauss critic gradients
    into `world_blocks` & `mem_gru` by 9x-36x over PPO `pg_loss` at `grad_scale=0.1`.
    Scaling to `DEFAULT_RL_CRITIC_GRAD_SCALE_BPTT` (0.015) keeps critic head gradients at 100%
    while restoring balanced PPO-led representation learning in the shared trunk & GRU.
    """
    if explicit_scale is not None:
        return max(0.0, float(explicit_scale))
    return DEFAULT_RL_CRITIC_GRAD_SCALE_BPTT if int(bptt_len) > 1 else DEFAULT_RL_CRITIC_GRAD_SCALE


def clip_ppo_param_group_grads(
    param_groups: Sequence[Mapping[str, Any]],
    *,
    actor_max_norm: float = 1.0,
    critic_max_norm: float = 1.0,
) -> Dict[str, float]:
    """Decoupled per-group gradient clipping isolating exported policy weights from critic heads (Bug #22 fix).

    Joint `clip_grad_norm_(actor + mem + critic, 1.0)` lets large HL-Gauss `training_heads.*`
    gradients (`3.4-8.5` avg, up to `45+` on surprising/win chunks) crush `action_head`,
    `actor_trunk`, and `mem_gru` gradients by 4x-40x on the exact high-surprise steps with the
    strongest PPO learning signal. Clipping policy (`actor_backbone` + `mem_gru`) and
    `critic_heads` independently preserves 100% of clean policy gradients while bounding both.
    """
    import torch

    policy_params: List[Any] = []
    critic_params: List[Any] = []
    for g in param_groups:
        g_name = str(g.get("name", ""))
        g_params = [p for p in g.get("params", ()) if p.requires_grad and p.grad is not None]
        if not g_params:
            continue
        if g_name == "critic_heads":
            critic_params.extend(g_params)
        else:
            policy_params.extend(g_params)

    actor_max = max(1e-6, float(actor_max_norm))
    critic_max = max(1e-6, float(critic_max_norm))
    if policy_params:
        actor_pre = float(torch.nn.utils.clip_grad_norm_(policy_params, actor_max).item())
    else:
        actor_pre = 0.0
    if critic_params:
        critic_pre = float(torch.nn.utils.clip_grad_norm_(critic_params, critic_max).item())
    else:
        critic_pre = 0.0

    actor_scale = min(1.0, actor_max / max(actor_pre, 1e-8)) if math.isfinite(actor_pre) else 0.0
    critic_scale = min(1.0, critic_max / max(critic_pre, 1e-8)) if math.isfinite(critic_pre) else 0.0
    return {
        "actor_grad_norm_pre_clip": actor_pre if math.isfinite(actor_pre) else 0.0,
        "critic_grad_norm_pre_clip": critic_pre if math.isfinite(critic_pre) else 0.0,
        "actor_clip_scale": actor_scale,
        "critic_clip_scale": critic_scale,
    }


def run_oof_cold_start_critic_warmfit(
    model: Any,
    train_idx_t: Any,
    ep_ids_all_np: np.ndarray,
    old_val: Any,
    ret: Any,
    *,
    v_win_min_eff: float,
    v_win_max_eff: float,
    wf: Any,
    wt: Any,
    wm: Any,
    wqr: Any,
    wrel_p: Any,
    mp: Any,
    plan_probs_override_t: Optional[Any],
    world_len_t: Optional[Any],
    l_world_stored: int,
    map_w: int,
    minibatch_size: int,
    dev: Any,
    use_bf16: bool,
    autocast_ctx_fn: Any,
    hl_gauss_loss_fn: Any,
    lr: float = 1e-4,
    weight_decay: float = 1e-2,
    max_steps_per_fold: int = 32,
    rng_seed: int = 42,
    turn_weights_t: Optional[Any] = None,
    complete_row_mask_np: Optional[np.ndarray] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Cold-start 2-fold out-of-fold episode-grouped critic warm-fit for leak-free GAE `old_val`.

    Fold A's `old_val` is predicted ONLY by a regularized critic fit on Fold B (and vice versa).
    When `complete_row_mask_np` is provided (Bug #38 fix), truncated non-terminal scenario rows
    (`done[-1] == False`, whose raw MC `ret` lacks continuation bootstrap) are excluded from the
    OOF fit folds (whenever >=2 complete episodes exist) and predicted via the average of both
    out-of-fold critics (zero leakage, zero unbootstrapped-return bias).
    Restores `model.training_heads` to its exact pre-call parameters and leaves `old_val` outside
    `train_idx_t` (including `val_idx_t`) bitwise untouched.
    """
    import torch

    critic_params = [p for p in model.training_heads.parameters() if p.requires_grad]
    tr_np = train_idx_t.detach().cpu().numpy().astype(np.int64, copy=False)
    if not critic_params or tr_np.size == 0:
        return old_val.clone(), {"mode": "oof_2fold_cold_start", "ran": False, "n_train_episodes": 0}

    tr_eps = np.asarray(ep_ids_all_np, dtype=np.int64)[tr_np]
    uniq_tr_eps = np.unique(tr_eps)
    if int(uniq_tr_eps.size) < 2:
        return old_val.clone(), {
            "mode": "oof_2fold_cold_start",
            "ran": False,
            "n_train_episodes": int(uniq_tr_eps.size),
        }

    # Bug #38 fix: exclude truncated episodes (done[-1]==False) from OOF fit targets when >=2
    # complete episodes exist so raw unbootstrapped 40T scenario returns never bias cold-start V(s).
    tr_trunc_np = np.empty((0,), dtype=np.int64)
    n_complete_eps = int(uniq_tr_eps.size)
    n_truncated_eps = 0
    fit_base_np = tr_np
    fit_base_eps = tr_eps
    if complete_row_mask_np is not None:
        comp_m = np.asarray(complete_row_mask_np, dtype=np.bool_)[tr_np]
        comp_eps = np.unique(tr_eps[comp_m])
        if int(comp_eps.size) >= 2 and bool(np.any(~comp_m)):
            fit_base_np = tr_np[comp_m]
            fit_base_eps = tr_eps[comp_m]
            tr_trunc_np = tr_np[~comp_m]
            n_complete_eps = int(comp_eps.size)
            n_truncated_eps = int(np.unique(tr_eps[~comp_m]).size)

    # Episode-level fold split strictly independent of returns (guarantees zero in-sample leakage!)
    rng_oof = np.random.default_rng(int(rng_seed) + 4219)
    uniq_fit_eps = np.unique(fit_base_eps)
    perm_eps = rng_oof.permutation(uniq_fit_eps)
    fold0_eps = set(perm_eps[0::2].tolist())
    f0_mask = np.isin(fit_base_eps, list(fold0_eps))
    fold0_np = fit_base_np[f0_mask]
    fold1_np = fit_base_np[~f0_mask]
    if fold0_np.size == 0 or fold1_np.size == 0:
        return old_val.clone(), {
            "mode": "oof_2fold_cold_start",
            "ran": False,
            "n_train_episodes": int(uniq_tr_eps.size),
        }

    fold0_t = torch.from_numpy(fold0_np).to(dev)
    fold1_t = torch.from_numpy(fold1_np).to(dev)
    trunc_pred_t = torch.from_numpy(tr_trunc_np).to(dev) if tr_trunc_np.size > 0 else None
    trunc_pred_accum = (
        torch.zeros((int(tr_trunc_np.size),), device=dev, dtype=torch.float32)
        if tr_trunc_np.size > 0
        else None
    )
    orig_th_state = {k: v.detach().cpu().clone() for k, v in model.training_heads.state_dict().items()}
    oof_old_val = old_val.clone()
    total_steps = 0

    try:
        for fit_idx_t, pred_idx_t in ((fold0_t, fold1_t), (fold1_t, fold0_t)):
            model.training_heads.load_state_dict({k: v.to(dev) for k, v in orig_th_state.items()})
            opt_c = torch.optim.AdamW(
                critic_params,
                lr=float(lr),
                weight_decay=float(weight_decay),
                fused=(dev.type == "cuda"),
            )
            model.train()
            warm_batches = build_length_bucketed_minibatches(
                fit_idx_t, world_len_t, l_world_stored, minibatch_size
            )
            steps_fold = 0
            for idx in warm_batches:
                if steps_fold >= int(max_steps_per_fold):
                    break
                opt_c.zero_grad(set_to_none=True)
                l_mb = _resolve_mb_world_len(world_len_t, idx, l_world_stored)
                wrel = _unpack_rel_2bit_varlen_gpu(wrel_p[idx], l_src=l_world_stored, l_trim=l_mb)
                ppo_idx = plan_probs_override_t[idx] if plan_probs_override_t is not None else None
                with torch.no_grad():
                    with autocast_ctx_fn(dev, use_bf16):
                        H_w, mem_n, _ = model.encode_world(
                            wf[idx, :l_mb], wt[idx, :l_mb], wm[idx, :l_mb], wqr[idx, :l_mb],
                            world_rel=wrel, mem_prev=mp[idx], map_w=map_w,
                            plan_probs_override=ppo_idx, use_sdpa=True,
                        )
                        ws_pma = getattr(model, "_last_pma_summary", None)
                cr_out = model.compute_critic_and_aux(
                    H_w.detach().float(), wm[idx, :l_mb], mem_n.detach().float(),
                    grad_scale_factor=0.0, rl_critic_only=True,
                    world_summary=(ws_pma.detach().float() if ws_pma is not None else None),
                )
                v_w_oof = (
                    turn_weights_t[idx] / turn_weights_t[idx].mean().clamp(min=1e-8)
                    if turn_weights_t is not None
                    else None
                )
                v_l = hl_gauss_loss_fn(
                    cr_out["v_win_logits"].float(),
                    ret[idx].clamp(v_win_min_eff, v_win_max_eff),
                    model.training_heads.win_supports,
                    model.training_heads.win_sigma,
                    mask=v_w_oof,
                )
                v_l.backward()
                opt_c.step()
                steps_fold += 1
                total_steps += 1

            model.eval()
            with torch.no_grad():
                n_pred = int(pred_idx_t.shape[0])
                for s in range(0, n_pred, 512):
                    pidx = pred_idx_t[s : s + 512]
                    l_mb = _resolve_mb_world_len(world_len_t, pidx, l_world_stored)
                    wrel = _unpack_rel_2bit_varlen_gpu(wrel_p[pidx], l_src=l_world_stored, l_trim=l_mb)
                    ppo_p = plan_probs_override_t[pidx] if plan_probs_override_t is not None else None
                    H_w, mem_n, _ = model.encode_world(
                        wf[pidx, :l_mb].float(), wt[pidx, :l_mb], wm[pidx, :l_mb], wqr[pidx, :l_mb],
                        world_rel=wrel, mem_prev=mp[pidx].float(), map_w=map_w,
                        plan_probs_override=ppo_p, use_sdpa=True,
                    )
                    oof_old_val[pidx] = model.compute_critic_and_aux(
                        H_w, wm[pidx, :l_mb], mem_n, rl_critic_only=True,
                        world_summary=getattr(model, "_last_pma_summary", None),
                    )["v_win"].float()
                if trunc_pred_t is not None and trunc_pred_accum is not None:
                    n_tp = int(trunc_pred_t.shape[0])
                    for s in range(0, n_tp, 512):
                        pidx = trunc_pred_t[s : s + 512]
                        l_mb = _resolve_mb_world_len(world_len_t, pidx, l_world_stored)
                        wrel = _unpack_rel_2bit_varlen_gpu(wrel_p[pidx], l_src=l_world_stored, l_trim=l_mb)
                        ppo_p = plan_probs_override_t[pidx] if plan_probs_override_t is not None else None
                        H_w, mem_n, _ = model.encode_world(
                            wf[pidx, :l_mb].float(), wt[pidx, :l_mb], wm[pidx, :l_mb], wqr[pidx, :l_mb],
                            world_rel=wrel, mem_prev=mp[pidx].float(), map_w=map_w,
                            plan_probs_override=ppo_p, use_sdpa=True,
                        )
                        trunc_pred_accum[s : s + int(pidx.shape[0])] += 0.5 * model.compute_critic_and_aux(
                            H_w, wm[pidx, :l_mb], mem_n, rl_critic_only=True,
                            world_summary=getattr(model, "_last_pma_summary", None),
                        )["v_win"].float()
        if trunc_pred_t is not None and trunc_pred_accum is not None:
            oof_old_val[trunc_pred_t] = trunc_pred_accum
    finally:
        model.training_heads.load_state_dict({k: v.to(dev) for k, v in orig_th_state.items()})
        model.eval()

    return oof_old_val, {
        "mode": "oof_2fold_cold_start",
        "ran": True,
        "n_train_episodes": int(uniq_tr_eps.size),
        "n_complete_episodes": int(n_complete_eps),
        "n_truncated_episodes": int(n_truncated_eps),
        "fold0_episodes": int(len(fold0_eps)),
        "fold1_episodes": int(uniq_fit_eps.size - len(fold0_eps)),
        "total_steps": int(total_steps),
    }


def critic_sidecar_path(cvfc_path: Union[str, Path]) -> Path:
    """Canonical sibling `.critic.pt` sidecar path for a `.cvfc` checkpoint."""
    return Path(f"{cvfc_path}.critic.pt")


def macro_uniform_eps(data: Mapping[str, Any], sid: Any) -> Optional[Any]:
    """CivFullControlCore applies macro exploration only on research, build and purchase."""
    import torch

    if "behavior_macro_eps" not in data:
        return None  # legacy batches
    raw = np.asarray(data["behavior_macro_eps"], dtype=np.float32)
    if raw.shape != tuple(sid.shape) or not np.all((raw >= 0.) & (raw <= .25)):
        raise ValueError("Invalid behavior_macro_eps")
    if not raw.any():
        return None
    return torch.from_numpy(raw).to(sid.device) * ((sid == 0) | (sid == 1) | (sid == 3))


def compute_behavior_log_probs(
    logits: Any,
    cand_mask: Any,
    chosen_idx: Any,
    behavior_temp: Optional[Any] = None,
    uniform_eps: Optional[Any] = None,
) -> Any:
    """Chosen FP32 log probabilities including any recorded legal-action mixture."""
    import torch

    lg_f = logits.float()
    if behavior_temp is not None:
        t_col = behavior_temp.to(device=lg_f.device, dtype=torch.float32).clamp(min=1e-3).unsqueeze(-1)
        scaled = lg_f / t_col
    else:
        scaled = lg_f
    lp_beh = _behavior_log_distribution(scaled, cand_mask, uniform_eps)
    return lp_beh.gather(1, chosen_idx.unsqueeze(1)).squeeze(1)


def save_critic_sidecar(
    model: Any, path: Union[str, Path], *, cap_risk_head_trained: bool = False,
) -> Path:
    """Atomically save `model.training_heads` state_dict + `V_win` range metadata to `<cvfc>.critic.pt`."""
    import torch

    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    th = model.training_heads
    payload = {
        "format": "civ5_critic_sidecar_v1",
        "cap_risk_head_trained": bool(cap_risk_head_trained),
        "training_heads_state_dict": {k: v.detach().cpu() for k, v in th.state_dict().items()},
        "v_win_min": float(getattr(th, "v_win_min", float(th.win_supports[0].item()))),
        "v_win_max": float(getattr(th, "v_win_max", float(th.win_supports[-1].item()))),
        "hl_bins": int(getattr(th, "hl_bins", int(th.win_supports.numel()))),
    }
    tmp_p = out_p.with_name(f".{out_p.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, str(tmp_p))
        os.replace(str(tmp_p), str(out_p))
    except Exception:
        try:
            if tmp_p.exists():
                tmp_p.unlink()
        except OSError:
            pass
        raise
    return out_p


def load_critic_sidecar(
    model: Any,
    path: Union[str, Path],
    *,
    device: Any = None,
    requested_v_win_min: Optional[float] = None,
    requested_v_win_max: Optional[float] = None,
) -> Dict[str, Any]:
    """Load `model.training_heads` state_dict + `V_win` range metadata from a `.critic.pt` sidecar.

    Supports both versioned `civ5_critic_sidecar_v1` dicts and legacy raw `training_heads` state_dicts
    (backward-compatible with pre-rescaled `[-1.25, +1.25]` critics), while NEVER allowing a
    narrower / legacy sidecar to overwrite an explicit wider configured `[v_win_min, v_win_max]`.
    """
    import torch
    from civ_ai.civ5.models.pure_civformer import V_WIN_MAX as _LEGACY_V_WIN_MAX
    from civ_ai.civ5.models.pure_civformer import V_WIN_MIN as _LEGACY_V_WIN_MIN

    src_p = Path(path)
    map_loc = device if device is not None else "cpu"
    try:
        raw = torch.load(str(src_p), map_location=map_loc, weights_only=True)
    except TypeError:
        raw = torch.load(str(src_p), map_location=map_loc)

    th = model.training_heads
    if isinstance(raw, Mapping) and "training_heads_state_dict" in raw:
        sd = dict(raw["training_heads_state_dict"])
        saved_min = float(raw.get("v_win_min", _LEGACY_V_WIN_MIN))
        saved_max = float(raw.get("v_win_max", _LEGACY_V_WIN_MAX))
        is_legacy_sidecar = False
    elif isinstance(raw, Mapping):
        sd = dict(raw)
        saved_min = float(_LEGACY_V_WIN_MIN)
        saved_max = float(_LEGACY_V_WIN_MAX)
        is_legacy_sidecar = True
    else:
        raise ValueError(f"Unsupported critic sidecar payload in {src_p}: {type(raw).__name__}")

    cur_min = float(getattr(th, "v_win_min", float(th.win_supports[0].item())))
    cur_max = float(getattr(th, "v_win_max", float(th.win_supports[-1].item())))
    eff_min = saved_min
    eff_max = saved_max
    range_preserved = False

    if requested_v_win_min is not None and requested_v_win_max is not None:
        req_min = float(requested_v_win_min)
        req_max = float(requested_v_win_max)
        if req_max > req_min and (
            req_max > saved_max + 1e-6
            or req_min < saved_min - 1e-6
            or (req_max - req_min) > (saved_max - saved_min) + 1e-6
        ):
            eff_min = req_min
            eff_max = req_max
            range_preserved = True
    else:
        cur_is_default_legacy = (
            abs(cur_min - float(_LEGACY_V_WIN_MIN)) <= 1e-6
            and abs(cur_max - float(_LEGACY_V_WIN_MAX)) <= 1e-6
        )
        if (not cur_is_default_legacy) and (
            cur_max > saved_max + 1e-6
            or cur_min < saved_min - 1e-6
            or (cur_max - cur_min) > (saved_max - saved_min) + 1e-6
        ):
            eff_min = cur_min
            eff_max = cur_max
            range_preserved = True

    has_cap_risk_keys = ("cap_risk_20t_head.weight" in sd) and ("cap_risk_20t_head.bias" in sd)
    if range_preserved:
        # Preserve configured wider HL-Gauss supports; do not let legacy buffer overwrite them.
        sd.pop("win_supports", None)
    if hasattr(th, "configure_v_win_range"):
        th.configure_v_win_range(eff_min, eff_max)
    incompat = th.load_state_dict(sd, strict=False)
    if range_preserved and hasattr(th, "configure_v_win_range"):
        th.configure_v_win_range(eff_min, eff_max)
    cap_risk_head_loaded = bool(
        has_cap_risk_keys and not any("cap_risk_20t_head" in k for k in incompat.missing_keys)
    )
    return {
        "loaded": True,
        "path": str(src_p),
        "v_win_min": float(eff_min),
        "v_win_max": float(eff_max),
        "sidecar_v_win_min": float(saved_min),
        "sidecar_v_win_max": float(saved_max),
        "legacy_sidecar": bool(is_legacy_sidecar),
        "range_preserved": bool(range_preserved),
        "cap_risk_head_loaded": cap_risk_head_loaded,
        # Legacy sidecars include random heads even when the auxiliary loss was off.
        "cap_risk_head_trained": cap_risk_head_loaded and raw.get("cap_risk_head_trained") is True,
        "missing_keys": list(incompat.missing_keys),
        "unexpected_keys": list(incompat.unexpected_keys),
    }


def compute_causal_deity_v4_turn_rewards(
    turns: Sequence[int],
    r_tot: float,
    *,
    seat_rows: Optional[Mapping[int, Mapping[str, Any]]] = None,
    summary_csv: Optional[Path] = None,
    seat: int = 0,
) -> Dict[int, float]:
    """Compute strictly causal per-turn rewards summing to `r_tot` with ZERO future outcome leakage.

    For every turn `t < end_turn`, `turn_r[t]` depends ONLY on state observed up to turn `t`
    (never on `r_tot`, terminal victory/defeat, or any turn `t' > t`). In particular,
    `turn_r[turns[0]] == 0.0` for every multi-turn episode. The terminal turn `turns[-1]`
    receives `r_tot - sum(turn_r[:-1])`, preserving exact episode reward conservation while
    letting per-turn GAE/gamma discount terminal credit cleanly.
    """
    uniq_t = sorted({int(t) for t in turns})
    if not uniq_t:
        return {}
    if len(uniq_t) == 1:
        return {uniq_t[0]: float(r_tot)}

    rows_by_t: Dict[int, Mapping[str, Any]] = {}
    if seat_rows is not None:
        rows_by_t = {int(k): v for k, v in seat_rows.items()}
    elif summary_csv is not None and Path(summary_csv).is_file():
        with open(summary_csv, "r", encoding="utf-8", errors="replace") as fp:
            for row in csv.DictReader(fp):
                pid = int(fc_eval._fv(row, "player", "seat", default=-1))
                t_val = int(fc_eval._fv(row, "turn", default=-1))
                if pid == int(seat) and t_val >= 0:
                    rows_by_t[t_val] = row

    def _causal_empire_pot(row: Mapping[str, Any]) -> float:
        cities = fc_eval._fv(row, "cities")
        pop = fc_eval._fv(row, "population", "pop")
        sci = fc_eval._fv(row, "science")
        prod = fc_eval._fv(row, "production", "prod")
        techs = fc_eval._fv(row, "techs")
        workers = fc_eval._fv(row, "workers")
        mil = fc_eval._fv(row, "military_might", "might")
        return float(
            0.025 * min(max(cities, 0.0), 8.0)
            + 0.0020 * min(max(pop, 0.0), 180.0)
            + 0.0015 * min(max(sci, 0.0), 600.0)
            + 0.0010 * min(max(prod, 0.0), 300.0)
            + 0.0080 * min(max(techs, 0.0), 80.0)
            + 0.0100 * min(max(workers, 0.0), 6.0)
            + 0.0008 * min(max(mil, 0.0), 400.0)
        )

    turn_r: Dict[int, float] = {uniq_t[0]: 0.0}
    prev_pot: Optional[float] = _causal_empire_pot(rows_by_t[uniq_t[0]]) if uniq_t[0] in rows_by_t else None
    prev_t = uniq_t[0]
    for t_val in uniq_t[1:-1]:
        r_t = 0.0
        row = rows_by_t.get(t_val)
        if row is not None:
            pot_t = _causal_empire_pot(row)
            if prev_pot is not None:
                r_t += 0.15 * (pot_t - prev_pot)
            prev_pot = pot_t
            alive_t = bool(fc_eval._fv(row, "alive", default=1.0) > 0.5)
            if alive_t and prev_t < 250:
                dt_surv = max(0, min(t_val, 250) - prev_t)
                r_t += (0.30 * 0.006) * float(dt_surv)
            treasury = fc_eval._fv(row, "gold", "treasury", default=1.0)
            gpt = fc_eval._fv(row, "gold_per_turn", "gpt", "net_gpt", default=0.0)
            hap = fc_eval._fv(row, "happiness", default=0.0)
            if treasury <= 0.0 and gpt < 0.0:
                r_t -= 0.0015
            if hap < 0.0:
                r_t -= 0.0009
        turn_r[t_val] = float(r_t)
        prev_t = t_val

    sum_inter = sum(turn_r[t_val] for t_val in uniq_t[:-1])
    turn_r[uniq_t[-1]] = float(r_tot - sum_inter)
    return turn_r


def compute_deity_v4_monotone_episode_reward(g: Mapping[str, Any]) -> float:
    """Strictly monotone survival-first + solvent-empire + victory reward (scaled ~[-0.4, +3.1]).

    Guarantees surviving to T200 ALWAYS beats dying early by >= +0.50 even with messy economy,
    while survival-gated solvency bonuses (+0.24 outer) and higher-ceiling excess bankruptcy
    penalties (-0.21 outer cap at 165T) keep `r(bkr, reward)` strictly negative across
    Prince, King, Emperor, and Deity survivors without ever rewarding early deaths.
    """
    end_t = float(g.get("end_turn", 0) or 0)
    cap_lost = bool(g.get("cap_lost", False))
    surv_end = (not cap_lost) and bool(g.get("term_alive", g.get("alive_end", not cap_lost)))
    alive_50 = bool(g.get("alive_t50", end_t >= 50 and (not cap_lost or end_t > 50)))
    alive_100 = bool(g.get("alive_t100", end_t >= 100 and (not cap_lost or end_t > 100)))
    alive_200 = bool(g.get("alive_t200", end_t >= 200 and (not cap_lost or end_t > 200)))
    snaps = g.get("snapshots") or {}
    s150 = snaps.get("t150") or {}
    if "alive_t150" in g and g.get("alive_t150") is not None:
        alive_150 = bool(g.get("alive_t150"))
    elif s150 and "alive" in s150:
        alive_150 = bool(end_t >= 150 and int(s150.get("turn", end_t) or 0) >= 145 and bool(s150.get("alive", False)))
    else:
        alive_150 = bool(alive_200 or (alive_100 and end_t >= 150 and (not cap_lost or end_t > 150)))

    # 1) Strictly positive survival backbone (max +2.85 for full survival; -1.20 for early death)
    r_surv = 0.006 * min(end_t, 250.0)
    if alive_100:
        r_surv += 0.45
    if alive_200:
        r_surv += 0.55
    if surv_end:
        r_surv += 0.35
    if cap_lost:
        if end_t <= 120:
            r_surv -= 1.20
        elif end_t <= 200:
            r_surv -= 0.70
        else:
            r_surv -= 0.35

    # 2) Positive deterrence / empire / science-snowball / conquest / space milestones
    s50 = snaps.get("t50") or {}
    s100 = snaps.get("t100") or {}
    t50_mil = float(s50.get("military_units", s50.get("mil_units", g.get("t50_mil", 0))) or 0)
    t50_cit = float(s50.get("cities", g.get("t50_cities", 0)) or 0)
    t100_mil = float(s100.get("military_units", s100.get("mil_units", g.get("t100_mil", 0))) or 0)
    t100_wrk = float(s100.get("workers", g.get("t100_workers", 0)) or 0)
    t100_cit = float(s100.get("cities", g.get("t100_cities", 0)) or 0)
    t200_sci = float(g.get("t200_sci", (snaps.get("t200") or {}).get("sci", 0)) or 0)

    r_emp = 0.0
    if end_t >= 50 and alive_50:
        if t50_mil >= 3:
            r_emp += 0.10
        if 5 <= t50_mil <= 7:
            r_emp += 0.15
        if t50_cit >= 3:
            r_emp += 0.10
    if alive_100:
        if t100_mil >= 5:
            r_emp += 0.12
        if t100_mil >= 11:
            r_emp += 0.18
        if t100_wrk >= 3:
            r_emp += 0.12
        if t100_cit >= 4:
            r_emp += 0.15
    if alive_200:
        r_emp += min(1.20, t200_sci / 280.0)

    caps_taken = float(g.get("cities_captured", 0) or 0)
    r_emp += min(0.45, 0.15 * caps_taken)

    apollo_done = g.get("apollo_done_turn") is not None
    ss_parts = float(g.get("ss_parts_picked", g.get("ss_parts_added", 0)) or 0)
    if apollo_done:
        r_emp += 0.30
    r_emp += min(0.90, 0.15 * ss_parts)

    # 3) Strictly BOUNDED quality penalties + survival-gated solvency incentive:
    #    - Early <=T100/<T150 deaths get surv_gate=0 (ZERO solvency bonus, bounded base penalty)
    #      so dead_008 monotonicity (`mean(surv>=T200) >= mean(early<=T100) + 0.50`) is strengthened.
    #    - T150+/T200+ survivors get a positive solvency bonus (`+0.80 * surv_frac * max(0, 1 - bkr/60)`)
    #      AND a survival-gated excess bankruptcy penalty (`-min(0.70, 0.005 * max(0, bkr - 25))`,
    #      saturating only at bkr=165T) so 150T bankruptcy is strictly worse than 70T bankruptcy.
    bkr = float(g.get("bankrupt_turns", 0) or 0)
    unh = float(g.get("unhappy_turns", 0) or 0)
    s200 = snaps.get("t200") or {}
    w_t150 = float(s150.get("wonders", s200.get("wonders", g.get("t200_wonders", 0))) or 0)
    r_pen = (
        -min(0.35, 0.005 * bkr)
        - min(0.25, 0.003 * unh)
        - min(0.20, 0.025 * max(0.0, w_t150 - 2.0))
    )
    surv_gate = 1.0 if alive_200 else (0.5 if alive_150 else 0.0)
    r_solv = 0.0
    if surv_gate > 0.0:
        surv_frac = min(1.0, max(0.0, end_t / 200.0)) * surv_gate
        r_solv = 0.80 * surv_frac * max(0.0, 1.0 - bkr / 60.0)
        r_pen -= min(0.70, 0.005 * max(0.0, bkr - 25.0)) * surv_gate

    # 4) Official Victory (strongest signal!)
    r_win = 0.0
    if bool(g.get("non_time_win", False)):
        r_win = 3.00 + 0.50 * max(0.0, (320.0 - end_t) / 100.0)
    elif bool(g.get("official_win", g.get("won", False))):
        r_win = 1.50

    return float(0.30 * (r_surv + r_emp + r_solv + r_pen + r_win))


def compute_turn_returns_from_game(
    summary_csv: Path,
    events_csv: Path,
    fct1_path: Path,
    *,
    gamma_turn: float = DEFAULT_GAMMA_TURN,
    reward_mode: str = "default",
    include_turn_rewards: bool = False,
) -> Tuple[Dict[int, float], Dict[str, Any]]:
    """Compute per-turn discounted return `G(turn)` for Seat 0 from real unmodified BNW outputs."""
    e_info = fc_eval.parse_events_csv(events_csv, seat=0)
    s_info = fc_eval.parse_summary_csv(summary_csv, seat=0)
    f_info = fc_eval.parse_fct1_space_funnel(fct1_path, seat=0) if fct1_path.is_file() else {}

    seat_rows: Dict[int, Dict[str, str]] = {}
    if summary_csv.is_file():
        with open(summary_csv, "r", encoding="utf-8", errors="replace") as fp:
            for row in csv.DictReader(fp):
                pid = int(fc_eval._fv(row, "player", "seat", default=-1))
                t = int(fc_eval._fv(row, "turn", default=-1))
                if pid == 0 and t >= 0:
                    seat_rows[t] = row

    turns = sorted(seat_rows.keys())
    if not turns:
        return {}, {"won": False, "end_turn": 0, "bankrupt_turns": 0}

    end_turn = turns[-1]
    winner = int(e_info.get("winner", -1))
    vtype = str(e_info.get("victory_type", "NONE"))
    won = bool(e_info.get("official_ended", False) and winner == 0)
    non_time_win = bool(won and vtype not in ("TIME", "NONE", ""))
    term_snap = s_info["snapshots"]["terminal"]
    alive_end = bool(term_snap.get("alive", False))
    vts_rank = int(s_info.get("zero_wonder_vts_rank", 6))

    if reward_mode == "deity_v4_monotone":
        cap_ev = extract_capital_events_from_game(summary_csv, events_csv, seat=0)
        cap_lost = bool(
            len(cap_ev.get("capital_capture_turns", [])) > 0
            or e_info.get("cap_lost", False)
            or (not alive_end)
        )
        snaps = s_info.get("snapshots", {})
        s50 = snaps.get("t50", {})
        s100 = snaps.get("t100", {})
        s150 = snaps.get("t150", {})
        s200 = snaps.get("t200", {})
        alive_50 = bool(end_turn >= 50 and int(s50.get("turn", 0) or 0) >= 45 and bool(s50.get("alive", False)))
        alive_100 = bool(end_turn >= 100 and int(s100.get("turn", 0) or 0) >= 95 and bool(s100.get("alive", False)))
        alive_150 = bool(end_turn >= 150 and int(s150.get("turn", 0) or 0) >= 145 and bool(s150.get("alive", False)))
        alive_200 = bool(end_turn >= 200 and int(s200.get("turn", 0) or 0) >= 195 and bool(s200.get("alive", False)))
        ss_parts = int(f_info.get("ss_parts_picked", f_info.get("ss_parts_added", 0)) or 0)
        if won and str(vtype).upper() == "SPACE":
            ss_parts = max(ss_parts, 6)
        game_dict = {
            "end_turn": end_turn,
            "cap_lost": cap_lost,
            "term_alive": alive_end,
            "alive_t50": alive_50,
            "alive_t100": alive_100,
            "alive_t150": alive_150,
            "alive_t200": alive_200,
            "snapshots": snaps,
            "t200_sci": float(s200.get("sci", 0.0) or 0.0) if alive_200 else 0.0,
            "cities_captured": int(e_info.get("cities_captured", 0) or 0),
            "apollo_done_turn": f_info.get("apollo_done_turn"),
            "ss_parts_picked": ss_parts,
            "bankrupt_turns": int(s_info.get("bankrupt_turns", 0) or 0),
            "unhappy_turns": int(s_info.get("unhappy_turns", 0) or 0),
            "non_time_win": non_time_win,
            "official_win": won,
        }
        r_tot = compute_deity_v4_monotone_episode_reward(game_dict)
        turn_r = compute_causal_deity_v4_turn_rewards(turns, r_tot, seat_rows=seat_rows)
        term_r = float(turn_r[end_turn])

        turn_r_arr = np.array([turn_r[t] for t in turns], dtype=np.float64)
        turn_v_zeros = np.zeros_like(turn_r_arr)
        turn_d_arr = np.zeros((len(turns),), dtype=np.bool_)
        turn_d_arr[-1] = True
        _, ret_arr = compute_turn_gae(
            turn_r_arr,
            turn_v_zeros,
            turn_d_arr,
            turn_ids=turns,
            gamma=float(gamma_turn),
            lam=1.0,
            normalize=False,
        )
        G_by_turn: Dict[int, float] = {
            t: float(max(-2.5, min(3.0, float(ret_arr[idx_t]))))
            for idx_t, t in enumerate(turns)
        }
        meta: Dict[str, Any] = {
            "won": won,
            "non_time_win": non_time_win,
            "vtype": vtype,
            "alive_end": alive_end,
            "end_turn": end_turn,
            "vts_rank": vts_rank,
            "bankrupt_turns": int(s_info.get("bankrupt_turns", 0) or 0),
            "t200_sci": float(s200.get("sci", 0.0) or 0.0) if alive_200 else 0.0,
            "term_r": round(term_r, 4),
            "episode_r_tot": round(r_tot, 6),
            "gamma_turn": float(gamma_turn),
            "g_turn0": round(G_by_turn.get(turns[0], 0.0), 4),
        }
        if include_turn_rewards:
            meta["_turn_rewards"] = turn_r
        return G_by_turn, meta

    # Per-turn potential & shaping rewards (strictly zero-wonder real empire!)
    turn_r: Dict[int, float] = {}
    prev_pot = 0.0
    prev_cities = 1
    prev_wonders = 0.0
    cum_shape = 0.0
    SHAPE_CAP = 0.45  # Shaping can NEVER outweigh a real official victory (+1.0)!

    for idx_t, t in enumerate(turns):
        r = seat_rows[t]
        cities = fc_eval._fv(r, "cities")
        pop = fc_eval._fv(r, "population", "pop")
        sci = fc_eval._fv(r, "science")
        prod = fc_eval._fv(r, "production", "prod")
        techs = fc_eval._fv(r, "techs")
        workers = fc_eval._fv(r, "workers")
        mil = fc_eval._fv(r, "military_might", "might")
        treasury = fc_eval._fv(r, "gold", "treasury")
        gpt = fc_eval._fv(r, "gold_per_turn", "gpt", "net_gpt")
        hap = fc_eval._fv(r, "happiness")
        wonders = fc_eval._fv(r, "wonders")

        if reward_mode == "deity_v3":
            # Decoupled growth potential (cities up to 10 for conquest!) + UNCLAMPED solvency/happiness/anti-wonder discipline
            pot = (
                0.050 * min(cities, 10.0)
                + 0.0045 * min(pop, 200.0)
                + 0.0040 * min(sci / (1.0 + 0.04 * max(0.0, cities - 1.0)), 900.0)
                + 0.0022 * min(prod, 380.0)
                + 0.015 * min(techs, 80.0)
                + 0.020 * min(workers, 8.0)
                + 0.0018 * min(mil, 600.0)
            )
            pot_r = (pot - prev_pot) if idx_t > 0 else 0.0
            prev_pot = pot
            if idx_t > 0 and cities < prev_cities:
                pot_r -= 0.16 * (prev_cities - cities)
            elif idx_t > 0 and cities > prev_cities:
                pot_r += 0.06 * (cities - prev_cities)
            prev_cities = cities
            if cum_shape + pot_r > 0.45:
                pot_r = max(0.0, 0.45 - cum_shape)
            elif cum_shape + pot_r < -0.35:
                pot_r = min(0.0, -0.35 - cum_shape)
            cum_shape += pot_r
            disc_r = 0.0
            if (treasury <= 0.0 and gpt < 0.0) or (gpt <= -5.0 and treasury < 50.0):
                disc_r -= 0.020
            if hap < 0.0:
                disc_r -= 0.020 if hap <= -10.0 else 0.012
            if idx_t > 0 and t <= 160 and wonders > max(1.0, prev_wonders):
                disc_r -= 0.06 * (wonders - max(1.0, prev_wonders))
            prev_wonders = wonders
            turn_r[t] = pot_r + disc_r
            continue

        if reward_mode == "non_time_v2":
            # Strictly zero-wonder high-velocity Science/Pop/Tech/Mil potential for beating King/Emperor/Deity
            pot = (
                0.055 * min(cities, 6.0)
                + 0.0045 * min(pop, 180.0)
                + 0.0040 * min(sci / (1.0 + 0.05 * max(0.0, cities - 1.0)), 800.0)
                + 0.0022 * min(prod, 350.0)
                + 0.015 * min(techs, 80.0)
                + 0.020 * min(workers, 8.0)
                + 0.0018 * min(mil, 600.0)
            )
        else:
            pot = (
                0.055 * min(cities, 6.0)
                + 0.0035 * min(pop, 140.0)
                + 0.0028 * min(sci / (1.0 + 0.05 * max(0.0, cities - 1.0)), 600.0)
                + 0.0018 * min(prod, 300.0)
                + 0.010 * min(techs, 80.0)
                + 0.015 * min(workers, 8.0)
                + 0.0012 * min(mil, 600.0)
            )
        step_r = (pot - prev_pot) if idx_t > 0 else 0.0
        prev_pot = pot

        # Explicit anti-bankruptcy & unhappiness discipline (matches fc_eval.is_bankrupt_turn!)
        if (treasury <= 0.0 and gpt < 0.0) or (gpt <= -5.0 and treasury < 50.0):
            step_r -= 0.032
        elif gpt >= 0.0 and treasury >= 30.0:
            step_r += 0.002
        if hap < 0.0:
            step_r -= 0.008
        # City capture / city loss signal
        if idx_t > 0 and cities < prev_cities:
            step_r -= 0.18 * (prev_cities - cities)
        elif idx_t > 0 and cities > prev_cities:
            step_r += 0.06 * (cities - prev_cities)
        prev_cities = cities

        # Clamp cumulative shaping cleanly (never outweighs official win/loss!)
        if cum_shape + step_r > 0.65:
            step_r = max(0.0, 0.65 - cum_shape)
        elif cum_shape + step_r < -0.75:
            step_r = min(0.0, -0.75 - cum_shape)
        cum_shape += step_r
        turn_r[t] = step_r

    # Add Space funnel milestone credit if Apollo/SS parts were built
    ap_t = f_info.get("apollo_done_turn")
    if ap_t is not None and turns:
        nearest = min(turns, key=lambda x: abs(x - int(ap_t)))
        ap_bonus = (0.25 + 0.20 * max(0.0, (300.0 - float(ap_t)) / 100.0)) if reward_mode in ("non_time_v2", "deity_v3") else 0.15
        turn_r[nearest] = turn_r.get(nearest, 0.0) + ap_bonus
    ss_p = int(f_info.get("ss_parts_picked", 0))
    if ss_p > 0:
        ss_bonus = min(0.45, 0.08 * ss_p) if reward_mode in ("non_time_v2", "deity_v3") else min(0.30, 0.05 * ss_p)
        turn_r[end_turn] = turn_r.get(end_turn, 0.0) + ss_bonus

    if reward_mode == "deity_v3" and turns:
        # One-shot T50 & T100 survival/tempo milestones + profitable conquest credit (Diag-2 / Track 4B)
        snaps = s_info.get("snapshots", {})
        s50 = snaps.get("t50", {})
        if s50 and s50.get("alive", False):
            t50_t = min(turns, key=lambda x: abs(x - 50))
            t50_mil_u = float(s50.get("military_units", s50.get("mil_units", 0.0)) or 0.0)
            t50_cit = float(s50.get("cities", 0.0) or 0.0)
            turn_r[t50_t] = turn_r.get(t50_t, 0.0) + 0.10 * min(1.0, t50_mil_u / 5.0) + 0.06 * min(1.0, t50_cit / 4.0) - (0.10 if t50_mil_u < 3.0 else 0.0)
        s100 = snaps.get("t100", {})
        if s100 and s100.get("alive", False):
            t100_t = min(turns, key=lambda x: abs(x - 100))
            t100_mil_u = float(s100.get("military_units", s100.get("mil_units", 0.0)) or 0.0)
            t100_sci = float(s100.get("sci", 0.0) or 0.0)
            turn_r[t100_t] = turn_r.get(t100_t, 0.0) + 0.12 * min(1.0, t100_mil_u / 11.0) + 0.08 * min(1.0, t100_sci / 80.0)
        n_cap = int(e_info.get("cities_captured", 0) or 0)
        if n_cap > 0:
            turn_r[end_turn] = turn_r.get(end_turn, 0.0) + 0.14 * min(4, n_cap) + (0.05 if int(e_info.get("seat_dows", 0) or 0) > 0 else 0.0)

    # Terminal outcome reward (dominates shaping!)
    if reward_mode == "deity_v3":
        t150_sci_v = float(s_info["snapshots"].get("t150", {}).get("sci", 0.0) or 0.0)
        t200_sci_v = float(s_info["snapshots"].get("t200", {}).get("sci", 0.0) or 0.0)
        bankr_t = float(s_info.get("bankrupt_turns", 0) or 0.0)
        unhap_t = float(s_info.get("unhappy_turns", 0) or 0.0)
        sci_vel = 0.12 * min(1.0, t150_sci_v / 220.0) + 0.18 * min(1.0, t200_sci_v / 450.0)
        disc_term = 0.10 if (bankr_t <= 8.0 and unhap_t <= 15.0) else (-0.25 * min(1.0, bankr_t / 50.0) - 0.20 * min(1.0, unhap_t / 60.0))
        if won and non_time_win:
            term_r = 1.50 + 0.45 * max(0.0, (300.0 - float(end_turn)) / 120.0) + max(0.0, disc_term)
        elif won:
            term_r = ((0.15 + sci_vel) if vts_rank == 1 else -0.25) + disc_term
        elif not alive_end:
            surv_bonus = 0.35 * min(1.0, float(end_turn) / 220.0)
            term_r = -1.15 + surv_bonus - (0.15 if e_info.get("cap_lost") else 0.0) + disc_term
        else:
            rank_bonus = {1: 0.20, 2: -0.10, 3: -0.30, 4: -0.50, 5: -0.65, 6: -0.80}.get(vts_rank, -0.65)
            term_r = rank_bonus + sci_vel + disc_term
    elif reward_mode == "non_time_v2":
        t200_sci_v = float(s_info["snapshots"]["t200"].get("sci", 0.0))
        bankr_t = float(s_info.get("bankrupt_turns", 0))
        sci_vel = 0.25 * min(1.0, t200_sci_v / 450.0)
        solv_term = (0.10 if bankr_t <= 10.0 else -0.25 * min(1.0, bankr_t / 80.0))
        if won and non_time_win:
            # Massive reward for genuine Non-Time Victory + speed bonus + solvency bonus!
            term_r = 1.65 + 0.45 * max(0.0, (330.0 - float(end_turn)) / 150.0) + max(0.0, solv_term)
        elif won:
            # Time Victory: ONLY positive if real zero-wonder VTS #1; penalize Wonder-padded Time wins!
            term_r = ((0.45 + sci_vel) if vts_rank == 1 else (-0.10 + 0.5 * sci_vel)) + solv_term
        elif not alive_end:
            surv_bonus = 0.35 * min(1.0, float(end_turn) / 250.0)
            term_r = -1.10 + surv_bonus + 0.5 * min(0.0, solv_term)
        else:
            rank_bonus = {1: 0.20, 2: -0.10, 3: -0.30, 4: -0.50, 5: -0.65, 6: -0.80}.get(vts_rank, -0.65)
            term_r = rank_bonus + sci_vel + solv_term
    else:
        if won:
            term_r = 1.35 if non_time_win else 1.00
        elif not alive_end:
            # Penalize early death strongly while rewarding longer survival on King/Emperor/Deity
            surv_bonus = 0.25 * min(1.0, float(end_turn) / 250.0)
            term_r = -1.00 + surv_bonus
        else:
            # Survived to game end without winning: rank-graded outcome in [-0.75, +0.15]
            rank_bonus = {1: 0.15, 2: -0.15, 3: -0.35, 4: -0.50, 5: -0.65, 6: -0.75}.get(vts_rank, -0.65)
            term_r = rank_bonus
    turn_r[end_turn] = turn_r.get(end_turn, 0.0) + term_r

    # Discounted return-to-go per turn via rl_methodology_fixes.compute_turn_gae (FP64, lam=1.0)
    turn_r_arr = np.array([turn_r[t] for t in turns], dtype=np.float64)
    turn_v_zeros = np.zeros_like(turn_r_arr)
    turn_d_arr = np.zeros((len(turns),), dtype=np.bool_)
    turn_d_arr[-1] = True
    _, ret_arr = compute_turn_gae(
        turn_r_arr,
        turn_v_zeros,
        turn_d_arr,
        turn_ids=turns,
        gamma=float(gamma_turn),
        lam=1.0,
        normalize=False,
    )
    G_by_turn: Dict[int, float] = {
        t: float(max(-1.25, min(1.25, float(ret_arr[idx_t]))))
        for idx_t, t in enumerate(turns)
    }

    meta = {
        "won": won,
        "non_time_win": non_time_win,
        "vtype": vtype,
        "alive_end": alive_end,
        "end_turn": end_turn,
        "vts_rank": vts_rank,
        "bankrupt_turns": int(s_info.get("bankrupt_turns", 0)),
        "t200_sci": float(s_info["snapshots"]["t200"].get("sci", 0)),
        "term_r": round(term_r, 3),
        "gamma_turn": float(gamma_turn),
        "g_turn0": round(G_by_turn.get(turns[0], 0.0), 4),
    }
    if include_turn_rewards:
        meta["_turn_rewards"] = turn_r
    return G_by_turn, meta


def assign_turn_rewards_to_decisions(
    records: List[Dict[str, Any]],
    turn_rewards: Mapping[int, float],
    *,
    episode_id: int,
    gamma_turn: float = DEFAULT_GAMMA_TURN,
) -> None:
    """Assign exact per-turn rewards ONLY to the first decision of each `(episode_id, turn)`.

    Guarantees `compute_decision_level_turn_gae` bucket sums equal exact `turn_r[t]`, and rolls
    any unobserved turn reward (e.g. terminal turn after last decision) onto the last preceding
    observed decision turn with the elapsed discount so terminal credit is preserved.
    """
    if not records:
        return
    obs_turns = sorted({int(r["turn"]) for r in records})
    assigned_by_turn: Dict[int, float] = {t: 0.0 for t in obs_turns}
    for t_g, r_g in sorted((int(k), float(v)) for k, v in turn_rewards.items()):
        pos = bisect.bisect_right(obs_turns, t_g) - 1
        target_t = obs_turns[max(0, pos)]
        assigned_by_turn[target_t] += r_g * gamma_turn ** max(0, t_g - target_t)

    last_turn = obs_turns[-1]
    seen_turns: set[int] = set()
    ep_i = int(episode_id)
    for rec in records:
        t_i = int(rec["turn"])
        if t_i not in seen_turns:
            rec["turn_reward"] = float(assigned_by_turn.get(t_i, 0.0))
            seen_turns.add(t_i)
        else:
            rec["turn_reward"] = 0.0
        rec["done"] = bool(t_i == last_turn)
        rec["episode_id"] = ep_i


def validate_behavior_old_logp(
    data: Mapping[str, Any],
    *,
    cand_mask: Optional[Any] = None,
) -> Dict[str, Any]:
    """Validate recorded behavior `data['old_logp']` is present, finite, <= 1e-4, and non-degenerate."""
    if "old_logp" not in data:
        raise ValueError("--use-behavior-logp requires 'old_logp' array in the RL batch")
    raw = np.asarray(data["old_logp"], dtype=np.float32).reshape(-1)
    n = int(raw.shape[0])
    if n == 0:
        raise ValueError("--use-behavior-logp received an empty 'old_logp' array")
    if "sub_id" in data and int(np.asarray(data["sub_id"]).reshape(-1).shape[0]) != n:
        raise ValueError(
            f"behavior old_logp length {n} != batch length {int(np.asarray(data['sub_id']).reshape(-1).shape[0])}"
        )
    nonfinite_cnt = int(np.sum(~np.isfinite(raw)))
    if nonfinite_cnt > 0:
        raise ValueError(f"behavior old_logp contains {nonfinite_cnt}/{n} non-finite (NaN/Inf) entries")
    max_val = float(np.max(raw))
    if max_val > 1e-4:
        raise ValueError(f"behavior old_logp contains invalid positive log-prob max={max_val:.6f} (> 1e-4)")

    check_arr = raw
    if cand_mask is not None:
        cm_np = np.asarray(cand_mask, dtype=np.bool_)
        if cm_np.ndim == 2 and cm_np.shape[0] == n:
            multi = cm_np.sum(axis=-1) >= 2
            if bool(np.any(multi)):
                check_arr = raw[multi]
    nonzero_frac = float(np.mean(check_arr < -1e-6))
    if nonzero_frac <= 0.0:
        raise ValueError(
            "Degenerate behavior old_logp: all entries are ~0.0 (unrecorded behavior log-probabilities)"
        )
    return {
        "n": n,
        "min": round(float(np.min(raw)), 6),
        "max": round(max_val, 6),
        "mean": round(float(np.mean(raw)), 6),
        "std": round(float(np.std(raw)), 6),
        "nonzero_frac": round(nonzero_frac, 6),
    }


FCT1_FLAG_VARLEN_WORLD: int = 1
VALID_WORLD_BUCKETS: Tuple[int, ...] = (64, 96, 128, 192)


def _snap_world_bucket(length: int, max_len: int) -> int:
    """Snap a requested world length up to the smallest valid bucket `<= max_len`."""
    req = max(1, int(length))
    cap = max(bm.L_WORLD, int(max_len))
    for b in VALID_WORLD_BUCKETS:
        if b >= req:
            return min(b, cap)
    return min(req, cap)


def _pad_rel_packed_2bit(rel_packed: np.ndarray, l_src: int, l_dst: int) -> np.ndarray:
    """Repack a 2-bit `(l_src, l_src)` relation matrix into a padded `(l_dst, l_dst)` buffer (pad code=3)."""
    p = np.asarray(rel_packed, dtype=np.uint8).reshape(-1)
    if l_src == l_dst:
        return p
    n_src_flat = l_src * l_src
    unpacked = np.empty(p.size * 4, dtype=np.uint8)
    unpacked[0::4] = p & 0x03
    unpacked[1::4] = (p >> 2) & 0x03
    unpacked[2::4] = (p >> 4) & 0x03
    unpacked[3::4] = (p >> 6) & 0x03
    mat_src = unpacked[:n_src_flat].reshape(l_src, l_src)
    mat_dst = np.full((l_dst, l_dst), 3, dtype=np.uint8)
    mat_dst[:l_src, :l_src] = mat_src
    flat_dst = mat_dst.reshape(-1)
    n_dst_bytes = (flat_dst.size + 3) // 4
    pad_rem = n_dst_bytes * 4 - flat_dst.size
    if pad_rem > 0:
        flat_dst = np.concatenate([flat_dst, np.full((pad_rem,), 3, dtype=np.uint8)])
    flat_dst = flat_dst.reshape(n_dst_bytes, 4)
    return (
        (flat_dst[:, 0] & 0x03)
        | ((flat_dst[:, 1] & 0x03) << 2)
        | ((flat_dst[:, 2] & 0x03) << 4)
        | ((flat_dst[:, 3] & 0x03) << 6)
    ).astype(np.uint8)


def _unpack_rel_2bit_varlen_gpu(
    rel_packed: Any,
    l_src: Optional[int] = None,
    l_trim: Optional[int] = None,
) -> Any:
    """Unpack `[B, (L*L+3)//4]` uint8 2-bit relation codes -> `[B, L_out, L_out]` uint8 on device."""
    import torch

    B = int(rel_packed.shape[0])
    n_bytes = int(rel_packed.shape[1])
    if l_src is None:
        l_src = int(round(math.sqrt(n_bytes * 4)))
    p = rel_packed.to(dtype=torch.uint8)
    b0 = p & 0x03
    b1 = (p >> 2) & 0x03
    b2 = (p >> 4) & 0x03
    b3 = (p >> 6) & 0x03
    flat = torch.stack((b0, b1, b2, b3), dim=-1).reshape(B, n_bytes * 4)
    mat = flat[:, : (l_src * l_src)].reshape(B, l_src, l_src)
    if l_trim is not None and l_trim < l_src:
        return mat[:, :l_trim, :l_trim].contiguous()
    return mat


def _resolve_mb_world_len(world_len_t: Optional[Any], idx: Any, l_stored: int) -> int:
    """Compute snapped minibatch world length `L_mb` in `{64, 96, 128, 192}` clamped to `l_stored`."""
    if world_len_t is None or l_stored <= bm.L_WORLD:
        return int(l_stored)
    sub = world_len_t[idx]
    if int(sub.numel()) == 0:
        return min(bm.L_WORLD, int(l_stored))
    return _snap_world_bucket(int(sub.max().item()), int(l_stored))


def build_length_bucketed_minibatches(
    train_idx_t: Any,
    world_len_t: Optional[Any],
    l_world_stored: int,
    minibatch_size: int,
    *,
    cf_group_id: Optional[Any] = None,
    cf_rank_coef: float = 0.0,
) -> List[Any]:
    """Partition `train_idx_t` into homogeneous `{64, 96, 128, 192}` world-length buckets,
    slice into minibatches within each bucket, and shuffle minibatch order every epoch.

    Guarantees every sample in `train_idx_t` is visited exactly once per epoch while
    eliminating 9x quadratic attention waste from mixing `L=64` early-game samples with `L=192`.
    """
    import torch

    n_tr = int(train_idx_t.shape[0])
    mb_sz = max(1, int(minibatch_size))
    if n_tr == 0:
        return []
    dev = train_idx_t.device
    use_cf = (float(cf_rank_coef) > 0.0) and (cf_group_id is not None)
    if world_len_t is None or int(l_world_stored) <= bm.L_WORLD:
        if use_cf:
            perm_local = _grouped_randperm(cf_group_id[train_idx_t])
        else:
            perm_local = torch.randperm(n_tr, device=dev)
        perm = train_idx_t[perm_local]
        return [perm[s : s + mb_sz] for s in range(0, n_tr, mb_sz)]

    wl_sub = world_len_t[train_idx_t].long()
    batches: List[Any] = []
    prev_b = 0
    last_i = len(VALID_WORLD_BUCKETS) - 1
    for i, b in enumerate(VALID_WORLD_BUCKETS):
        if i == 0:
            mask = wl_sub <= b
        elif i == last_i:
            mask = wl_sub > prev_b
        else:
            mask = (wl_sub > prev_b) & (wl_sub <= b)
        prev_b = b
        b_idx = train_idx_t[mask]
        n_b = int(b_idx.shape[0])
        if n_b == 0:
            continue
        if use_cf:
            perm_b = b_idx[_grouped_randperm(cf_group_id[b_idx])]
        else:
            perm_b = b_idx[torch.randperm(n_b, device=dev)]
        for s in range(0, n_b, mb_sz):
            batches.append(perm_b[s : s + mb_sz])

    if len(batches) > 1:
        order = torch.randperm(len(batches)).tolist()
        batches = [batches[j] for j in order]
    return batches


def compute_bptt_chunk_world_buckets(
    bptt_chunks: Mapping[str, Any],
    world_len: Optional[Any],
    l_world_stored: int,
) -> Optional[np.ndarray]:
    """Compute per-chunk snapped world-length bucket in `{64, 96, 128, 192}` from chunk max `world_len`."""
    n_chunks = int(bptt_chunks.get("n_chunks", 0) or 0)
    if world_len is None or int(l_world_stored) <= bm.L_WORLD or n_chunks <= 0:
        return None
    if hasattr(world_len, "detach"):
        wl_np = world_len.detach().cpu().numpy().astype(np.int64, copy=False)
    else:
        wl_np = np.asarray(world_len, dtype=np.int64)
    burn_in = int(bptt_chunks["burn_in"])
    window_len = int(bptt_chunks["window_len"])
    valid_mask = bptt_chunks["valid_mask"]
    anchor_decision_idx = bptt_chunks["anchor_decision_idx"]
    turn_dec_offsets = bptt_chunks["turn_dec_offsets"]
    turn_dec_indices = bptt_chunks["turn_dec_indices"]

    buckets = np.empty((n_chunks,), dtype=np.int64)
    l_cap = int(l_world_stored)
    for c in range(n_chunks):
        max_l = bm.L_WORLD
        for t in range(window_len):
            if not valid_mask[c, t]:
                continue
            if t < burn_in:
                anc = int(anchor_decision_idx[c, t])
                if anc >= 0:
                    lv = int(wl_np[anc])
                    if lv > max_l:
                        max_l = lv
            else:
                os_i = int(turn_dec_offsets[c, t, 0])
                oe_i = int(turn_dec_offsets[c, t, 1])
                if oe_i > os_i:
                    lv = int(wl_np[turn_dec_indices[os_i:oe_i]].max())
                    if lv > max_l:
                        max_l = lv
        buckets[c] = _snap_world_bucket(max_l, l_cap)
    return buckets


def resolve_bptt_bucket_target_scales(
    total_vram_gb: Optional[float],
    bptt_len: int,
    minibatch_size: int = 1024,
) -> Optional[Dict[int, float]]:
    """Return VRAM-safe per-bucket BPTT minibatch decision scale factors.

    Bug #20 fix: on 22 GB L4 GPUs with `bptt_len > 1`, `L=192` BPTT chunks require ~3x the
    attention/hex-bias activation memory of `L=64` and OOM at `minibatch_size=1024`. Scaling
    `L=128 -> 0.75x` and `L=192 -> 0.50x` keeps peak VRAM safely under 18 GiB.
    Bug #230 fix: on 40 GB A100 GPUs (`total_vram_gb < 48.0`) with `bptt_len > 1` and large
    `minibatch_size > 1536` (e.g. `mb=3072`), unscaled `L=192` chunks exceed 39.5 GiB VRAM;
    applying `{128: 0.75, 192: 0.50}` keeps `L=64/96` at full throughput while preventing OOM.
    """
    if int(bptt_len) <= 1 or total_vram_gb is None:
        return None
    if float(total_vram_gb) < 28.0:
        return {128: 0.75, 192: 0.50}
    if float(total_vram_gb) < 48.0 and int(minibatch_size) > 1536:
        return {128: 0.75, 192: 0.50}
    return None


def resolve_vram_checkpoint_config(
    total_vram_gb: Optional[float],
    bptt_len: int,
    minibatch_size: int = 1024,
) -> Dict[str, Any]:
    """Return VRAM-safe activation checkpointing & score_actions chunking config (Bugs #34, #230).

    On 22 GiB L4 GPUs with `bptt_len > 1`, a single late-game 8-turn `L=192` chunk can hold 1,000-1,500
    decisions (unsplittable across minibatches without breaking BPTT). Checkpointing `encode_world` per
    turn-phase and chunking `score_actions` preserves 100% mathematically identical forward logits and
    backward gradients while cutting peak VRAM dramatically.
    Bug #230: on 40 GiB A100 GPUs (`total_vram_gb < 48.0`) with `bptt_len > 1` and `minibatch_size > 1536`,
    checkpoint `encode_world` on `L>=128` (~18% of rows) and chunk `score_actions` on `L>=128` so `L=192`
    never OOMs while `L=64/96` (~82% of rows) run uncheckpointed at full speed.
    """
    if total_vram_gb is not None and float(total_vram_gb) < 28.0:
        return {
            "checkpoint_world": bool(int(bptt_len) > 1),
            # Bug #35: Only checkpoint encode_world on L>=128 (where L^2 attention causes OOM on 22 GiB L4);
            # L=64/96 fit comfortably in VRAM and skipping redundant recompute cuts L4 BPTT wall time ~30-35%.
            "checkpoint_world_min_l": 128,
            "max_score_rows": {64: 512, 96: 512, 128: 384, 192: 256},
        }
    if (
        total_vram_gb is not None
        and float(total_vram_gb) < 48.0
        and int(bptt_len) > 1
        and int(minibatch_size) > 1536
    ):
        # Bug #293: On 40 GiB A100 with bptt_len=8 & mb=3072, unchunked L=96/64 score_actions
        # + uncheckpointed L=96 world_blocks OOMed by 70 MiB on arb1120 Chunk 3/3. Checkpointing
        # L>=96 and chunking score_actions across all buckets (64..192) is 100% mathematically
        # identical (exact forward logits & backward grads) with >10 GiB VRAM headroom.
        return {
            "checkpoint_world": True,
            "checkpoint_world_min_l": 96,
            "max_score_rows": {64: 1536, 96: 1024, 128: 768, 192: 384},
        }
    return {"checkpoint_world": False, "checkpoint_world_min_l": 0, "max_score_rows": {}}


def score_actions_vram_safe(
    model: Any,
    H_w: Any,
    wm: Any,
    wqr: Any,
    af: Any,
    aqr: Any,
    sid: Any,
    cf: Any,
    cv: Any,
    cp: Any,
    cr: Any,
    cm: Any,
    *,
    map_w: int,
    use_sdpa: bool = True,
    max_chunk_rows: int = 0,
    use_checkpoint: bool = True,
) -> Any:
    """Evaluate `model.score_actions` with optional checkpointed row chunking (100% exact logits & grads)."""
    import torch

    n_rows = int(H_w.shape[0])
    cap = int(max_chunk_rows or 0)
    if cap <= 0 or n_rows <= cap:
        return model.score_actions(
            H_w, wm, wqr, af, aqr, sid, cf, cv, cp, cr, cm, map_w=map_w, use_sdpa=use_sdpa,
        )

    use_ckpt = bool(use_checkpoint) and torch.is_grad_enabled()
    outs: List[Any] = []
    for s in range(0, n_rows, cap):
        e = min(n_rows, s + cap)
        if use_ckpt:
            def _score_slice(
                hw_s, wm_s, wqr_s, af_s, aqr_s, sid_s, cf_s, cv_s, cp_s, cr_s, cm_s
            ):
                return model.score_actions(
                    hw_s, wm_s, wqr_s, af_s, aqr_s, sid_s, cf_s, cv_s, cp_s, cr_s, cm_s,
                    map_w=map_w, use_sdpa=use_sdpa,
                )

            lg_s = torch.utils.checkpoint.checkpoint(
                _score_slice,
                H_w[s:e], wm[s:e], wqr[s:e], af[s:e], aqr[s:e], sid[s:e],
                cf[s:e], cv[s:e], cp[s:e], cr[s:e], cm[s:e],
                use_reentrant=False,
            )
        else:
            lg_s = model.score_actions(
                H_w[s:e], wm[s:e], wqr[s:e], af[s:e], aqr[s:e], sid[s:e],
                cf[s:e], cv[s:e], cp[s:e], cr[s:e], cm[s:e],
                map_w=map_w, use_sdpa=use_sdpa,
            )
        outs.append(lg_s)
    return torch.cat(outs, dim=0)


def build_length_bucketed_bptt_minibatches(
    chunk_active_dec_counts: Any,
    chunk_buckets: Optional[np.ndarray],
    minibatch_size: int,
    *,
    bucket_target_scales: Optional[Mapping[int, float]] = None,
) -> List[np.ndarray]:
    """Pack BPTT chunks into minibatches strictly within each world-length bucket and shuffle minibatch order."""
    import torch

    counts = np.asarray(chunk_active_dec_counts, dtype=np.int64).reshape(-1)
    n_chunks = int(counts.shape[0])
    if n_chunks == 0:
        return []
    if chunk_buckets is None:
        chunk_order = torch.randperm(n_chunks).cpu().numpy()
        return pack_recurrent_chunk_minibatches(counts, minibatch_size, order=chunk_order)

    cb = np.asarray(chunk_buckets, dtype=np.int64).reshape(-1)
    if int(cb.shape[0]) != n_chunks:
        raise ValueError(f"chunk_buckets length {cb.shape[0]} != n_chunks {n_chunks}")

    batches: List[np.ndarray] = []
    for b in sorted({int(x) for x in cb.tolist()}):
        cids = np.flatnonzero(cb == b)
        if cids.size == 0:
            continue
        perm = torch.randperm(int(cids.size)).cpu().numpy()
        cids_shuf = cids[perm]
        eff_target = int(minibatch_size)
        if bucket_target_scales:
            scale_b = float(bucket_target_scales.get(int(b), 1.0))
            if scale_b > 0.0 and scale_b < 1.0:
                eff_target = max(64, int(round(eff_target * scale_b)))
        local_batches = pack_recurrent_chunk_minibatches(counts[cids_shuf], eff_target)
        for lb in local_batches:
            batches.append(cids_shuf[lb])

    if len(batches) > 1:
        order = torch.randperm(len(batches)).tolist()
        batches = [batches[j] for j in order]
    return batches


def parse_fct1_with_returns(
    fct1_path: Path,
    G_by_turn: Dict[int, float],
    *,
    seed: int,
    unit_order_keep_prob: float = 0.25,
    micro_keep_prob: float = 0.10,
    rng: np.random.Generator,
    require_outcome: bool = False,
    turn_rewards: Optional[Mapping[int, float]] = None,
    episode_id: Optional[int] = None,
    gamma_turn: float = DEFAULT_GAMMA_TURN,
) -> List[Dict[str, Any]]:
    """Parse Seat-0 decisions from legacy & varlen `.fct1(.gz)` with exact `old_logp` and per-turn return `G_t`."""
    if not G_by_turn:
        return []
    raw = gzip.open(fct1_path, "rb").read() if str(fct1_path).endswith(".gz") else fct1_path.read_bytes()
    mv = memoryview(raw)
    n_bytes = len(mv)
    if n_bytes < bm._HDR.size:
        return []
    magic, ver, dw, dc, fdtype, flags = bm._HDR.unpack_from(mv, 0)
    supported_dw = getattr(bm, "SUPPORTED_D_WORLD_IN", (bm.D_WORLD_IN, 32))
    if magic != bm.FCT1_MAGIC or ver != bm.FCT1_VERSION or int(dw) not in supported_dw or dc != bm.D_CAND_IN:
        return []
    file_d_w = int(dw)
    is_varlen = (int(flags) & FCT1_FLAG_VARLEN_WORLD) != 0
    ptr_sz = 2 if is_varlen else 1
    is_fp16 = fdtype == bm.FCT1_DTYPE_FP16
    f_dt = np.dtype("<f2") if is_fp16 else np.dtype("<f4")
    f_sz = 2 if is_fp16 else 4
    mem_plan_bytes = (bm.D_MEM + bm.N_PLANS) * f_sz
    act_feat_bytes = bm.D_ACT_IN * f_sz

    sorted_turns = sorted(G_by_turn.keys())
    pos = bm._HDR.size
    worlds: Dict[int, Dict[str, Any]] = {}
    records: List[Dict[str, Any]] = []

    outcome_end = None
    while pos + 4 <= n_bytes:
        (ftype,) = bm._FTYPE.unpack_from(mv, pos)
        pos += 4
        if ftype == bm.FCT1_FRAME_WORLD:
            if pos + bm._WMETA.size > n_bytes:
                return []  # Reject the whole episode on an incomplete or unknown frame.
            w_epoch, turn, seat, map_w, map_h, wrap_x, _na, has_mp, l_world_byte = bm._WMETA.unpack_from(mv, pos)
            pos += bm._WMETA.size
            l_w = int(l_world_byte) if (is_varlen and int(l_world_byte) in VALID_WORLD_BUCKETS) else bm.L_WORLD
            hex_qr_bytes = l_w * 4
            rel_packed_bytes = (l_w * l_w + 3) // 4
            world_fixed_tail = l_w + l_w + hex_qr_bytes + rel_packed_bytes
            if pos + world_fixed_tail > n_bytes:
                return []  # Reject the whole episode on an incomplete or unknown frame.
            mask_u8 = np.frombuffer(mv, dtype=np.uint8, count=l_w, offset=pos + l_w)
            n_active = int(np.count_nonzero(mask_u8))
            feat_bytes = n_active * file_d_w * f_sz
            extra = mem_plan_bytes if has_mp != 0 else 0
            if pos + world_fixed_tail + feat_bytes + extra > n_bytes:
                return []  # Reject the whole episode on an incomplete or unknown frame.
            if int(seat) != 0:
                pos += world_fixed_tail + feat_bytes + extra
                continue

            type_id = np.frombuffer(mv, dtype=np.uint8, count=l_w, offset=pos).copy()
            pos += l_w
            mask = (np.frombuffer(mv, dtype=np.uint8, count=l_w, offset=pos) != 0).copy()
            pos += l_w
            hex_qr = np.frombuffer(mv, dtype="<i2", count=l_w * 2, offset=pos).reshape(l_w, 2).copy()
            pos += hex_qr_bytes
            rel_packed = np.frombuffer(mv, dtype=np.uint8, count=rel_packed_bytes, offset=pos).copy()
            pos += rel_packed_bytes
            feat = np.zeros((l_w, file_d_w), dtype=np.float16)
            if n_active > 0:
                av = np.frombuffer(mv, dtype=f_dt, count=n_active * file_d_w, offset=pos)
                feat[mask] = av.astype(np.float16, copy=False).reshape(n_active, file_d_w)
                pos += feat_bytes
            mem_prev = np.zeros((bm.D_MEM,), dtype=np.float16)
            plan_probs: Optional[np.ndarray] = None
            if has_mp != 0:
                # C++ CivFullControlNet.h writes exact `cache.mem_prev_used` + `cache.plan_probs` into world frame!
                mem_prev = np.frombuffer(mv, dtype=f_dt, count=bm.D_MEM, offset=pos).astype(np.float16).copy()
                plan_probs = np.frombuffer(
                    mv, dtype=f_dt, count=bm.N_PLANS, offset=pos + bm.D_MEM * f_sz
                ).astype(np.float16).copy()
                pos += extra
            eff_map_w = int(map_w) if (wrap_x != 0 and map_w > 0) else 0
            w_entry: Dict[str, Any] = {
                "world_len": l_w,
                "world_feat": feat,
                "world_type": type_id,
                "world_mask": mask,
                "world_hex_qr": hex_qr,
                "world_rel_packed": rel_packed,
                "mem_prev": mem_prev,
                "map_w": eff_map_w,
            }
            if plan_probs is not None:
                w_entry["plan_probs"] = plan_probs
            worlds[int(w_epoch)] = w_entry
        elif ftype == bm.FCT1_FRAME_DECISION:
            if pos + bm._DMETA.size + act_feat_bytes > n_bytes:
                return []  # Reject the whole episode on an incomplete or unknown frame.
            (
                turn, seat, sub_id, _is_t, _orig, num_cands, w_epoch,
                act_q, act_r, chosen_idx, _res, log_prob, _ve,
            ) = bm._DMETA.unpack_from(mv, pos)
            pos += bm._DMETA.size
            k = int(num_cands)
            cands_bytes = k * (1 + ptr_sz + 4 + bm.D_CAND_IN * f_sz)
            if pos + act_feat_bytes + cands_bytes > n_bytes:
                return []  # Reject the whole episode on an incomplete or unknown frame.
            if int(seat) != 0 or k < 2 or k > bm.MAX_CANDS or chosen_idx < 0 or chosen_idx >= k:
                pos += act_feat_bytes + cands_bytes
                continue
            # Subsample high-volume micro/no-op subsystems unconditionally (state-only, NEVER action-dependent!)
            # so RESEARCH(0), CITY_PRODUCTION(1), PURCHASE(3), CITY_COMBAT(4), CONQUEST(5), POLICY(6),
            # RELIGION(7), TRADE_ROUTE(8), MIL_OP(10), ESPIONAGE(13), GREAT_PEOPLE(14) get 100% coverage!
            sid_i = int(sub_id)
            if sid_i == 11 and unit_order_keep_prob < 1.0 and rng.random() > unit_order_keep_prob:
                pos += act_feat_bytes + cands_bytes
                continue
            if sid_i in (2, 9, 12) and micro_keep_prob < 1.0 and rng.random() > micro_keep_prob:
                pos += act_feat_bytes + cands_bytes
                continue
            w = worlds.get(int(w_epoch))
            if w is None or not math.isfinite(float(log_prob)):
                pos += act_feat_bytes + cands_bytes
                continue

            act_feat = np.frombuffer(mv, dtype=f_dt, count=bm.D_ACT_IN, offset=pos).astype(np.float16).copy()
            pos += act_feat_bytes
            cv = np.frombuffer(mv, dtype=np.uint8, count=k, offset=pos).copy()
            pos += k
            if is_varlen:
                cp = np.frombuffer(mv, dtype="<i2", count=k, offset=pos).astype(np.int16, copy=True)
                pos += k * 2
            else:
                cp = np.frombuffer(mv, dtype=np.int8, count=k, offset=pos).astype(np.int16, copy=True)
                pos += k
            cr = np.frombuffer(mv, dtype="<i2", count=k * 2, offset=pos).reshape(k, 2).copy()
            pos += k * 4
            cf = np.frombuffer(mv, dtype=f_dt, count=k * bm.D_CAND_IN, offset=pos).astype(np.float16).reshape(k, bm.D_CAND_IN).copy()
            pos += k * bm.D_CAND_IN * f_sz

            g_t = G_by_turn.get(int(turn))
            if g_t is None:
                # Nearest recorded turn
                idx_s = min(len(sorted_turns) - 1, int(np.searchsorted(sorted_turns, int(turn))))
                g_t = G_by_turn[sorted_turns[idx_s]]

            records.append(
                {
                    "w": w,
                    "sub_id": int(sub_id),
                    "turn": int(turn),
                    "seed": int(seed),
                    "act_feat": act_feat,
                    "act_qr": np.array([act_q, act_r], dtype=np.int16),
                    "k": k,
                    "cand_verb": cv,
                    "cand_ptr": cp,
                    "cand_rel_qr": cr,
                    "cand_feat": cf,
                    "chosen_idx": int(chosen_idx),
                    "old_logp": float(log_prob),
                    "ret": float(g_t),
                }
            )
        elif ftype == bm.FCT1_FRAME_OUTCOME:
            pos += bm._OUTCOME.size
            outcome_end = pos
        else:
            return []  # Reject the whole episode on an incomplete or unknown frame.
    if pos != n_bytes or (require_outcome and outcome_end != n_bytes):
        return []
    if turn_rewards is not None and records:
        assign_turn_rewards_to_decisions(
            records,
            turn_rewards,
            gamma_turn=gamma_turn,
            episode_id=(int(episode_id) if episode_id is not None else int(seed)),
        )
    return records


def pack_rl_batch_npz(samples: List[Dict[str, Any]], out_path: Path, max_cands: int = 64) -> Dict[str, Any]:
    N = len(samples)
    K = max(2, min(max_cands, max((s["k"] for s in samples), default=2)))
    l_max = bm.L_WORLD
    d_w_max = bm.D_WORLD_IN
    for s in samples:
        w_s = s["w"]
        wf_s = np.asarray(w_s["world_feat"])
        l_s = int(w_s.get("world_len", int(wf_s.shape[0])))
        if l_s > l_max:
            l_max = l_s
        if wf_s.ndim >= 2 and int(wf_s.shape[1]) > d_w_max:
            d_w_max = int(wf_s.shape[1])
    rel_packed_max_bytes = (l_max * l_max + 3) // 4

    wf = np.zeros((N, l_max, d_w_max), dtype=np.float16)
    wt = np.zeros((N, l_max), dtype=np.uint8)
    wm = np.zeros((N, l_max), dtype=np.bool_)
    wqr = np.full((N, l_max, 2), -1, dtype=np.int16)
    wrel_p = np.zeros((N, rel_packed_max_bytes), dtype=np.uint8)
    world_len = np.empty((N,), dtype=np.int16)
    mp = np.zeros((N, bm.D_MEM), dtype=np.float16)
    af = np.zeros((N, bm.D_ACT_IN), dtype=np.float16)
    aqr = np.zeros((N, 2), dtype=np.int16)
    sid = np.zeros((N,), dtype=np.uint8)
    cf = np.zeros((N, K, bm.D_CAND_IN), dtype=np.float16)
    cv = np.zeros((N, K), dtype=np.uint8)
    cp = np.full((N, K), -1, dtype=np.int16)
    cr = np.zeros((N, K, 2), dtype=np.int16)
    cm = np.zeros((N, K), dtype=np.bool_)
    chosen = np.zeros((N,), dtype=np.int16)
    old_lp = np.zeros((N,), dtype=np.float32)
    ret = np.zeros((N,), dtype=np.float32)
    map_w = np.zeros((N,), dtype=np.int16)
    seeds = np.zeros((N,), dtype=np.int32)
    turns = np.zeros((N,), dtype=np.int16)
    diff_ids = np.zeros((N,), dtype=np.uint8)
    has_cap_risk = any(("cap_risk_20t_label" in s and "cap_risk_20t_valid" in s) for s in samples)
    cap_lbl = np.full((N,), -1.0, dtype=np.float32) if has_cap_risk else None
    cap_val = np.zeros((N,), dtype=np.bool_) if has_cap_risk else None
    has_turn_gae = any(("turn_reward" in s and "done" in s) for s in samples)
    turn_rew = np.zeros((N,), dtype=np.float32) if has_turn_gae else None
    dones_arr = np.zeros((N,), dtype=np.bool_) if has_turn_gae else None
    ep_ids_arr = np.zeros((N,), dtype=np.int64) if has_turn_gae else None
    has_plan_probs = any(("plan_probs" in s or "plan_probs" in s["w"]) for s in samples)
    plan_probs_arr = np.zeros((N, bm.N_PLANS), dtype=np.float16) if has_plan_probs else None
    has_beh_temp = any(("behavior_temp" in s) for s in samples)
    beh_temp_arr = np.ones((N,), dtype=np.float32) if has_beh_temp else None

    sub_counts: Dict[int, int] = {i: 0 for i in range(bm.N_SUBSYSTEMS)}
    rel_pad_cache: Dict[int, np.ndarray] = {}
    for i, s in enumerate(samples):
        w = s["w"]
        l_i = int(w.get("world_len", int(np.asarray(w["world_feat"]).shape[0])))
        d_i = int(np.asarray(w["world_feat"]).shape[1])
        world_len[i] = l_i
        wf[i, :l_i, :d_i] = w["world_feat"]
        wt[i, :l_i] = w["world_type"]
        wm[i, :l_i] = w["world_mask"]
        wqr[i, :l_i] = w["world_hex_qr"]
        if l_i == l_max:
            wrel_p[i] = w["world_rel_packed"]
        else:
            wid = id(w)
            padded_rel = rel_pad_cache.get(wid)
            if padded_rel is None:
                padded_rel = _pad_rel_packed_2bit(w["world_rel_packed"], l_i, l_max)
                rel_pad_cache[wid] = padded_rel
            wrel_p[i] = padded_rel
        mp[i] = w["mem_prev"]
        af[i] = s["act_feat"]
        aqr[i] = s["act_qr"]
        sid[i] = s["sub_id"]
        sub_counts[int(s["sub_id"])] += 1
        k = min(K, int(s["k"]))
        cf[i, :k] = s["cand_feat"][:k]
        cv[i, :k] = s["cand_verb"][:k]
        cp[i, :k] = np.asarray(s["cand_ptr"][:k], dtype=np.int16)
        cr[i, :k] = s["cand_rel_qr"][:k]
        cm[i, :k] = True
        chosen[i] = s["chosen_idx"]
        old_lp[i] = s["old_logp"]
        ret[i] = s["ret"]
        map_w[i] = w["map_w"]
        seeds[i] = s["seed"]
        turns[i] = s["turn"]
        diff_ids[i] = int(s.get("diff_id", 0))
        if cap_lbl is not None and cap_val is not None:
            if "cap_risk_20t_label" in s and "cap_risk_20t_valid" in s:
                cap_lbl[i] = float(s["cap_risk_20t_label"])
                cap_val[i] = bool(s["cap_risk_20t_valid"])
        if turn_rew is not None and dones_arr is not None and ep_ids_arr is not None:
            turn_rew[i] = float(s.get("turn_reward", 0.0))
            dones_arr[i] = bool(s.get("done", False))
            ep_ids_arr[i] = int(s.get("episode_id", int(s.get("diff_id", 0)) * 100_000_000 + int(s["seed"])))
        if plan_probs_arr is not None:
            pp_i = s.get("plan_probs", w.get("plan_probs"))
            if pp_i is not None:
                plan_probs_arr[i] = pp_i
        if beh_temp_arr is not None:
            raw_bt = float(s.get("behavior_temp", 1.0))
            beh_temp_arr[i] = raw_bt if (math.isfinite(raw_bt) and raw_bt > 1e-4) else 1.0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs: Dict[str, Any] = dict(
        world_feat=wf, world_type=wt, world_mask=wm, world_hex_qr=wqr,
        world_rel_packed=wrel_p, world_len=world_len, mem_prev=mp, act_feat=af, act_qr=aqr,
        sub_id=sid, cand_feat=cf, cand_verb=cv, cand_ptr=cp, cand_rel_qr=cr,
        cand_mask=cm, chosen_idx=chosen, old_logp=old_lp, returns=ret,
        map_w=map_w, seed=seeds, turn=turns, diff_id=diff_ids,
    )
    if cap_lbl is not None and cap_val is not None:
        save_kwargs["cap_risk_20t_label"] = cap_lbl
        save_kwargs["cap_risk_20t_valid"] = cap_val
    if turn_rew is not None and dones_arr is not None and ep_ids_arr is not None:
        save_kwargs["turn_reward"] = turn_rew
        save_kwargs["done"] = dones_arr
        save_kwargs["episode_id"] = ep_ids_arr
    if plan_probs_arr is not None:
        save_kwargs["plan_probs"] = plan_probs_arr
    if beh_temp_arr is not None:
        save_kwargs["behavior_temp"] = beh_temp_arr
    if any("behavior_macro_eps" in row for row in samples):
        save_kwargs["behavior_macro_eps"] = np.asarray(
            [row.get("behavior_macro_eps", 0.) for row in samples], dtype=np.float32
        )
    np.savez(out_path, **save_kwargs)
    return {
        "path": str(out_path),
        "n_samples": N,
        "max_k": K,
        "max_world_len": l_max,
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "mean_ret": round(float(ret.mean()) if N > 0 else 0.0, 4),
        "std_ret": round(float(ret.std()) if N > 0 else 0.0, 4),
        "sub_counts": sub_counts,
    }


def _collect_shard_on_vm(
    vm: Dict[str, Any],
    *,
    shard_idx: int,
    jobs: List[Tuple[int, str, str, str, int]],
    turns: int,
    temp: float,
    temp_schedule: Optional[List[float]],
    macro_eps: float,
    ckpt_name: str,
    opp_name: Optional[str],
    binary: str,
    db_path: str,
    lua_root: str,
    local_raw_dir: Path,
) -> None:
    ip = vm["ip"]
    rr = vm["remote_root"]
    runner_py = f"""
import concurrent.futures, gzip, os, shutil, subprocess
from pathlib import Path

jobs = {jobs!r}
out_dir = Path("{rr}/rl_raw")
out_dir.mkdir(parents=True, exist_ok=True)
work_root = Path("/dev/shm/fc_rl_collect_{shard_idx}")
work_root.mkdir(parents=True, exist_ok=True)

lua_root = Path("{lua_root}")
lua_flags = []
for sub in ("1-base", "2-expansion1", "3-expansion2", "4-maps", "5-community-patch"):
    sd = lua_root / sub
    if sd.is_dir():
        lua_flags.extend(["--scripts", str(sd)])

def run_one(job):
    seed, diff, oh, map_name, rep = job
    tag = f"{{diff}}_s{{seed}}_r{{rep}}" if rep >= 0 else f"{{diff}}_s{{seed}}"
    gdir = work_root / tag
    if gdir.exists():
        shutil.rmtree(gdir)
    gdir.mkdir(parents=True, exist_ok=True)
    db = gdir / "equal.db"
    shutil.copyfile("{db_path}", db)
    fct1 = gdir / "g.fct1"
    sum_csv = gdir / "summary.csv"
    ev_csv = gdir / "events.csv"
    wars_csv = gdir / "wars.csv"

    env = {{k: v for k, v in os.environ.items() if not k.startswith("CIV5_")}}
    if os.path.exists("/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"):
        env["LD_PRELOAD"] = "/usr/lib/x86_64-linux-gnu/libmimalloc.so.2"
        env["MIMALLOC_ALLOW_LARGE_OS_PAGES"] = "1"
        env["MIMALLOC_PURGE_DELAY"] = "-1"

    env["CIV5_FC_WEIGHTS"] = "{rr}/weights/{ckpt_name}"
    env["CIV5_FC_FEAT_SCHEMA"] = "2"
    _t_sched = {temp_schedule!r}
    _eff_t = _t_sched[rep % len(_t_sched)] if (_t_sched and rep >= 0) else {temp:.3f}
    env["CIV5_FC_TEMP"] = f"{{_eff_t:.3f}}"
    if {macro_eps:.4f} > 0.0:
        env["CIV5_FC_MACRO_EPS"] = "{macro_eps:.4f}"
    env["CIV5_FC_SEED"] = str(((seed * 2654435761) ^ ((rep + 7) * 0x9E3779B97F4A7C15) ^ (len(diff) * 131)) & 0xFFFFFFFFFFFFFFFF)
    env["CIV5_FC_FCT1_PATH"] = str(fct1)
    env["CIV5_FC_RECORD_SEAT0_ONLY"] = "1"

    if diff == "selfplay":
        env["CIV5_FULL_CONTROL_MASK"] = "63"
        if {opp_name!r}:
            env["CIV5_FC_OPP_WEIGHTS"] = "{rr}/weights/{opp_name or ckpt_name}"
        env["CIV5_NN_MASK"] = "0"
    elif oh != "HANDICAP_PRINCE":
        env["CIV5_FULL_CONTROL_MASK"] = "1"
        env["CIV5_VARIANT_MASK"] = "1"
        env["CIV5_NN_OPPONENT_HANDICAP"] = oh
        env["CIV5_NN_OPPONENT_HANDICAP_PCT"] = "100"
    else:
        env["CIV5_FULL_CONTROL_MASK"] = "1"
        env["CIV5_NN_MASK"] = "0"

    cmd = [
        "{binary}", "--db", str(db), "--text-db", "", "--logs", "",
        *lua_flags, "--map", map_name, "--size", "WORLDSIZE_SMALL",
        "--speed", "GAMESPEED_QUICK", "--handicap", "HANDICAP_PRINCE",
        "--players", "6", "--turns", "{turns}", "--seed", str(seed),
        "--summary", str(sum_csv), "--events", str(ev_csv), "--wars", str(wars_csv),
    ]
    r = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=900)
    if r.returncode != 0 or not fct1.exists() or fct1.stat().st_size < 100 or not sum_csv.exists():
        shutil.rmtree(gdir, ignore_errors=True)
        return f"FAIL:{{tag}}:rc={{r.returncode}}"
    with open(fct1, "rb") as fin, gzip.open(out_dir / f"{{tag}}.fct1.gz", "wb", compresslevel=1) as fout:
        shutil.copyfileobj(fin, fout, length=1024 * 1024)
    shutil.copyfile(sum_csv, out_dir / f"{{tag}}.summary.csv")
    if ev_csv.exists():
        shutil.copyfile(ev_csv, out_dir / f"{{tag}}.events.csv")
    shutil.rmtree(gdir, ignore_errors=True)
    return f"OK:{{tag}}"

with concurrent.futures.ThreadPoolExecutor(max_workers=min(48, max(1, len(jobs)))) as ex:
    res = list(ex.map(run_one, jobs))
ok = sum(1 for x in res if x.startswith("OK:"))
print(f"DONE ok={{ok}}/{{len(jobs)}}")
"""
    t0 = time.monotonic()
    r = subprocess.run([*fleet._ssh_base(ip), f"python3 - <<'PY'\n{runner_py}\nPY"], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Collect shard {shard_idx} ({vm['name']}) failed:\n{r.stderr[-600:]}\n{r.stdout[-600:]}")
    local_raw_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "scp", "-q", "-i", fleet.SSH_KEY,
            "-o", "UserKnownHostsFile=/dev/null", "-o", "StrictHostKeyChecking=no",
            f"guido@{ip}:{rr}/rl_raw/*",
            str(local_raw_dir) + "/",
        ],
        check=True,
    )
    print(f"[bnw-rl] shard {shard_idx} ({vm['name']}, {len(jobs)} games) done in {time.monotonic() - t0:.1f}s ({r.stdout.strip()})", flush=True)


def cap_collection_episodes(
    records: List[Dict[str, Any]], limit: int, rng: np.random.Generator,
) -> List[Dict[str, Any]]:
    """Stop at a whole episode boundary in random order, before packing for GAE."""
    if limit <= 0 or len(records) <= limit:
        return records
    episodes: Dict[int, List[Dict[str, Any]]] = {}
    for row in records:
        episodes.setdefault(int(row["episode_id"]), []).append(row)
    selected: List[Dict[str, Any]] = []
    for key in rng.permutation(list(episodes)):
        episode = episodes[int(key)]
        if len(selected) + len(episode) > limit:
            # Never skip a long game to preferentially fill with short games.
            if not selected:
                raise ValueError(f"--max-samples={limit} cannot fit first episode ({len(episode)} rows)")
            break
        selected.extend(episode)
    return selected


def cmd_collect(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    ckpt = Path(args.checkpoint)
    opp = Path(args.opp_checkpoint) if args.opp_checkpoint else None

    maps = ["Pangaea.lua", "Continents.lua", "Archipelago.lua"]
    all_jobs: List[Tuple[int, str, str, str, int]] = []
    cur_seed = int(args.seed_start)
    group_k = max(1, int(args.group_k))
    for spec in args.mix.split(","):
        spec = spec.strip()
        if not spec:
            continue
        diff, cnt_s = spec.split(":")
        diff = diff.strip().lower()
        cnt = int(cnt_s)
        oh = DIFF_HANDICAP[diff]
        for i in range(cnt):
            for rep in range(group_k):
                all_jobs.append((cur_seed, diff, oh, maps[i % len(maps)], rep if group_k > 1 else -1))
            cur_seed += 1

    if not args.skip_record:
        run_id = (getattr(args, "run_id", "") or "").strip() or os.environ.get("CIV5_LAB_RUN_ID", "").strip() or f"bnwrl_{int(time.time())}_{os.getpid()}"
        off = max(0, min(int(args.fleet_offset), len(fleet.DEFAULT_FLEET) - 1))
        target_vms = list(fleet.DEFAULT_FLEET[off : off + max(1, min(args.vms, len(fleet.DEFAULT_FLEET) - off))])
        started_vms: List[Tuple[str, str]] = list(target_vms)
        try:
            ready_vms: List[Dict[str, Any]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(target_vms)) as ex:
                futs = {
                    ex.submit(
                        fleet._start_and_prepare_vm,
                        name, zone,
                        binary=fleet.DEFAULT_BIN,
                        checkpoint=ckpt,
                        champion=opp,
                        run_id=run_id,
                    ): (name, zone)
                    for name, zone in target_vms
                }
                for fut in concurrent.futures.as_completed(futs):
                    name, zone = futs[fut]
                    try:
                        res = fut.result()
                    except Exception as exc:
                        print(f"[bnw-rl] WARN: {name} ({zone}) prep failed ({exc}); continuing with remaining VMs.", flush=True)
                        res = None
                    if res is not None and res.get("usable"):
                        ready_vms.append(res)
            if not ready_vms:
                raise RuntimeError("No Spot CPU VMs came online!")

            n_v = len(ready_vms)
            sharded: List[List[Tuple[int, str, str, str, int]]] = [[] for _ in range(n_v)]
            for idx, j in enumerate(all_jobs):
                sharded[idx % n_v].append(j)
            temp_sched = [float(x) for x in args.temp_schedule.split(",") if x.strip()] if args.temp_schedule else None
            print(f"[bnw-rl] Collecting {len(all_jobs)} real-BNW games across {n_v} VMs (temp={args.temp}, sched={temp_sched}, reward={args.reward_mode})...", flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_v) as ex:
                futs = [
                    ex.submit(
                        _collect_shard_on_vm,
                        ready_vms[i],
                        shard_idx=i,
                        jobs=sharded[i],
                        turns=args.turns,
                        temp=args.temp,
                        temp_schedule=temp_sched,
                        macro_eps=args.macro_eps,
                        ckpt_name=ckpt.name,
                        opp_name=(opp.name if opp else None),
                        binary=fleet.DEFAULT_BIN,
                        db_path=fleet.DEFAULT_DB,
                        lua_root=fleet.DEFAULT_LUA,
                        local_raw_dir=raw_dir,
                    )
                    for i in range(n_v) if sharded[i]
                ]
                ok_shards = 0
                fail_msgs: List[str] = []
                for fut in concurrent.futures.as_completed(futs):
                    try:
                        fut.result()
                        ok_shards += 1
                    except Exception as exc:
                        print(f"[bnw-rl] WARN: Spot shard preempted/failed ({exc}); continuing with remaining shards.", flush=True)
                        fail_msgs.append(str(exc))
                if ok_shards == 0 or ok_shards < max(1, int(0.60 * len(futs))):
                    raise RuntimeError(f"Too many collect shards failed ({len(fail_msgs)}/{len(futs)}): {fail_msgs[:2]}")
        finally:
            if started_vms:
                print(f"[bnw-rl] Unconditionally stopping {len(started_vms)} Spot CPU VMs...", flush=True)
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(started_vms)) as ex:
                    list(ex.map(lambda nz: fleet._stop_vm(nz[0], nz[1]), started_vms))
                print("[bnw-rl] All Spot CPU VMs STOPPED ($0.00/hr).", flush=True)

    # Parse all collected games into a single on-policy PPO `.npz` batch
    rng = np.random.default_rng(args.seed_start)
    all_recs: List[Dict[str, Any]] = []
    game_metas: List[Dict[str, Any]] = []
    temp_sched_parse = [float(x) for x in args.temp_schedule.split(",") if x.strip()] if args.temp_schedule else None
    seed_re = re.compile(r"([a-z]+)_s(\d+)(?:_r(\d+))?\.fct1\.gz$")
    for f in sorted(raw_dir.glob("*.fct1.gz")):
        m = seed_re.search(f.name)
        if not m:
            continue
        diff, s_num = m.group(1), int(m.group(2))
        rep_num = int(m.group(3)) if m.group(3) is not None else 0
        stem = f.name[:-len(".fct1.gz")]
        sum_csv = raw_dir / f"{stem}.summary.csv"
        ev_csv = raw_dir / f"{stem}.events.csv"
        G_by_turn, meta = compute_turn_returns_from_game(
            sum_csv,
            ev_csv,
            f,
            gamma_turn=args.gamma_turn,
            reward_mode=args.reward_mode,
            include_turn_rewards=True,
        )
        turn_r_map = meta.pop("_turn_rewards", None)
        meta["diff"] = diff
        meta["seed"] = s_num
        meta["rep"] = rep_num
        game_metas.append(meta)
        did = DIFF_TO_ID.get(diff, 0)
        ep_id = (did * 100_000_000 + s_num) * 1000 + rep_num
        recs = parse_fct1_with_returns(
            f, G_by_turn, seed=s_num, require_outcome=True,
            unit_order_keep_prob=args.unit_keep_prob,
            micro_keep_prob=args.micro_keep_prob,
            rng=rng,
            turn_rewards=turn_r_map,
            gamma_turn=args.gamma_turn,
            episode_id=ep_id,
        )
        cap_ev = extract_capital_events_from_game(sum_csv, ev_csv, seat=0)
        rec_turns = [int(r["turn"]) for r in recs]
        cap_lbls, cap_vals = compute_capital_captured_within_20t_labels(
            rec_turns,
            max_observed_turn=int(cap_ev["max_observed_turn"]),
            capital_capture_turns=cap_ev["capital_capture_turns"],
            capital_recapture_turns=cap_ev["capital_recapture_turns"],
            capital_held_by_turn=cap_ev["capital_held_by_turn"],
            horizon=20,
        )
        ep_temp_raw = (
            temp_sched_parse[rep_num % len(temp_sched_parse)]
            if temp_sched_parse
            else float(args.temp)
        )
        ep_temp_val = float(ep_temp_raw) if (math.isfinite(float(ep_temp_raw)) and float(ep_temp_raw) > 1e-4) else 1.0
        for idx_r, rec in enumerate(recs):
            rec["diff_id"] = did
            rec["behavior_temp"] = ep_temp_val
            rec["behavior_macro_eps"] = float(f"{min(.25, max(0., args.macro_eps)):.4f}") if ep_temp_raw > 0 else 0.
            rec["cap_risk_20t_label"] = float(cap_lbls[idx_r])
            rec["cap_risk_20t_valid"] = bool(cap_vals[idx_r])
        all_recs.extend(recs)

    all_recs = cap_collection_episodes(all_recs, args.max_samples, rng)

    batch_npz = out_dir / "real_bnw_rl_batch.npz"
    b_meta = pack_rl_batch_npz(all_recs, batch_npz)
    wins = sum(1 for g in game_metas if g["won"])
    nt_wins = sum(1 for g in game_metas if g["non_time_win"])
    time_wins = sum(1 for g in game_metas if g["won"] and not g["non_time_win"])
    unfinished = sum(1 for g in game_metas if g.get("vtype", "NONE") in ("NONE", ""))
    by_diff: Dict[str, Dict[str, Any]] = {}
    for dname in sorted({g["diff"] for g in game_metas}):
        dg = [g for g in game_metas if g["diff"] == dname]
        # Compute K-rollout CRN same-seed outcome_variance_rate (Guido steering #3)
        by_seed: Dict[int, List[Dict[str, Any]]] = {}
        for g in dg:
            by_seed.setdefault(int(g["seed"]), []).append(g)
        multi = [gs for gs in by_seed.values() if len(gs) >= 2]
        win_var_g = sum(1 for gs in multi if len({bool(x["won"]) for x in gs}) > 1)
        out_var_g = sum(1 for gs in multi if len({(bool(x["won"]), str(x.get("vtype", "NONE"))) for x in gs}) > 1)
        vtype_cnt: Dict[str, int] = {}
        for g in dg:
            vt = str(g.get("vtype", "NONE"))
            if g["won"]:
                vtype_cnt[f"WIN_{vt}"] = vtype_cnt.get(f"WIN_{vt}", 0) + 1
        by_diff[dname] = {
            "n": len(dg),
            "wins": sum(1 for g in dg if g["won"]),
            "nt_wins": sum(1 for g in dg if g["non_time_win"]),
            "time_wins": sum(1 for g in dg if g["won"] and not g["non_time_win"]),
            "unfinished": sum(1 for g in dg if g.get("vtype", "NONE") in ("NONE", "")),
            "win_vtypes": vtype_cnt,
            "n_groups": len(multi),
            "win_variance_rate": round(100.0 * win_var_g / max(1, len(multi)), 1) if multi else 0.0,
            "outcome_variance_rate": round(100.0 * out_var_g / max(1, len(multi)), 1) if multi else 0.0,
            "mean_t200_sci": round(float(np.mean([g["t200_sci"] for g in dg])), 1),
            "mean_bankr_t": round(float(np.mean([g["bankrupt_turns"] for g in dg])), 1),
        }
    collect_run_id, collect_trace_id = _resolve_run_trace_context(getattr(args, "run_id", ""))
    flip_frac = compute_outcome_flip_fraction(
        [(g["diff"], int(g["seed"])) for g in game_metas],
        [(bool(g["won"]), str(g.get("vtype", "NONE"))) for g in game_metas],
    )
    summary = {
        "run_id": collect_run_id,
        "trace_id": collect_trace_id,
        "checkpoint": str(ckpt),
        "mix": args.mix,
        "temp": args.temp,
        "gamma_turn": float(args.gamma_turn),
        "n_games": len(game_metas),
        "wins": wins,
        "non_time_wins": nt_wins,
        "time_wins": time_wins,
        "unfinished_cutoffs": unfinished,
        "fraction_groups_with_outcome_flip": round(flip_frac, 4),
        "mean_t200_sci": round(float(np.mean([g["t200_sci"] for g in game_metas])), 1) if game_metas else 0.0,
        "mean_bankr_t": round(float(np.mean([g["bankrupt_turns"] for g in game_metas])), 1) if game_metas else 0.0,
        "by_diff": by_diff,
        "batch": b_meta,
    }
    (out_dir / "collect_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


class AdaptiveKLController:
    """Adaptive KL penalty controller for `preserve_kl` / `ema_kl` regularization.

    Adjusts coefficient `beta` after each epoch/update:
      - If `measured_kl > factor * target_kl`: `beta = min(kl_max, beta * factor)`
      - If `measured_kl < target_kl / factor`: `beta = max(kl_min, beta / factor)`
      - Otherwise: `beta` stays unchanged.
    """

    def __init__(
        self,
        init_beta: float,
        target_kl: float = 0.02,
        kl_min: float = 0.02,
        kl_max: float = 1.0,
        factor: float = 1.5,
    ) -> None:
        if float(target_kl) <= 0.0:
            raise ValueError(f"target_kl must be > 0, got {target_kl}")
        if float(kl_min) < 0.0 or float(kl_max) < float(kl_min):
            raise ValueError(f"Invalid [kl_min, kl_max] bounds: [{kl_min}, {kl_max}]")
        if float(factor) <= 1.0:
            raise ValueError(f"factor must be > 1.0, got {factor}")
        self.target_kl = float(target_kl)
        self.kl_min = float(kl_min)
        self.kl_max = float(kl_max)
        self.factor = float(factor)
        self.beta = float(max(self.kl_min, min(self.kl_max, float(init_beta))))
        self.history: List[Dict[str, float]] = []

    def update(self, measured_kl: float) -> float:
        """Update `beta` from measured epoch KL and return the updated `beta`."""
        kl = float(measured_kl)
        if not math.isfinite(kl):
            return self.beta
        prev = self.beta
        if kl > self.factor * self.target_kl:
            self.beta = min(self.kl_max, self.beta * self.factor)
        elif kl < self.target_kl / self.factor:
            self.beta = max(self.kl_min, self.beta / self.factor)
        self.history.append({"measured_kl": kl, "prev_beta": prev, "new_beta": self.beta})
        return self.beta


def compute_preserve_kl_control_signal(
    preserve_kl: float,
    max_sub_kl: float,
    *,
    max_sub_kl_scale: float = 0.5,
) -> float:
    """Compute the adaptive-KL feedback signal driving `preserve_kl_ctrl`.

    Uses `max(preserve_kl, 0.5 * max_sub_kl)` instead of batch-wide `mean_ema_kl` so
    `preserve_beta` cannot decay `0.48 -> 0.18` when micro subsystems keep `mean_ema_kl`
    low while `preserve_kl` or a single macro subsystem (`SUB 0/1`) is actively drifting.
    """
    p_kl = float(preserve_kl)
    m_kl = float(max_sub_kl)
    vals: List[float] = []
    if math.isfinite(p_kl):
        vals.append(max(0.0, p_kl))
    if math.isfinite(m_kl):
        vals.append(max(0.0, float(max_sub_kl_scale) * m_kl))
    return max(vals) if vals else 0.0


def _cf_pairwise_chunk_loss(
    lp_safe: Any,
    sc_safe: Any,
    vm: Any,
    gid: Any,
    *,
    tau: float,
    margin_f: float,
    scale_f: float,
) -> Tuple[Any, int]:
    """Compute per-group weighted pairwise Bradley-Terry loss sums on one 1D chunk."""
    import torch
    import torch.nn.functional as F

    same_g = gid.unsqueeze(1) == gid.unsqueeze(0)
    ds = sc_safe.unsqueeze(1) - sc_safe.unsqueeze(0)
    pair_mask = same_g & vm.unsqueeze(1) & vm.unsqueeze(0) & (ds > margin_f)
    if not bool(pair_mask.any().item()):
        return lp_safe.sum() * 0.0, 0

    w = torch.where(pair_mask, torch.sigmoid(ds / tau), torch.zeros_like(ds))
    dlp = (lp_safe.unsqueeze(1) - lp_safe.unsqueeze(0)) * scale_f
    pl = torch.where(pair_mask, F.softplus(-dlp), torch.zeros_like(dlp))

    uniq_g, inv = torch.unique(gid, return_inverse=True)
    n_g = int(uniq_g.shape[0])
    row_w = w.sum(dim=1)
    row_wl = (w * pl).sum(dim=1)
    g_w = torch.zeros((n_g,), dtype=torch.float32, device=lp_safe.device).scatter_add_(0, inv, row_w)
    g_wl = torch.zeros((n_g,), dtype=torch.float32, device=lp_safe.device).scatter_add_(0, inv, row_wl)
    active = g_w > 0.0
    n_active = int(active.sum().item())
    if n_active == 0:
        return lp_safe.sum() * 0.0, 0
    return (g_wl[active] / g_w[active]).sum(), n_active


def compute_cf_ranking_loss(
    log_probs: Any,
    scores: Any,
    group_ids: Optional[Any] = None,
    *,
    valid_mask: Optional[Any] = None,
    temp: float = 0.25,
    margin: float = 0.0,
    scale: float = 1.0,
    max_group_size: int = 256,
) -> Any:
    """Strict-FP32 pairwise Bradley-Terry counterfactual ranking distillation loss.

    Works even when terminal win variance is 0% (e.g., all K Deity branches lose)
    by ranking branches within each `(seed, save_turn)` group using continuous
    outcome scores `s_1..s_K`:
      - Active pairs `(i, j)` share a group, are valid, and satisfy `s_i > s_j + margin`.
      - Pair weight: `w_ij = sigmoid((s_i - s_j) / temp)`.
      - Pairwise loss: `softplus(-scale * (log_pi(a_i|x) - log_pi(a_j|x)))`.
      - Aggregated as per-group weighted mean averaged across active groups.

    Supports either:
      - 2D inputs `(G, K)` (G counterfactual groups of K branches, `group_ids=None`), or
      - 1D inputs `(N,)` with optional integer `group_ids` of shape `(N,)` (all elements
        treated as a single group when `group_ids is None`).

    Guarantees strict FP32 math, masking to valid legal decisions, and exact `0.0`
    loss with exact `0.0` gradient (zero NaN) when `K < 2` or all scores tie.
    """
    import torch
    import torch.nn.functional as F

    tau = float(temp)
    margin_f = float(margin)
    scale_f = float(scale)
    if tau <= 0.0:
        raise ValueError(f"temp must be > 0, got {temp}")
    if margin_f < 0.0:
        raise ValueError(f"margin must be >= 0, got {margin}")
    if scale_f <= 0.0:
        raise ValueError(f"scale must be > 0, got {scale}")

    dev = log_probs.device
    ac_ctx = (
        torch.amp.autocast(device_type=dev.type, enabled=False)
        if dev.type in ("cuda", "cpu")
        else contextlib.nullcontext()
    )
    with ac_ctx:
        lp = log_probs.float()
        sc = scores.to(device=dev, dtype=torch.float32)
        if lp.shape != sc.shape:
            raise ValueError(f"log_probs shape {tuple(lp.shape)} != scores shape {tuple(sc.shape)}")
        if lp.numel() == 0:
            return lp.sum() * 0.0

        if valid_mask is None:
            vm = torch.isfinite(lp) & torch.isfinite(sc)
        else:
            vm_in = valid_mask.to(device=dev, dtype=torch.bool)
            if vm_in.shape != lp.shape:
                raise ValueError(f"valid_mask shape {tuple(vm_in.shape)} != log_probs shape {tuple(lp.shape)}")
            vm = vm_in & torch.isfinite(lp) & torch.isfinite(sc)

        lp_safe = torch.where(vm, lp, torch.zeros_like(lp))
        sc_safe = torch.where(vm, sc, torch.zeros_like(sc))
        zero_loss = lp_safe.sum() * 0.0

        if lp.ndim == 2:
            if lp.shape[1] < 2:
                return zero_loss
            ds = sc_safe.unsqueeze(2) - sc_safe.unsqueeze(1)
            pair_mask = vm.unsqueeze(2) & vm.unsqueeze(1) & (ds > margin_f)
            if not bool(pair_mask.any().item()):
                return zero_loss
            w = torch.where(pair_mask, torch.sigmoid(ds / tau), torch.zeros_like(ds))
            dlp = (lp_safe.unsqueeze(2) - lp_safe.unsqueeze(1)) * scale_f
            pl = torch.where(pair_mask, F.softplus(-dlp), torch.zeros_like(dlp))
            g_w = w.sum(dim=(1, 2))
            g_wl = (w * pl).sum(dim=(1, 2))
            active = g_w > 0.0
            if not bool(active.any().item()):
                return zero_loss
            return (g_wl[active] / g_w[active]).mean()

        if lp.ndim != 1:
            raise ValueError(f"compute_cf_ranking_loss expects 1D or 2D tensors, got {lp.ndim}D")

        n = int(lp.shape[0])
        if n < 2 or int(vm.sum().item()) < 2:
            return zero_loss

        if group_ids is None:
            gid = torch.zeros((n,), dtype=torch.long, device=dev)
        else:
            gid = group_ids.to(device=dev, dtype=torch.long)
            if gid.shape != lp.shape:
                raise ValueError(f"group_ids shape {tuple(gid.shape)} != log_probs shape {tuple(lp.shape)}")

        if n <= 1024:
            loss_sum, n_active = _cf_pairwise_chunk_loss(
                lp_safe, sc_safe, vm, gid, tau=tau, margin_f=margin_f, scale_f=scale_f,
            )
            return (loss_sum / float(n_active)) if n_active > 0 else zero_loss

        # Large-batch path: sort by group_id so identical groups stay contiguous in bounded memory.
        order = torch.argsort(gid)
        gid_s = gid[order]
        lp_s = lp_safe[order]
        sc_s = sc_safe[order]
        vm_s = vm[order]
        uniq_g, counts = torch.unique_consecutive(gid_s, return_counts=True)
        counts_list = counts.tolist()
        total_loss = zero_loss
        total_active = 0
        pos = 0
        chunk_start = 0
        chunk_len = 0
        cap = max(2, int(max_group_size))

        for c in counts_list:
            if c > cap:
                # Flush any accumulated small-group chunk first.
                if chunk_len > 0:
                    ls, na = _cf_pairwise_chunk_loss(
                        lp_s[chunk_start : chunk_start + chunk_len],
                        sc_s[chunk_start : chunk_start + chunk_len],
                        vm_s[chunk_start : chunk_start + chunk_len],
                        gid_s[chunk_start : chunk_start + chunk_len],
                        tau=tau, margin_f=margin_f, scale_f=scale_f,
                    )
                    total_loss = total_loss + ls
                    total_active += na
                    chunk_len = 0
                # Evenly subsample oversized single group to cap memory cleanly.
                sub = torch.linspace(pos, pos + c - 1, steps=cap, device=dev).long()
                ls, na = _cf_pairwise_chunk_loss(
                    lp_s[sub], sc_s[sub], vm_s[sub], gid_s[sub],
                    tau=tau, margin_f=margin_f, scale_f=scale_f,
                )
                total_loss = total_loss + ls
                total_active += na
                pos += c
                chunk_start = pos
                continue

            if chunk_len > 0 and chunk_len + c > 1024:
                ls, na = _cf_pairwise_chunk_loss(
                    lp_s[chunk_start : chunk_start + chunk_len],
                    sc_s[chunk_start : chunk_start + chunk_len],
                    vm_s[chunk_start : chunk_start + chunk_len],
                    gid_s[chunk_start : chunk_start + chunk_len],
                    tau=tau, margin_f=margin_f, scale_f=scale_f,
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
            ls, na = _cf_pairwise_chunk_loss(
                lp_s[chunk_start : chunk_start + chunk_len],
                sc_s[chunk_start : chunk_start + chunk_len],
                vm_s[chunk_start : chunk_start + chunk_len],
                gid_s[chunk_start : chunk_start + chunk_len],
                tau=tau, margin_f=margin_f, scale_f=scale_f,
            )
            total_loss = total_loss + ls
            total_active += na

        return (total_loss / float(total_active)) if total_active > 0 else zero_loss


def _grouped_randperm(group_ids: Any) -> Any:
    """Randomly permute counterfactual groups while keeping each group contiguous."""
    import torch

    n = int(group_ids.shape[0])
    if n <= 1:
        return torch.arange(n, device=group_ids.device, dtype=torch.long)
    uniq, inv = torch.unique(group_ids, return_inverse=True)
    g_perm = torch.randperm(int(uniq.shape[0]), device=group_ids.device)
    r_perm = torch.randperm(n, device=group_ids.device)
    shuffled_keys = g_perm[inv[r_perm]]
    order = torch.argsort(shuffled_keys, stable=True)
    return r_perm[order]


def sort_val_indices_by_cf_group(val_idx: Any, cf_group_id: Optional[Any]) -> Any:
    """Deterministically group validation indices by `cf_group_id` so CRN siblings share minibatches.

    Without grouping, raw episode-contiguous `.npz` slicing places ~1,400-2,000 rows from one
    episode in each 1024-row val minibatch, causing >95% of val minibatches to return `0.0`.
    Supports both PyTorch tensors and NumPy arrays.
    """
    if cf_group_id is None:
        return val_idx
    if hasattr(val_idx, "device"):
        import torch

        if int(val_idx.shape[0]) <= 1:
            return val_idx
        order = torch.argsort(cf_group_id[val_idx], stable=True)
        return val_idx[order]
    vi_np = np.asarray(val_idx, dtype=np.int64)
    if vi_np.shape[0] <= 1:
        return vi_np
    g_np = np.asarray(cf_group_id)
    order_np = np.argsort(g_np[vi_np], kind="stable")
    return vi_np[order_np]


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

SUB_CITY_PRODUCTION_ID: int = 1
SUB_DIPLOMACY_PROACTIVE_ID: int = 12
DEFAULT_DUAL_ANCHOR_SUB12_COEF: float = 0.40
DEFAULT_DUAL_ANCHOR_SUB1_PEACE_COEF: float = 0.20
# Peaceful-state KL anchor subsystems:
# SUB 1=CITY_PRODUCTION, 3=CITY_PURCHASE, 8=TRADE_ROUTE, 11=UNIT_ORDER, 12=DIPLOMACY_PROACTIVE
PEACE_KL_ANCHOR_SUBSYSTEMS: Tuple[int, ...] = (1, 3, 8, 11, SUB_DIPLOMACY_PROACTIVE_ID)


def build_peace_kl_anchor_mask(n_subsystems: int = 15) -> np.ndarray:
    """Return boolean mask `[n_subsystems]` of subsystems locked under `--threat-kl-peace-mult`."""
    n_sub = int(n_subsystems)
    mask = np.zeros((n_sub,), dtype=np.bool_)
    for sid_i in PEACE_KL_ANCHOR_SUBSYSTEMS:
        if 0 <= int(sid_i) < n_sub:
            mask[int(sid_i)] = True
    return mask


def compute_ema_kl_row_weights(
    sub_ids: Any,
    *,
    n_subsystems: int = 15,
    sub_kl_balance: bool = False,
    sub_kl_mult: Optional[Any] = None,
    sub12_kl_mult: float = 1.0,
    threat_kl_peace_mult: float = 1.0,
    threat_kl_threat_mult: float = 1.0,
    p_threat: Optional[Any] = None,
    peace_anchor_mask: Optional[Any] = None,
) -> Any:
    """Compute per-row reference-KL weights for `ema_kl_row`.

    Combines (in order):
      1. Optional adaptive per-subsystem KL multiplier (`sub_kl_balance` + `sub_kl_mult`).
      2. Optional static `SUB 12` (`SUB_DIPLOMACY_PROACTIVE`) KL lock (`sub12_kl_mult`).
      3. State-conditional peaceful/threatened anchor (`threat_kl_peace_mult` on
         `PEACE_KL_ANCHOR_SUBSYSTEMS`, including `SUB 12`, blended with `threat_kl_threat_mult`
         by detached `p_threat`).

    Supports both PyTorch tensors (zero CPU-GPU syncs) and NumPy arrays identically.
    """
    s12_m = max(0.0, float(sub12_kl_mult))
    peace_m = float(threat_kl_peace_mult)
    threat_m = float(threat_kl_threat_mult)
    threat_active = (peace_m != 1.0) or (threat_m != 1.0)

    if hasattr(sub_ids, "device") and not isinstance(sub_ids, np.ndarray):
        import torch  # local import keeps module importable without torch

        sid_l = sub_ids.long().clamp(0, int(n_subsystems) - 1)
        w = torch.ones(sid_l.shape, dtype=torch.float32, device=sid_l.device)
        if sub_kl_balance and sub_kl_mult is not None:
            w = w * sub_kl_mult[sid_l]
        if threat_active and p_threat is not None:
            mask_t = (
                torch.from_numpy(build_peace_kl_anchor_mask(n_subsystems)).to(device=sid_l.device)
                if peace_anchor_mask is None
                else peace_anchor_mask
            )
            is_peace = mask_t[sid_l]
            is_s12 = sid_l == SUB_DIPLOMACY_PROACTIVE_ID
            p_mult = torch.where(is_peace, torch.full_like(p_threat, peace_m), torch.ones_like(p_threat))
            t_mult = torch.full_like(p_threat, threat_m)
            if s12_m > 1.0:
                # Use max(s12_m, peace_m) on SUB 12 instead of multiplying to s12_m * peace_m (e.g. 16x)!
                p_s12 = max(s12_m, peace_m)
                t_s12 = max(s12_m, threat_m)
                p_mult = torch.where(
                    is_s12 & is_peace,
                    torch.full_like(p_threat, p_s12),
                    torch.where(is_s12, torch.full_like(p_threat, s12_m), p_mult),
                )
                t_mult = torch.where(is_s12, torch.full_like(p_threat, t_s12), t_mult)
            elif s12_m != 1.0:
                w = w * torch.where(is_s12, torch.full_like(w, s12_m), torch.ones_like(w))
            w = w * (p_mult * (1.0 - p_threat) + t_mult * p_threat)
        elif s12_m != 1.0:
            w = w * torch.where(
                sid_l == SUB_DIPLOMACY_PROACTIVE_ID,
                torch.full_like(w, s12_m),
                torch.ones_like(w),
            )
        return w

    sid_np = np.clip(np.asarray(sub_ids, dtype=np.int64), 0, int(n_subsystems) - 1)
    w_np = np.ones(sid_np.shape, dtype=np.float32)
    if sub_kl_balance and sub_kl_mult is not None:
        mult_np = np.asarray(sub_kl_mult, dtype=np.float32)
        w_np = w_np * mult_np[sid_np]
    if threat_active and p_threat is not None:
        mask_np = (
            build_peace_kl_anchor_mask(n_subsystems)
            if peace_anchor_mask is None
            else np.asarray(peace_anchor_mask, dtype=np.bool_)
        )
        p_thr_np = np.asarray(p_threat, dtype=np.float32)
        is_peace_np = mask_np[sid_np]
        is_s12_np = sid_np == SUB_DIPLOMACY_PROACTIVE_ID
        p_mult_np = np.where(is_peace_np, np.float32(peace_m), np.float32(1.0))
        t_mult_np = np.full_like(p_thr_np, np.float32(threat_m))
        if s12_m > 1.0:
            p_s12_np = np.float32(max(s12_m, peace_m))
            t_s12_np = np.float32(max(s12_m, threat_m))
            p_mult_np = np.where(
                is_s12_np & is_peace_np,
                p_s12_np,
                np.where(is_s12_np, np.float32(s12_m), p_mult_np),
            )
            t_mult_np = np.where(is_s12_np, t_s12_np, t_mult_np)
        elif s12_m != 1.0:
            w_np = w_np * np.where(is_s12_np, np.float32(s12_m), np.float32(1.0))
        w_np = w_np * (p_mult_np * (np.float32(1.0) - p_thr_np) + t_mult_np * p_thr_np)
    elif s12_m != 1.0:
        w_np = w_np * np.where(sid_np == SUB_DIPLOMACY_PROACTIVE_ID, np.float32(s12_m), np.float32(1.0))
    return w_np


def compute_dual_anchor_frozen_row_weights(
    sub_ids: Any,
    *,
    n_subsystems: int = 15,
    sub12_coef: float = DEFAULT_DUAL_ANCHOR_SUB12_COEF,
    sub1_peace_coef: float = DEFAULT_DUAL_ANCHOR_SUB1_PEACE_COEF,
    p_threat: Optional[Any] = None,
) -> Any:
    """Compute per-row frozen-Arm-D KL weights for `--anchor-mode dual_anchor`.

    Strictly non-zero ONLY on:
      - `SUB 12` (`SUB_DIPLOMACY_PROACTIVE`): unconditional weight `sub12_coef`
      - `SUB 1` (`SUB_CITY_PRODUCTION`): peace-gated weight `sub1_peace_coef * (1.0 - p_threat)`
    All other subsystems receive exact `0.0` so updates compound freely via `pi_{k-1}`.

    Supports both PyTorch tensors (zero CPU-GPU syncs, detached `p_threat`) and NumPy arrays.
    """
    s12_c = max(0.0, float(sub12_coef))
    s1_c = max(0.0, float(sub1_peace_coef))

    if hasattr(sub_ids, "device") and not isinstance(sub_ids, np.ndarray):
        import torch  # local import keeps module importable without torch

        sid_l = sub_ids.long().clamp(0, int(n_subsystems) - 1)
        w = torch.zeros(sid_l.shape, dtype=torch.float32, device=sid_l.device)
        if s12_c > 0.0:
            w = torch.where(
                sid_l == SUB_DIPLOMACY_PROACTIVE_ID,
                torch.full_like(w, s12_c),
                w,
            )
        if s1_c > 0.0:
            if p_threat is not None:
                peace_gate = 1.0 - p_threat.detach().float().clamp(0.0, 1.0)
                s1_w = peace_gate * s1_c
            else:
                s1_w = torch.full_like(w, s1_c)
            w = torch.where(sid_l == SUB_CITY_PRODUCTION_ID, s1_w, w)
        return w

    sid_np = np.clip(np.asarray(sub_ids, dtype=np.int64), 0, int(n_subsystems) - 1)
    w_np = np.zeros(sid_np.shape, dtype=np.float32)
    if s12_c > 0.0:
        w_np = np.where(sid_np == SUB_DIPLOMACY_PROACTIVE_ID, np.float32(s12_c), w_np)
    if s1_c > 0.0:
        if p_threat is not None:
            p_thr_np = np.clip(np.asarray(p_threat, dtype=np.float32), np.float32(0.0), np.float32(1.0))
            s1_w_np = (np.float32(1.0) - p_thr_np) * np.float32(s1_c)
        else:
            s1_w_np = np.full(sid_np.shape, np.float32(s1_c), dtype=np.float32)
        w_np = np.where(sid_np == SUB_CITY_PRODUCTION_ID, s1_w_np, w_np)
    return w_np


def resolve_safe_p_threat(
    sub_ids: Any,
    *,
    cand_feat: Optional[Any] = None,
    cand_mask: Optional[Any] = None,
    world_feat: Optional[Any] = None,
    cap_risk_logit: Optional[Any] = None,
    cap_risk_label: Optional[Any] = None,
    cap_risk_valid: Optional[Any] = None,
    cap_risk_head_trained: bool = False,
) -> Any:
    """Compute leak-free, warmup-safe `p_threat` in `[0, 1]` for `dual_anchor` & `--threat-kl-peace-mult`.

    - When `cap_risk_head_trained=True` (either certified by a `.critic.pt` sidecar on Epoch 1
      or updated on valid labels in an accepted epoch), uses `sigmoid(cap_risk_logit)`
      blended 50/50 with valid ground-truth `cap_risk_20t_label`.
    - When `cap_risk_head_trained=False`, NEVER uses randomly initialized `sigmoid(0) ~ 0.50`
      logits; instead uses ground-truth `cap_risk_20t_label` (where valid) combined with
      `cand_feat[:, :, 15]` (`threatFlag` strictly on `SUB 1`, clamped `[0, 1]`).
    - Always incorporates causal `world_feat[:, 0, 15]` (`EF_AT_WAR_COUNT > 0.05`) via
      `maximum(..., war_thr)` so active war turns on `SUB 11/3/8` NEVER get `p_threat == 0.0`,
      while peaceful Prince rows (`EF_AT_WAR_COUNT == 0, threatFlag == 0, cap_risk_label == 0`)
      still get exact `p_threat == 0.0`.

    Supports both PyTorch tensors (zero CPU-GPU syncs, detached logits) and NumPy arrays.
    """
    if hasattr(sub_ids, "device") and not isinstance(sub_ids, np.ndarray):
        import torch

        sid_l = sub_ids.long()
        dev = sid_l.device
        n_rows = int(sid_l.shape[0])
        sub1_thr = torch.zeros((n_rows,), dtype=torch.float32, device=dev)
        if cand_feat is not None and int(cand_feat.shape[-1]) > 15:
            if cand_feat.ndim == 3:
                f15 = torch.nan_to_num(cand_feat[:, :, 15].float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
                if cand_mask is not None:
                    f15 = torch.where(cand_mask.bool(), f15, torch.zeros_like(f15))
                raw_thr = f15.amax(dim=-1)
            else:
                raw_thr = torch.nan_to_num(cand_feat[:, 15].float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
            sub1_thr = torch.where(sid_l == SUB_CITY_PRODUCTION_ID, raw_thr, sub1_thr)

        war_thr = torch.zeros((n_rows,), dtype=torch.float32, device=dev)
        if world_feat is not None and int(world_feat.shape[-1]) > _EMP_EF_AT_WAR_COUNT:
            if world_feat.ndim == 3:
                w_war = torch.nan_to_num(
                    world_feat[:, 0, _EMP_EF_AT_WAR_COUNT].detach().float(), nan=0.0, posinf=1.0, neginf=0.0
                )
            else:
                w_war = torch.nan_to_num(
                    world_feat[:, _EMP_EF_AT_WAR_COUNT].detach().float(), nan=0.0, posinf=1.0, neginf=0.0
                )
            war_thr = torch.where(
                w_war > 0.05,
                (w_war * 2.0).clamp(min=0.5, max=1.0),
                torch.zeros_like(w_war),
            )

        has_lbl = (cap_risk_label is not None) and (cap_risk_valid is not None)
        if has_lbl:
            lbl_f = torch.nan_to_num(cap_risk_label.detach().float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
            v_m = cap_risk_valid.detach().bool() & torch.isfinite(cap_risk_label.detach().float())
        else:
            lbl_f = None
            v_m = None

        if cap_risk_head_trained and cap_risk_logit is not None:
            p_pred = torch.sigmoid(cap_risk_logit.detach().float()).clamp(0.0, 1.0)
            if has_lbl and lbl_f is not None and v_m is not None:
                p_out = torch.where(v_m, 0.5 * p_pred + 0.5 * lbl_f, p_pred)
            else:
                p_out = p_pred
            return torch.maximum(p_out, war_thr)

        causal_thr = torch.maximum(sub1_thr, war_thr)
        if has_lbl and lbl_f is not None and v_m is not None:
            return torch.where(v_m, torch.maximum(lbl_f, causal_thr), causal_thr)
        return causal_thr

    sid_np = np.asarray(sub_ids, dtype=np.int64)
    n_rows_np = int(sid_np.shape[0])
    sub1_thr_np = np.zeros((n_rows_np,), dtype=np.float32)
    if cand_feat is not None:
        cf_np = np.asarray(cand_feat, dtype=np.float32)
        if cf_np.shape[-1] > 15:
            if cf_np.ndim == 3:
                f15_np = np.clip(np.nan_to_num(cf_np[:, :, 15], nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
                if cand_mask is not None:
                    cm_np = np.asarray(cand_mask, dtype=np.bool_)
                    f15_np = np.where(cm_np, f15_np, np.float32(0.0))
                raw_thr_np = f15_np.max(axis=-1)
            else:
                raw_thr_np = np.clip(np.nan_to_num(cf_np[:, 15], nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
            sub1_thr_np = np.where(sid_np == SUB_CITY_PRODUCTION_ID, raw_thr_np, sub1_thr_np).astype(np.float32, copy=False)

    war_thr_np = np.zeros((n_rows_np,), dtype=np.float32)
    if world_feat is not None:
        wf_np = np.asarray(world_feat, dtype=np.float32)
        if wf_np.shape[-1] > _EMP_EF_AT_WAR_COUNT:
            w_war_raw = wf_np[:, 0, _EMP_EF_AT_WAR_COUNT] if wf_np.ndim == 3 else wf_np[:, _EMP_EF_AT_WAR_COUNT]
            w_war_np = np.nan_to_num(w_war_raw, nan=0.0, posinf=1.0, neginf=0.0)
            war_thr_np = np.where(
                w_war_np > np.float32(0.05),
                np.clip(w_war_np * np.float32(2.0), np.float32(0.5), np.float32(1.0)),
                np.float32(0.0),
            ).astype(np.float32, copy=False)

    has_lbl_np = (cap_risk_label is not None) and (cap_risk_valid is not None)
    if has_lbl_np:
        lbl_raw = np.asarray(cap_risk_label, dtype=np.float32)
        v_m_np = np.asarray(cap_risk_valid, dtype=np.bool_) & np.isfinite(lbl_raw)
        lbl_np = np.clip(np.nan_to_num(lbl_raw, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    else:
        lbl_np = None
        v_m_np = None

    if cap_risk_head_trained and cap_risk_logit is not None:
        lg_np = np.asarray(cap_risk_logit, dtype=np.float64)
        p_pred_np = (1.0 / (1.0 + np.exp(-np.clip(lg_np, -40.0, 40.0)))).astype(np.float32)
        if has_lbl_np and lbl_np is not None and v_m_np is not None:
            p_out_np = np.where(v_m_np, np.float32(0.5) * p_pred_np + np.float32(0.5) * lbl_np, p_pred_np).astype(np.float32, copy=False)
        else:
            p_out_np = p_pred_np
        return np.maximum(p_out_np, war_thr_np).astype(np.float32, copy=False)

    causal_thr_np = np.maximum(sub1_thr_np, war_thr_np).astype(np.float32, copy=False)
    if has_lbl_np and lbl_np is not None and v_m_np is not None:
        return np.where(v_m_np, np.maximum(lbl_np, causal_thr_np), causal_thr_np).astype(np.float32, copy=False)
    return causal_thr_np


def compute_dual_anchor_frozen_kl_loss(
    fzn_sym_kl_row: Any,
    sub_ids: Any,
    *,
    n_subsystems: int = 15,
    sub12_coef: float = DEFAULT_DUAL_ANCHOR_SUB12_COEF,
    sub1_peace_coef: float = DEFAULT_DUAL_ANCHOR_SUB1_PEACE_COEF,
    p_threat: Optional[Any] = None,
) -> Any:
    """Per-subsystem normalized frozen-Arm-D KL loss for `--anchor-mode dual_anchor`.

    Replaces diluted global minibatch averaging `(kl * w).mean()` (which attenuated
    `SUB 1` by ~10x and `SUB 12` by ~15x) with exact per-subsystem masked means:
      `sub12_coef * mean(kl[m12]) + sub1_peace_coef * mean((kl * (1 - p_threat))[m1])`
    with zero-sync, zero-NaN empty-mask guards (`sum / count.clamp(min=1.0)`).

    Supports both PyTorch tensors (zero CPU-GPU syncs, detached `p_threat`) and NumPy arrays.
    """
    s12_c = max(0.0, float(sub12_coef))
    s1_c = max(0.0, float(sub1_peace_coef))

    if hasattr(fzn_sym_kl_row, "device"):
        import torch

        kl_f = fzn_sym_kl_row.float()
        sid_l = sub_ids.long().clamp(0, int(n_subsystems) - 1)
        loss = kl_f.sum() * 0.0
        if s12_c > 0.0:
            m12 = (sid_l == SUB_DIPLOMACY_PROACTIVE_ID).to(dtype=kl_f.dtype)
            cnt12 = m12.sum().clamp(min=1.0)
            loss = loss + s12_c * ((kl_f * m12).sum() / cnt12)
        if s1_c > 0.0:
            m1 = (sid_l == SUB_CITY_PRODUCTION_ID).to(dtype=kl_f.dtype)
            cnt1 = m1.sum().clamp(min=1.0)
            if p_threat is not None:
                peace_gate = 1.0 - p_threat.detach().float().clamp(0.0, 1.0)
            else:
                peace_gate = torch.ones_like(kl_f)
            loss = loss + s1_c * ((kl_f * peace_gate * m1).sum() / cnt1)
        return loss

    kl_np = np.asarray(fzn_sym_kl_row, dtype=np.float64)
    sid_np = np.clip(np.asarray(sub_ids, dtype=np.int64), 0, int(n_subsystems) - 1)
    total = 0.0
    if s12_c > 0.0:
        m12_np = sid_np == SUB_DIPLOMACY_PROACTIVE_ID
        if bool(np.any(m12_np)):
            total += s12_c * float(np.mean(kl_np[m12_np]))
    if s1_c > 0.0:
        m1_np = sid_np == SUB_CITY_PRODUCTION_ID
        if bool(np.any(m1_np)):
            if p_threat is not None:
                p_thr_np = np.clip(np.asarray(p_threat, dtype=np.float64), 0.0, 1.0)
                peace_np = 1.0 - p_thr_np
            else:
                peace_np = np.ones_like(kl_np)
            total += s1_c * float(np.mean(kl_np[m1_np] * peace_np[m1_np]))
    return float(total)


def _to_numpy_array(x: Any, *, dtype: Optional[Any] = None) -> np.ndarray:
    if hasattr(x, "detach"):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return arr


def compute_policy_drift_by_subsystem(
    policy_logits: Any,
    ref_logits: Any,
    cand_mask: Any,
    sub_ids: Any,
    *,
    n_subsystems: int = 15,
) -> Dict[int, Optional[float]]:
    """Compute per-subsystem KL(p_ref || p_policy) across `sub_id 0..n_subsystems-1` in FP32.

    Returns `{sub_id: mean_kl}` with `None` for subsystems that have zero valid samples.
    Accepts PyTorch tensors or NumPy arrays.
    """
    pol = _to_numpy_array(policy_logits, dtype=np.float64)
    ref = _to_numpy_array(ref_logits, dtype=np.float64)
    mask = _to_numpy_array(cand_mask, dtype=np.bool_)
    sids = _to_numpy_array(sub_ids, dtype=np.int64).reshape(-1)

    if pol.ndim != 2 or ref.shape != pol.shape or mask.shape != pol.shape:
        raise ValueError(
            f"Expected 2D matching shapes for policy_logits/ref_logits/cand_mask, got "
            f"{pol.shape}, {ref.shape}, {mask.shape}"
        )
    if sids.shape[0] != pol.shape[0]:
        raise ValueError(f"sub_ids length {sids.shape[0]} != batch size {pol.shape[0]}")

    out: Dict[int, Optional[float]] = {i: None for i in range(int(n_subsystems))}
    if pol.shape[0] == 0:
        return out

    valid_row = mask.any(axis=-1)
    kl_sums = np.zeros((int(n_subsystems),), dtype=np.float64)
    kl_cnts = np.zeros((int(n_subsystems),), dtype=np.int64)

    if np.any(valid_row):
        pol_v = pol[valid_row]
        ref_v = ref[valid_row]
        m_v = mask[valid_row]
        s_v = sids[valid_row]

        # Strict masked log-softmax in float64 for numerical stability
        pol_m = np.where(m_v, pol_v, -1e9)
        ref_m = np.where(m_v, ref_v, -1e9)
        pol_m = pol_m - np.max(pol_m, axis=-1, keepdims=True)
        ref_m = ref_m - np.max(ref_m, axis=-1, keepdims=True)

        pol_exp = np.where(m_v, np.exp(pol_m), 0.0)
        ref_exp = np.where(m_v, np.exp(ref_m), 0.0)
        pol_lse = np.log(np.maximum(pol_exp.sum(axis=-1, keepdims=True), 1e-30))
        ref_lse = np.log(np.maximum(ref_exp.sum(axis=-1, keepdims=True), 1e-30))

        pol_lp = pol_m - pol_lse
        ref_lp = ref_m - ref_lse
        ref_p = ref_exp / np.maximum(ref_exp.sum(axis=-1, keepdims=True), 1e-30)

        kl_per_row = np.where(m_v, ref_p * (ref_lp - pol_lp), 0.0).sum(axis=-1)
        kl_per_row = np.maximum(0.0, kl_per_row)
        finite_row = np.isfinite(kl_per_row)

        for sid_i, kl_i, ok in zip(s_v.tolist(), kl_per_row.tolist(), finite_row.tolist()):
            if ok and 0 <= sid_i < int(n_subsystems):
                kl_sums[sid_i] += kl_i
                kl_cnts[sid_i] += 1

    for i in range(int(n_subsystems)):
        if kl_cnts[i] > 0:
            out[i] = round(float(kl_sums[i] / kl_cnts[i]), 6)
    return out


def compute_outcome_flip_stats(
    group_ids: Any,
    outcomes: Any,
    *,
    min_group_size: int = 2,
) -> Dict[str, Any]:
    """Compute how many save/seed groups flipped official outcome across alternative actions."""
    if hasattr(group_ids, "detach"):
        g_list = group_ids.detach().cpu().tolist()
    elif isinstance(group_ids, np.ndarray):
        g_list = group_ids.tolist()
    else:
        g_list = list(group_ids)

    if hasattr(outcomes, "detach"):
        o_list = outcomes.detach().cpu().tolist()
    elif isinstance(outcomes, np.ndarray):
        o_list = outcomes.tolist()
    else:
        o_list = list(outcomes)

    if len(g_list) != len(o_list):
        raise ValueError(f"group_ids length {len(g_list)} != outcomes length {len(o_list)}")

    min_sz = max(2, int(min_group_size))
    grouped: Dict[Any, List[Any]] = {}
    for gid, out_v in zip(g_list, o_list):
        key = tuple(gid) if isinstance(gid, list) else gid
        val = tuple(out_v) if isinstance(out_v, list) else out_v
        grouped.setdefault(key, []).append(val)

    eligible = [vals for vals in grouped.values() if len(vals) >= min_sz]
    flipped = sum(1 for vals in eligible if len(set(vals)) > 1)
    frac = float(flipped) / float(len(eligible)) if eligible else 0.0
    return {
        "fraction_groups_with_outcome_flip": frac,
        "flipped_groups": flipped,
        "eligible_groups": len(eligible),
        "total_groups": len(grouped),
    }


def compute_outcome_flip_fraction(
    group_ids: Any,
    outcomes: Any,
    *,
    min_group_size: int = 2,
) -> float:
    """Return fraction of save/seed groups where alternative actions changed the official outcome."""
    return float(
        compute_outcome_flip_stats(group_ids, outcomes, min_group_size=min_group_size)[
            "fraction_groups_with_outcome_flip"
        ]
    )


def compute_explained_variance(y_pred: Any, y_true: Any) -> float:
    """Standard CleanRL explained variance: `1 - Var(y_true - y_pred) / Var(y_true)`."""
    yp = _to_numpy_array(y_pred, dtype=np.float64).reshape(-1)
    yt = _to_numpy_array(y_true, dtype=np.float64).reshape(-1)
    if yp.shape != yt.shape:
        raise ValueError(f"y_pred shape {yp.shape} != y_true shape {yt.shape}")
    finite = np.isfinite(yp) & np.isfinite(yt)
    yp = yp[finite]
    yt = yt[finite]
    if yt.size < 2:
        return 0.0
    var_y = float(np.var(yt))
    if var_y <= 1e-12:
        return 0.0
    var_diff = float(np.var(yt - yp))
    return float(1.0 - var_diff / var_y)


def compute_sample_reuse_stats(unique_decisions: int, optimizer_samples: int) -> Dict[str, Any]:
    """Track unique decisions vs total optimizer samples and sample reuse ratio."""
    uniq = max(0, int(unique_decisions))
    opt_s = max(0, int(optimizer_samples))
    ratio = float(opt_s) / float(max(1, uniq))
    return {
        "unique_decisions": uniq,
        "optimizer_samples": opt_s,
        "sample_reuse_ratio": round(ratio, 4),
    }


def count_unique_decisions(data: Mapping[str, Any]) -> int:
    """Count unique decisions in a loaded RL batch mapping."""
    for uid_key in ("decision_id", "sample_uid"):
        if uid_key in data:
            return int(np.unique(_to_numpy_array(data[uid_key])).size)
    if "sub_id" in data:
        return int(len(data["sub_id"]))
    return 0


class _NoOpSummaryWriter:
    """Graceful no-op fallback when `--tb-dir` is omitted or TensorBoard is not installed."""

    enabled: bool = False

    def add_scalar(self, tag: str, scalar_value: float, global_step: Optional[int] = None) -> None:
        return None

    def flush(self) -> None:
        return None

    def close(self) -> None:
        return None


def create_tb_writer(tb_dir: Optional[str]) -> Any:
    """Create a TensorBoard `SummaryWriter` when `tb_dir` is set and installed, else no-op."""
    if not tb_dir or not str(tb_dir).strip():
        return _NoOpSummaryWriter()
    try:
        from torch.utils.tensorboard import SummaryWriter  # type: ignore
    except Exception:
        return _NoOpSummaryWriter()
    out_dir = Path(tb_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(out_dir))
    writer.enabled = True
    return writer


def _resolve_run_trace_context(cli_run_id: str = "") -> Tuple[str, str]:
    run_id = (cli_run_id or "").strip() or os.environ.get("CIV5_LAB_RUN_ID", "").strip()
    trace_id = os.environ.get("CIV5_OTEL_TRACE_ID", "").strip()
    return run_id, trace_id


def _append_metrics_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fp:
        fp.write(json.dumps(record, separators=(",", ":")) + "\n")
        fp.flush()


def _infer_captures_from_held_map(held_map: Mapping[int, bool]) -> List[int]:
    """Infer capital capture turns from `True -> False` transitions in a `{turn: held}` timeline."""
    captures: List[int] = []
    prev_held: Optional[bool] = None
    for t_k in sorted(int(k) for k in held_map.keys()):
        cur_held = bool(held_map[t_k])
        if prev_held is True and not cur_held:
            captures.append(t_k)
        prev_held = cur_held
    return captures


def _compute_single_seat_cap_risk_labels(
    turns_arr: np.ndarray,
    *,
    max_observed_turn: int,
    capital_capture_turns: Optional[Sequence[int]],
    capital_held_by_turn: Optional[Union[Sequence[bool], np.ndarray, Mapping[int, bool]]],
    capital_recapture_turns: Sequence[int],
    initial_capital_held: bool,
    horizon: int,
) -> Tuple[np.ndarray, np.ndarray]:
    n = int(turns_arr.shape[0])
    labels = np.full((n,), -1.0, dtype=np.float32)
    valid = np.zeros((n,), dtype=np.bool_)
    if n == 0:
        return labels, valid

    max_obs = int(max_observed_turn)
    if (not capital_capture_turns) and isinstance(capital_held_by_turn, Mapping):
        cap_turns = sorted({int(t) for t in _infer_captures_from_held_map(capital_held_by_turn)})
    elif capital_capture_turns:
        cap_turns = sorted({int(t) for t in capital_capture_turns})
    else:
        cap_turns = []
    recap_turns = sorted({int(t) for t in capital_recapture_turns})

    # Determine whether seat holds its capital at each transition turn t
    if capital_held_by_turn is None:
        # Build chronological state timeline: capture (0) processed before recapture (1) on the same turn
        events: List[Tuple[int, int]] = [(t_c, 0) for t_c in cap_turns] + [(t_r, 1) for t_r in recap_turns]
        events.sort(key=lambda x: (x[0], x[1]))
        ev_turns = [e[0] for e in events]
        ev_states: List[bool] = [bool(e[1] == 1) for e in events]
        held_arr = np.empty((n,), dtype=np.bool_)
        for i in range(n):
            t_i = int(turns_arr[i])
            pos = bisect.bisect_right(ev_turns, t_i)
            held_arr[i] = ev_states[pos - 1] if pos > 0 else bool(initial_capital_held)
    elif isinstance(capital_held_by_turn, Mapping):
        hm_int = {int(k): bool(v) for k, v in capital_held_by_turn.items()}
        hm_keys = sorted(hm_int.keys())
        held_arr = np.empty((n,), dtype=np.bool_)
        for i in range(n):
            t_i = int(turns_arr[i])
            if t_i in hm_int:
                held_arr[i] = hm_int[t_i]
            else:
                pos = bisect.bisect_right(hm_keys, t_i)
                held_arr[i] = hm_int[hm_keys[pos - 1]] if pos > 0 else bool(initial_capital_held)
    else:
        held_arr = _to_numpy_array(capital_held_by_turn, dtype=np.bool_).reshape(-1)
        if held_arr.shape[0] != n:
            raise ValueError(
                f"capital_held_by_turn length {held_arr.shape[0]} != turns length {n}"
            )

    # Apply strict right-censored labeling rules
    for i in range(n):
        if not bool(held_arr[i]):
            # Rule 1: seat does NOT currently hold its capital at turn t -> UNKNOWN (-1.0, False)
            continue
        t_i = int(turns_arr[i])
        t_end = t_i + horizon
        # Rule 2: capital IS captured at any t_cap with t < t_cap <= t + horizon -> (1.0, True)
        pos = bisect.bisect_right(cap_turns, t_i)
        if pos < len(cap_turns) and cap_turns[pos] <= t_end:
            labels[i] = 1.0
            valid[i] = True
        elif max_obs >= t_end:
            # Rule 3: no capture in (t, t + horizon] AND fully observed through t + horizon -> (0.0, True)
            labels[i] = 0.0
            valid[i] = True
        # Rule 4: no capture AND max_observed_turn < t + horizon -> right-censored UNKNOWN (-1.0, False)
    return labels, valid


def compute_capital_captured_within_20t_labels(
    turns: Union[Sequence[int], np.ndarray],
    *,
    max_observed_turn: int,
    capital_capture_turns: Optional[Union[Sequence[int], Mapping[int, Sequence[int]]]] = None,
    capital_held_by_turn: Optional[
        Union[Sequence[bool], np.ndarray, Mapping[int, bool], Mapping[Tuple[int, int], bool], Mapping[int, Mapping[int, bool]]]
    ] = None,
    capital_recapture_turns: Union[Sequence[int], Mapping[int, Sequence[int]]] = (),
    initial_capital_held: Union[bool, Mapping[int, bool]] = True,
    seats: Optional[Union[Sequence[int], np.ndarray]] = None,
    horizon: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute precise right-censored labels for `capital_captured_within_20t`.

    Target definition: "Will my currently held capital be captured at least once in the next
    `horizon` (default 20) turns?"

    Strict rules for every transition `(seat, turn t)` in an episode with `max_observed_turn`:
      1. If `seat` does NOT currently hold its capital at turn `t`: `valid=False, label=-1.0`.
      2. If `seat`'s capital IS captured at any `t_cap` with `t < t_cap <= t + horizon`:
         `valid=True, label=1.0`.
      3. If NO capture occurs in `(t, t + horizon]` AND `max_observed_turn >= t + horizon`:
         `valid=True, label=0.0`.
      4. If NO capture occurs AND `max_observed_turn < t + horizon` (right-censored cutoff):
         `valid=False, label=-1.0` (NEVER falsely labeled `0.0`).

    Returns:
        `(labels, valid_mask)` where `labels` is `float32` in `{-1.0, 0.0, 1.0}` and
        `valid_mask` is `bool_`, both of shape `(len(turns),)`.
    """
    h = int(horizon)
    if h < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    turns_arr = _to_numpy_array(turns, dtype=np.int64).reshape(-1)
    n = int(turns_arr.shape[0])
    if n == 0:
        return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.bool_)

    if seats is None:
        if isinstance(capital_capture_turns, Mapping):
            raise ValueError("capital_capture_turns cannot be a per-seat Mapping when seats is None")
        if isinstance(capital_recapture_turns, Mapping):
            raise ValueError("capital_recapture_turns cannot be a per-seat Mapping when seats is None")
        init_h = bool(initial_capital_held) if not isinstance(initial_capital_held, Mapping) else True
        return _compute_single_seat_cap_risk_labels(
            turns_arr,
            max_observed_turn=max_observed_turn,
            capital_capture_turns=capital_capture_turns,
            capital_held_by_turn=capital_held_by_turn,  # type: ignore[arg-type]
            capital_recapture_turns=capital_recapture_turns,
            initial_capital_held=init_h,
            horizon=h,
        )

    seats_arr = _to_numpy_array(seats, dtype=np.int64).reshape(-1)
    if seats_arr.shape[0] != n:
        raise ValueError(f"seats length {seats_arr.shape[0]} != turns length {n}")

    labels = np.full((n,), -1.0, dtype=np.float32)
    valid = np.zeros((n,), dtype=np.bool_)

    held_seq: Optional[np.ndarray] = None
    if capital_held_by_turn is not None and not isinstance(capital_held_by_turn, Mapping):
        held_seq = _to_numpy_array(capital_held_by_turn, dtype=np.bool_).reshape(-1)
        if held_seq.shape[0] != n:
            raise ValueError(f"capital_held_by_turn length {held_seq.shape[0]} != turns length {n}")

    for s_id in np.unique(seats_arr).tolist():
        idx = np.flatnonzero(seats_arr == int(s_id))
        if isinstance(capital_capture_turns, Mapping):
            s_caps: Optional[Sequence[int]] = capital_capture_turns.get(int(s_id), ())
        else:
            s_caps = capital_capture_turns
        if isinstance(capital_recapture_turns, Mapping):
            s_recaps: Sequence[int] = capital_recapture_turns.get(int(s_id), ())
        else:
            s_recaps = capital_recapture_turns
        s_init = (
            bool(initial_capital_held.get(int(s_id), True))
            if isinstance(initial_capital_held, Mapping)
            else bool(initial_capital_held)
        )

        s_held: Optional[Union[Sequence[bool], np.ndarray, Mapping[int, bool]]]
        if held_seq is not None:
            s_held = held_seq[idx]
        elif isinstance(capital_held_by_turn, Mapping):
            if int(s_id) in capital_held_by_turn and isinstance(capital_held_by_turn[int(s_id)], Mapping):
                s_held = capital_held_by_turn[int(s_id)]  # type: ignore[assignment]
            else:
                # Extract (seat, turn) -> bool entries for this seat if present
                s_map: Dict[int, bool] = {}
                for k_m, v_m in capital_held_by_turn.items():
                    if isinstance(k_m, tuple) and len(k_m) == 2 and int(k_m[0]) == int(s_id):
                        s_map[int(k_m[1])] = bool(v_m)
                s_held = s_map if s_map else None
        else:
            s_held = None

        s_lbl, s_val = _compute_single_seat_cap_risk_labels(
            turns_arr[idx],
            max_observed_turn=max_observed_turn,
            capital_capture_turns=s_caps,
            capital_held_by_turn=s_held,
            capital_recapture_turns=s_recaps,
            initial_capital_held=s_init,
            horizon=h,
        )
        labels[idx] = s_lbl
        valid[idx] = s_val

    return labels, valid


def compute_binary_calibration_metrics(
    probs: Any,
    labels: Any,
    valid_mask: Optional[Any] = None,
) -> Dict[str, Any]:
    """Compute pure-NumPy binary calibration metrics (`auroc`, `brier`, `bce`, `pos_rate`, `n_valid`, `n_censored`).

    Strictly ignores invalid/censored/sentinel rows (`valid_mask == False`, non-finite, or label outside `[0, 1]`).
    Exact tie-aware AUROC via Mann-Whitney U midranks (zero sklearn dependency).
    """
    p = _to_numpy_array(probs, dtype=np.float64).reshape(-1)
    y = _to_numpy_array(labels, dtype=np.float64).reshape(-1)
    if p.shape != y.shape:
        raise ValueError(f"probs shape {p.shape} != labels shape {y.shape}")

    n_total = int(p.size)
    if valid_mask is None:
        vm = np.ones((n_total,), dtype=np.bool_)
    else:
        vm = _to_numpy_array(valid_mask, dtype=np.bool_).reshape(-1)
        if vm.shape != p.shape:
            raise ValueError(f"valid_mask shape {vm.shape} != probs shape {p.shape}")

    eff_valid = vm & np.isfinite(p) & np.isfinite(y) & (y >= 0.0) & (y <= 1.0)
    n_valid = int(np.sum(eff_valid))
    n_censored = int(n_total - n_valid)

    if n_valid == 0:
        return {
            "auroc": float("nan"),
            "brier": float("nan"),
            "bce": float("nan"),
            "pos_rate": float("nan"),
            "n_valid": 0,
            "n_censored": n_censored,
        }

    p_v = np.clip(p[eff_valid], 0.0, 1.0)
    y_v = y[eff_valid]

    brier = float(np.mean((p_v - y_v) ** 2))
    p_eps = np.clip(p_v, 1e-7, 1.0 - 1e-7)
    bce = float(-np.mean(y_v * np.log(p_eps) + (1.0 - y_v) * np.log(1.0 - p_eps)))
    pos_rate = float(np.mean(y_v))

    y_pos = y_v >= 0.5
    n_pos = int(np.sum(y_pos))
    n_neg = int(n_valid - n_pos)
    if n_pos == 0 or n_neg == 0:
        auroc = float("nan")
    else:
        order = np.argsort(p_v, kind="mergesort")
        p_sorted = p_v[order]
        y_sorted = y_pos[order]
        diff = np.empty(n_valid + 1, dtype=np.bool_)
        diff[0] = True
        diff[-1] = True
        if n_valid > 1:
            diff[1:-1] = p_sorted[1:] != p_sorted[:-1]
        run_starts = np.flatnonzero(diff[:-1])
        run_ends = np.flatnonzero(diff[1:]) + 1
        avg_ranks = 0.5 * (run_starts + run_ends + 1)
        ranks = np.repeat(avg_ranks, run_ends - run_starts)
        rank_sum_pos = float(np.sum(ranks[y_sorted]))
        u_stat = rank_sum_pos - 0.5 * float(n_pos) * float(n_pos + 1)
        auroc = float(u_stat / float(n_pos * n_neg))

    return {
        "auroc": auroc,
        "brier": brier,
        "bce": bce,
        "pos_rate": pos_rate,
        "n_valid": n_valid,
        "n_censored": n_censored,
    }


def compute_masked_cap_risk_bce_loss(
    logits: Any,
    labels: Any,
    valid_mask: Any,
    *,
    sample_weights: Optional[Any] = None,
) -> Any:
    """Strict-FP32 masked BCEWithLogitsLoss for right-censored `capital_captured_within_20t`.

    Strictly ignores rows with `valid_mask == False`, sentinel labels (`< 0`), or non-finite
    labels (including NaN/Inf in masked-out rows), returning graph-connected exact `0.0` loss
    and exact `0.0` gradient when zero rows are valid. Optionally weights valid rows by
    `sample_weights` (e.g. `1.0 / decisions_in_turn`).
    """
    import torch
    import torch.nn.functional as F

    dev = logits.device
    ac_ctx = (
        torch.amp.autocast(device_type=dev.type, enabled=False)
        if dev.type in ("cuda", "cpu")
        else contextlib.nullcontext()
    )
    with ac_ctx:
        lg = logits.float().reshape(-1)
        y = labels.to(device=dev, dtype=torch.float32).reshape(-1)
        vm_in = valid_mask.to(device=dev, dtype=torch.bool).reshape(-1)
        if lg.shape != y.shape or lg.shape != vm_in.shape:
            raise ValueError(
                f"Shape mismatch: logits {tuple(lg.shape)}, labels {tuple(y.shape)}, valid_mask {tuple(vm_in.shape)}"
            )
        eff_valid = vm_in & torch.isfinite(y) & (y >= 0.0) & (y <= 1.0)
        if sample_weights is not None:
            sw = sample_weights.to(device=dev, dtype=torch.float32).reshape(-1)
            if sw.shape != lg.shape:
                raise ValueError(f"Shape mismatch: sample_weights {tuple(sw.shape)} != logits {tuple(lg.shape)}")
            sw_ok = torch.isfinite(sw) & (sw > 0.0)
            eff_valid = eff_valid & sw_ok
            sw_safe = torch.where(eff_valid, sw, torch.zeros_like(sw))
        else:
            sw_safe = None
        if not bool(eff_valid.any().item()):
            return lg.sum() * 0.0
        # Sanitize invalid rows BEFORE BCE so NaN/sentinel values can never enter backward!
        y_safe = torch.where(eff_valid, y, torch.zeros_like(y))
        lg_safe = torch.where(eff_valid, lg, torch.zeros_like(lg))
        per_row = F.binary_cross_entropy_with_logits(lg_safe, y_safe, reduction="none")
        m = sw_safe if sw_safe is not None else eff_valid.to(dtype=torch.float32)
        return (per_row * m).sum() / m.sum().clamp(min=1e-8)


def extract_capital_events_from_game(
    summary_csv: Path,
    events_csv: Path,
    *,
    seat: int = 0,
) -> Dict[str, Any]:
    """Extract `max_observed_turn`, capital capture/recapture turns, and optional held map from BNW CSVs."""
    max_obs = 0
    explicit_held: Dict[int, bool] = {}
    seat_alive_turns: Dict[int, bool] = {}
    if summary_csv.is_file():
        with open(summary_csv, "r", encoding="utf-8", errors="replace") as fp:
            for row in csv.DictReader(fp):
                t = int(fc_eval._fv(row, "turn", default=-1))
                if t >= 0:
                    max_obs = max(max_obs, t)
                pid = int(fc_eval._fv(row, "player", "seat", default=-1))
                if pid == seat and t >= 0:
                    for hkey in ("capital_held", "holds_capital", "has_capital"):
                        if hkey in row and row[hkey] not in (None, ""):
                            explicit_held[t] = bool(fc_eval._fv(row, hkey) >= 0.5)
                            break
                    cities = int(fc_eval._fv(row, "cities", default=1))
                    al_raw = row.get("alive", None)
                    alive = (cities > 0) and (al_raw in (None, "") or int(float(al_raw)) == 1)
                    seat_alive_turns[t] = alive

    capture_turns: List[int] = []
    recapture_turns: List[int] = []
    if events_csv.is_file():
        with open(events_csv, "r", encoding="utf-8", errors="replace") as fp:
            for row in csv.DictReader(fp):
                t = int(fc_eval._fv(row, "turn", default=-1))
                if t >= 0:
                    max_obs = max(max_obs, t)
                direction = fc_eval.capital_event_direction(row, seat)
                if t >= 0 and direction == -1:
                    capture_turns.append(t)
                elif t >= 0 and direction == 1:
                    recapture_turns.append(t)

    # If no explicit held column but seat died (0 cities) without a logged capture event, treat as non-held from elimination
    held_map: Optional[Dict[int, bool]] = explicit_held if explicit_held else None
    if held_map is None and seat_alive_turns and not capture_turns:
        if any(not al for al in seat_alive_turns.values()):
            held_map = dict(seat_alive_turns)

    return {
        "max_observed_turn": int(max_obs),
        "capital_capture_turns": sorted(set(capture_turns)),
        "capital_recapture_turns": sorted(set(recapture_turns)),
        "capital_held_by_turn": held_map,
    }


def resolve_cap_risk_targets_from_batch(
    data: Mapping[str, Any],
    *,
    horizon: int = 20,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Resolve `(cap_risk_20t_label, cap_risk_20t_valid)` from a loaded RL `.npz` batch.

    Uses precomputed `cap_risk_20t_label` & `cap_risk_20t_valid` when present, or computes
    exact right-censored labels from episode trajectory metadata (`turn`, `max_observed_turn`,
    and `capital_capture_turn` / `capital_captured_turn` / `capital_held`).
    """
    if "cap_risk_20t_label" in data and "cap_risk_20t_valid" in data:
        lbl = _to_numpy_array(data["cap_risk_20t_label"], dtype=np.float32).reshape(-1)
        val = _to_numpy_array(data["cap_risk_20t_valid"], dtype=np.bool_).reshape(-1)
        if lbl.shape != val.shape:
            raise ValueError(f"cap_risk_20t_label shape {lbl.shape} != cap_risk_20t_valid shape {val.shape}")
        val_eff = val & np.isfinite(lbl) & (lbl >= 0.0) & (lbl <= 1.0)
        lbl_eff = np.where(val_eff, lbl, np.float32(-1.0)).astype(np.float32, copy=False)
        return lbl_eff, val_eff

    has_meta = (
        "turn" in data
        and "max_observed_turn" in data
        and any(k in data for k in ("capital_capture_turn", "capital_captured_turn", "capital_held"))
    )
    if not has_meta:
        return None

    turns = _to_numpy_array(data["turn"], dtype=np.int64).reshape(-1)
    n = int(turns.shape[0])
    max_obs = _to_numpy_array(data["max_observed_turn"], dtype=np.int64).reshape(-1)
    if max_obs.shape[0] != n:
        raise ValueError(f"max_observed_turn length {max_obs.shape[0]} != turn length {n}")

    cap_key = "capital_capture_turn" if "capital_capture_turn" in data else (
        "capital_captured_turn" if "capital_captured_turn" in data else None
    )
    cap_turn_arr = _to_numpy_array(data[cap_key], dtype=np.int64).reshape(-1) if cap_key is not None else None
    cap_held_arr = (
        _to_numpy_array(data["capital_held"], dtype=np.bool_).reshape(-1)
        if "capital_held" in data
        else None
    )
    recap_arr = (
        _to_numpy_array(data["capital_recapture_turn"], dtype=np.int64).reshape(-1)
        if "capital_recapture_turn" in data
        else None
    )

    if "episode_id" in data:
        ep_ids = _to_numpy_array(data["episode_id"], dtype=np.int64).reshape(-1)
    elif "seed" in data:
        seeds = _to_numpy_array(data["seed"], dtype=np.int64).reshape(-1)
        dids = (
            _to_numpy_array(data["diff_id"], dtype=np.int64).reshape(-1)
            if "diff_id" in data
            else np.zeros((n,), dtype=np.int64)
        )
        ep_ids = dids * 100_000_000 + seeds
    else:
        ep_ids = np.zeros((n,), dtype=np.int64)

    out_lbl = np.full((n,), -1.0, dtype=np.float32)
    out_val = np.zeros((n,), dtype=np.bool_)
    for ep_v in np.unique(ep_ids).tolist():
        idx = np.flatnonzero(ep_ids == int(ep_v))
        ep_max = int(np.max(max_obs[idx]))
        ep_caps: Optional[List[int]] = None
        if cap_turn_arr is not None:
            ep_caps = sorted({int(x) for x in cap_turn_arr[idx].tolist() if int(x) >= 0})
        ep_recaps: List[int] = (
            sorted({int(x) for x in recap_arr[idx].tolist() if int(x) >= 0})
            if recap_arr is not None
            else []
        )
        ep_held = cap_held_arr[idx] if cap_held_arr is not None else None
        lbl_e, val_e = compute_capital_captured_within_20t_labels(
            turns[idx],
            max_observed_turn=ep_max,
            capital_capture_turns=ep_caps,
            capital_held_by_turn=ep_held,
            capital_recapture_turns=ep_recaps,
            horizon=horizon,
        )
        out_lbl[idx] = lbl_e
        out_val[idx] = val_e
    return out_lbl, out_val


# ============================================================================
# Track 2B: Recurrent [PLAN] Macro-Routing Auxiliary Supervision (Zero .cvfc Change)
# ============================================================================

PLAN_GROUP_EARLY_EXPANSION: int = 0
PLAN_GROUP_PEACEFUL_MACRO: int = 1
PLAN_GROUP_WAR: int = 2
PLAN_GROUP_SURVIVAL_CRISIS: int = 3
PLAN_GROUP_SOLVENCY_CRISIS: int = 4
PLAN_GROUP_SPACE_CLOSING: int = 5
PLAN_GROUP_UNHAPPY_CONSOLIDATION: int = 6
PLAN_GROUP_NAMES: Tuple[str, ...] = (
    "EARLY_EXPANSION",
    "PEACEFUL_MACRO",
    "WAR",
    "SURVIVAL_CRISIS",
    "SOLVENCY_CRISIS",
    "SPACE_CLOSING",
    "UNHAPPY_CONSOLIDATION",
)
N_PLAN_GROUPS: int = 7

# Dead-slot-aligned 7-group partition on Arm D (n_plans >= 10):
#   Active slots {0..5} group-preserved (zero epoch-1 shock on Arm D):
#     {0, 2} = EARLY_EXPANSION, {1, 3, 4} = PEACEFUL_MACRO, {5} = WAR
#   Dead slots {6..9} awakened for crisis/closing regimes:
#     {6} = SURVIVAL_CRISIS, {7} = SOLVENCY_CRISIS, {8} = SPACE_CLOSING, {9} = UNHAPPY_CONSOLIDATION
PLAN_SLOT_GROUPS: Tuple[Tuple[int, ...], ...] = (
    (0, 2),
    (1, 3, 4),
    (5,),
    (6,),
    (7,),
    (8,),
    (9,),
)
PLAN_DEAD_SLOTS: Tuple[int, ...] = (6, 7, 8, 9)
PLAN_LABEL_SMOOTH_EPS: float = 0.03
PLAN_LOAD_BALANCE_COEF: float = 0.02

# Verified CivFC::EmpireFeatIndex slots in world_feat[:, 0, :] (SLOT_EMP):
#   cpp/policy/CivFullControlCore.h:133-158 & cpp/policy/CivFullControlNet.h:4412-4436
_EMP_EF_TURN_NORM: int = 0       # clamp(turn / 300.0, 0, 3)
_EMP_EF_ERA_NORM: int = 1        # clamp(era / 7.0, 0, 1.5)
_EMP_EF_GOLD_LOG: int = 4        # log1p(max(0, treasury)) / 8.0
_EMP_EF_GPT_NORM: int = 5        # clamp(netGPT / 100.0, -2, 4)
_EMP_EF_AT_WAR_COUNT: int = 15   # clamp(numMajorWars / 4.0, 0, 2)
_EMP_EF_NUM_TECHS_NORM: int = 16 # clamp(numTechs / 80.0, 0, 1.5)
_EMP_EF_SUPPLY_RATIO: int = 20   # clamp(unitsSupplied / max(1, unitSupplyCap), 0, 2)
_EMP_EF_IS_UNHAPPY: int = 21     # isEmpireUnhappy ? 1.0 : 0.0


def plan_slot_groups(n_plans: int) -> Tuple[Tuple[int, ...], ...]:
    """Return the 7 dead-slot-aligned `[PLAN]` slot groups for any `n_plans >= 10`."""
    p = int(n_plans)
    if p < 10:
        raise ValueError(f"n_plans={p} must be >= 10 for dead-slot-aligned 7-group [PLAN] routing")
    return PLAN_SLOT_GROUPS


def resolve_plan_regime_soft_targets(
    world_feat: Any,
    *,
    cap_risk_label: Optional[Any] = None,
    cap_risk_valid: Optional[Any] = None,
    force_space_closing: bool = False,
    label_smooth_eps: float = PLAN_LABEL_SMOOTH_EPS,
) -> np.ndarray:
    """Build dead-slot-aligned 7-group soft multi-regime targets `[N, 7]` (float32, FoW-legal).

    Algebraically reconstructs `is_bankrupt` from `world_feat[:, 0, 4]` (`EF_GOLD_LOG`) and
    `world_feat[:, 0, 5]` (`EF_GPT_NORM`) (not stored as a separate `.npz` key):
      Round the decoded integer treasury and net GPT before applying thresholds.
      `is_bankrupt = ((gold <= 1.0) & (gpt < 0.0)) | ((gpt <= -5.0) & (gold < 50.0))`.

    Group weights before per-row normalization + label smoothing (`eps=0.03`):
      - G3 Slot 6 (`SURVIVAL_CRISIS`):       `cap_risk_20t_valid & (cap_risk_20t_label >= 0.5)`, wt 2.0
      - G4 Slot 7 (`SOLVENCY_CRISIS`):       `is_bankrupt | (wf0[:, 20] > 0.95)`,               wt 1.5
      - G5 Slot 8 (`SPACE_CLOSING`):         `(wf0[:, 1] >= 5.5/7.0) | (wf0[:, 16] >= 0.72)`
                                             (or `force_space_closing=True`),                   wt 1.5
      - G6 Slot 9 (`UNHAPPY_CONSOLIDATION`): `(wf0[:, 21] > 0.5) & (~survival_crisis)`,         wt 1.0
      - G2 Slot 5 (`WAR`):                   `wf0[:, 15] > 0.05`,                               wt 1.2
      - G0 {0,2}  (`EARLY_EXPANSION`):       `(wf0[:, 0] <= 80/330) & peaceful & solvent`,      wt 1.0
      - G1 {1,3,4}(`PEACEFUL_MACRO`):        residual peaceful solvent mid-game,                wt 1.0
    """
    raw_arr = world_feat
    if hasattr(raw_arr, "ndim") and int(raw_arr.ndim) == 3:
        if int(raw_arr.shape[1]) < 1 or int(raw_arr.shape[2]) <= _EMP_EF_IS_UNHAPPY:
            raise ValueError(f"Expected world_feat [N, L>=1, D>={_EMP_EF_IS_UNHAPPY + 1}], got {tuple(raw_arr.shape)}")
        wf0 = _to_numpy_array(raw_arr[:, 0, :], dtype=np.float32)
    else:
        wf = _to_numpy_array(raw_arr, dtype=np.float32)
        if wf.ndim == 3:
            if wf.shape[1] < 1 or wf.shape[2] <= _EMP_EF_IS_UNHAPPY:
                raise ValueError(f"Expected world_feat [N, L>=1, D>={_EMP_EF_IS_UNHAPPY + 1}], got {wf.shape}")
            wf0 = wf[:, 0, :]
        elif wf.ndim == 2:
            if wf.shape[1] <= _EMP_EF_IS_UNHAPPY:
                raise ValueError(f"Expected world_feat_emp [N, D>={_EMP_EF_IS_UNHAPPY + 1}], got {wf.shape}")
            wf0 = wf
        else:
            raise ValueError(f"Expected 2D or 3D world_feat, got shape {wf.shape}")

    n = int(wf0.shape[0])
    # Both engine fields are integers. FP16 storage moves 1, 50 and -5 across boundaries.
    gold = np.rint(np.expm1(np.maximum(wf0[:, _EMP_EF_GOLD_LOG], 0.0) * 8.0))
    gpt = np.rint(wf0[:, _EMP_EF_GPT_NORM] * 100.0)
    is_bankrupt = ((gold <= 1.0) & (gpt < 0.0)) | ((gpt <= -5.0) & (gold < 50.0))

    if cap_risk_label is not None and cap_risk_valid is not None:
        cl = _to_numpy_array(cap_risk_label, dtype=np.float32).reshape(-1)
        cv = _to_numpy_array(cap_risk_valid, dtype=np.bool_).reshape(-1)
        if cl.shape[0] != n or cv.shape[0] != n:
            raise ValueError(f"cap_risk shape mismatch: {cl.shape}/{cv.shape} vs N={n}")
        survival_crisis = cv & np.isfinite(cl) & (cl >= 0.5)
    else:
        survival_crisis = np.zeros((n,), dtype=np.bool_)

    solvency_crisis = is_bankrupt | (wf0[:, _EMP_EF_SUPPLY_RATIO] > 0.95)
    if force_space_closing:
        space_closing = np.ones((n,), dtype=np.bool_)
    else:
        space_closing = (wf0[:, _EMP_EF_ERA_NORM] >= (5.5 / 7.0)) | (wf0[:, _EMP_EF_NUM_TECHS_NORM] >= 0.72)
    unhappy_consol = (wf0[:, _EMP_EF_IS_UNHAPPY] > 0.5) & (~survival_crisis)
    war = wf0[:, _EMP_EF_AT_WAR_COUNT] > 0.05
    early_exp = (
        (wf0[:, _EMP_EF_TURN_NORM] <= (80.0 / 330.0))
        & (~war)
        & (~survival_crisis)
        & (~solvency_crisis)
        & (~space_closing)
    )
    any_other = survival_crisis | solvency_crisis | space_closing | unhappy_consol | war | early_exp
    peaceful_macro = ~any_other

    raw_w = np.stack(
        [
            early_exp.astype(np.float32) * 1.0,
            peaceful_macro.astype(np.float32) * 1.0,
            war.astype(np.float32) * 1.2,
            survival_crisis.astype(np.float32) * 2.0,
            solvency_crisis.astype(np.float32) * 1.5,
            space_closing.astype(np.float32) * 1.5,
            unhappy_consol.astype(np.float32) * 1.0,
        ],
        axis=-1,
    )
    row_sum = np.maximum(raw_w.sum(axis=-1, keepdims=True), 1e-8)
    q_raw = raw_w / row_sum
    eps = float(np.clip(label_smooth_eps, 0.0, 0.5))
    q = (1.0 - eps) * q_raw + (eps / float(N_PLAN_GROUPS))
    return q.astype(np.float32, copy=False)


def resolve_plan_regime_targets_from_batch(
    data: Mapping[str, Any],
    *,
    cap_risk_targets: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    label_smooth_eps: float = PLAN_LABEL_SMOOTH_EPS,
) -> np.ndarray:
    """Resolve dead-slot-aligned `[N, 7]` soft `[PLAN]` targets from a loaded `.npz` RL batch."""
    if cap_risk_targets is None:
        cap_risk_targets = resolve_cap_risk_targets_from_batch(data, horizon=20)
    cl = cap_risk_targets[0] if cap_risk_targets is not None else None
    cv = cap_risk_targets[1] if cap_risk_targets is not None else None
    wf_src = data["world_feat_emp"] if "world_feat_emp" in data else data["world_feat"]
    return resolve_plan_regime_soft_targets(
        wf_src,
        cap_risk_label=cl,
        cap_risk_valid=cv,
        force_space_closing=False,
        label_smooth_eps=label_smooth_eps,
    )


def build_space_plan_soft_targets_torch(
    wf0: Any,
    *,
    label_smooth_eps: float = PLAN_LABEL_SMOOTH_EPS,
) -> Any:
    """Zero-sync GPU builder for `space_tr` soft targets (forces `SPACE_CLOSING` Slot 8 active)."""
    import torch

    wf0_f = wf0.float()
    n = int(wf0_f.shape[0])
    dev = wf0_f.device
    gold = torch.expm1(wf0_f[:, _EMP_EF_GOLD_LOG].clamp(min=0.0) * 8.0).round()
    gpt = (wf0_f[:, _EMP_EF_GPT_NORM] * 100.0).round()
    is_bankrupt = ((gold <= 1.0) & (gpt < 0.0)) | ((gpt <= -5.0) & (gold < 50.0))

    solv = is_bankrupt | (wf0_f[:, _EMP_EF_SUPPLY_RATIO] > 0.95)
    unhap = wf0_f[:, _EMP_EF_IS_UNHAPPY] > 0.5
    war = wf0_f[:, _EMP_EF_AT_WAR_COUNT] > 0.05
    era_late = wf0_f[:, _EMP_EF_ERA_NORM] >= (5.5 / 7.0)
    turn_frac = wf0_f[:, _EMP_EF_TURN_NORM]
    early_exp = (~era_late) & (turn_frac < 0.35)
    mid_econ = (~era_late) & (~early_exp)
    zeros = torch.zeros((n,), dtype=torch.float32, device=dev)
    space_w = torch.where(era_late, torch.full((n,), 1.5, dtype=torch.float32, device=dev), zeros)

    raw_w = torch.stack(
        [
            early_exp.float() * 1.0,
            mid_econ.float() * 1.0,
            war.float() * 1.2,
            zeros,
            solv.float() * 1.5,
            space_w,
            unhap.float() * 1.0,
        ],
        dim=-1,
    )
    q_raw = raw_w / raw_w.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    eps = float(max(0.0, min(0.5, label_smooth_eps)))
    return (1.0 - eps) * q_raw + (eps / float(N_PLAN_GROUPS))


def compute_grouped_plan_aux_loss(
    plan_logits: Any,
    soft_targets: Any,
    *,
    load_balance_coef: float = PLAN_LOAD_BALANCE_COEF,
) -> Tuple[Any, Any, Any, Any]:
    """Strict-FP32 dead-slot-aligned grouped marginal CE + load-balance regularizer.

    Loss = `mean_b( -sum_{g=0..6} q[b,g] * log(sum_{j in group(g)} softmax(plan_logits[b])_j) )`
           `- load_balance_coef * H(E_batch[softmax(plan_logits)])`.

    Zero CPU-GPU syncs; returns `(loss_scalar, group_logp_det [B, 7], plan_entropy_det, dead_slot_mass_det)`.
    """
    import torch
    import torch.nn.functional as F

    dev = plan_logits.device
    ac_ctx = (
        torch.amp.autocast(device_type=dev.type, enabled=False)
        if dev.type in ("cuda", "cpu")
        else contextlib.nullcontext()
    )
    with ac_ctx:
        lg = plan_logits.float()
        if lg.ndim != 2:
            raise ValueError(f"Expected plan_logits shape [B, n_plans], got {tuple(lg.shape)}")
        groups = plan_slot_groups(int(lg.shape[-1]))
        q = soft_targets.to(device=dev, dtype=torch.float32)
        if q.ndim != 2 or q.shape[0] != lg.shape[0] or q.shape[1] != N_PLAN_GROUPS:
            raise ValueError(
                f"Expected soft_targets shape [{lg.shape[0]}, {N_PLAN_GROUPS}], got {tuple(q.shape)}"
            )

        log_p = F.log_softmax(lg, dim=-1)
        probs = log_p.exp()
        group_logp = torch.stack(
            [
                log_p[:, slots[0]] if len(slots) == 1 else torch.logsumexp(log_p[:, list(slots)], dim=-1)
                for slots in groups
            ],
            dim=-1,
        )
        ce_loss = -(q * group_logp).sum(dim=-1).mean()

        mean_p = probs.mean(dim=0)
        h_batch = -(mean_p * torch.log(mean_p.clamp(min=1e-8))).sum()
        loss = ce_loss - float(load_balance_coef) * h_batch

        plan_entropy = -torch.where(probs > 0.0, probs * log_p, torch.zeros_like(probs)).sum(dim=-1).mean().detach()
        dead_slot_mass = probs[:, list(PLAN_DEAD_SLOTS)].sum(dim=-1).mean().detach()
        return loss, group_logp.detach(), plan_entropy, dead_slot_mass


def _compute_mem_gru_grad_norm(model: Any) -> float:
    """Compute raw L2 gradient norm across `model.mem_gru` parameters."""
    import torch

    mem_gru = getattr(model, "mem_gru", None)
    if mem_gru is None:
        return 0.0
    sq_sum = 0.0
    has_grad = False
    for p in mem_gru.parameters():
        if p.grad is not None:
            g = p.grad.detach().float()
            sq_sum += float((g * g).sum().item())
            has_grad = True
    return math.sqrt(sq_sum) if has_grad else 0.0


def compute_per_head_grad_norms(
    model: Any,
    *,
    n_subsystems: int = 15,
) -> Dict[str, Any]:
    """Compute lightweight raw L2 gradient norms by head/trunk and per-subsystem embedding rows.

    Zero extra backward passes and zero extra parameters; reads existing `.grad` tensors
    immediately after `loss.backward()` before optimizer step.
    """
    import torch

    actor_trunk_sq = 0.0
    action_head_sq = 0.0
    critic_head_sq = 0.0
    mem_gru_sq = 0.0
    sub_sq = np.zeros((int(n_subsystems),), dtype=np.float64)

    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        g = p.grad.detach().float()
        g_sq = float((g * g).sum().item())
        if not math.isfinite(g_sq):
            continue
        if name.startswith("training_heads."):
            critic_head_sq += g_sq
        elif name.startswith("mem_gru."):
            mem_gru_sq += g_sq
        elif name.startswith(("world_", "plan_", "mem_to_tok")):
            actor_trunk_sq += g_sq
        else:
            action_head_sq += g_sq

        if name in (
            "sub_emb.weight",
            "sub_film_gamma.weight",
            "sub_film_beta.weight",
            "domain_temp_scale",
        ):
            if g.ndim == 2 and int(g.shape[0]) == int(n_subsystems):
                row_sq = (g * g).sum(dim=-1).cpu().numpy().astype(np.float64, copy=False)
                sub_sq += np.where(np.isfinite(row_sq), row_sq, 0.0)
            elif g.ndim == 1 and int(g.shape[0]) == int(n_subsystems):
                row_sq = (g * g).cpu().numpy().astype(np.float64, copy=False)
                sub_sq += np.where(np.isfinite(row_sq), row_sq, 0.0)

    return {
        "actor_trunk": math.sqrt(max(0.0, actor_trunk_sq)),
        "action_head": math.sqrt(max(0.0, action_head_sq)),
        "critic_head": math.sqrt(max(0.0, critic_head_sq)),
        "mem_gru": math.sqrt(max(0.0, mem_gru_sq)),
        "sub_grad_norm_by_sub": {
            i: round(float(math.sqrt(max(0.0, float(sub_sq[i])))), 6)
            for i in range(int(n_subsystems))
        },
    }


def compute_per_subsystem_policy_health(
    logits_new: Any,
    logits_old: Any,
    cand_mask: Any,
    sub_id: Any,
    *,
    n_subsystems: int = 15,
) -> Dict[str, Any]:
    """Compute per-subsystem sample counts, effective counts (>=2 legal cands), mean entropy, and top-1 flip rate.

    `parent_vs_child_flip_rate_by_sub[s]` is the fraction of validation decisions in subsystem `s`
    where `argmax(logits_new) != argmax(logits_old)` over legal candidates (`cand_mask == True`).
    Pure NumPy/PyTorch-agnostic helper for both live offline validation and unit tests.
    """
    lg_new = _to_numpy_array(logits_new, dtype=np.float64)
    lg_old = _to_numpy_array(logits_old, dtype=np.float64)
    cm = _to_numpy_array(cand_mask, dtype=np.bool_)
    sid = _to_numpy_array(sub_id, dtype=np.int64).reshape(-1)
    if lg_new.ndim != 2 or lg_old.shape != lg_new.shape or cm.shape != lg_new.shape:
        raise ValueError(
            f"Shape mismatch: logits_new={lg_new.shape}, logits_old={lg_old.shape}, cand_mask={cm.shape}"
        )
    if sid.shape[0] != lg_new.shape[0]:
        raise ValueError(f"sub_id length {sid.shape[0]} != batch size {lg_new.shape[0]}")

    n_sub = int(n_subsystems)
    n_rows = np.zeros((n_sub,), dtype=np.int64)
    n_eff = np.zeros((n_sub,), dtype=np.int64)
    ent_sum = np.zeros((n_sub,), dtype=np.float64)
    flip_sum = np.zeros((n_sub,), dtype=np.int64)

    cand_cnt = cm.sum(axis=-1)
    valid_row = (cand_cnt >= 1) & (sid >= 0) & (sid < n_sub)
    if np.any(valid_row):
        lg_n_v = np.where(cm[valid_row], lg_new[valid_row], -1e9)
        lg_o_v = np.where(cm[valid_row], lg_old[valid_row], -1e9)
        cm_v = cm[valid_row]
        sid_v = sid[valid_row]
        cc_v = cand_cnt[valid_row]

        # Numerically stable masked softmax & entropy
        max_n = np.max(lg_n_v, axis=-1, keepdims=True)
        shifted = np.where(cm_v, lg_n_v - max_n, -1e9)
        exp_n = np.where(cm_v, np.exp(np.clip(shifted, -80.0, 0.0)), 0.0)
        z = np.maximum(exp_n.sum(axis=-1, keepdims=True), 1e-12)
        probs = exp_n / z
        log_p = np.where(cm_v & (probs > 0.0), np.log(np.maximum(probs, 1e-30)), 0.0)
        row_ent = -np.sum(np.where(cm_v, probs * log_p, 0.0), axis=-1)
        row_flip = (np.argmax(lg_n_v, axis=-1) != np.argmax(lg_o_v, axis=-1)).astype(np.int64)
        row_eff = (cc_v >= 2).astype(np.int64)

        np.add.at(n_rows, sid_v, 1)
        np.add.at(n_eff, sid_v, row_eff)
        np.add.at(ent_sum, sid_v, np.where(np.isfinite(row_ent), row_ent, 0.0))
        np.add.at(flip_sum, sid_v, row_flip)

    sample_count_by_sub = {i: int(n_rows[i]) for i in range(n_sub) if n_rows[i] > 0}
    effective_sample_count_by_sub = {i: int(n_eff[i]) for i in range(n_sub) if n_rows[i] > 0}
    mean_entropy_by_sub = {
        i: round(float(ent_sum[i] / float(n_rows[i])), 6)
        for i in range(n_sub)
        if n_rows[i] > 0
    }
    parent_vs_child_flip_rate_by_sub = {
        i: round(float(flip_sum[i] / float(n_rows[i])), 6)
        for i in range(n_sub)
        if n_rows[i] > 0
    }
    return {
        "sample_count_by_sub": sample_count_by_sub,
        "effective_sample_count_by_sub": effective_sample_count_by_sub,
        "mean_entropy_by_sub": mean_entropy_by_sub,
        "parent_vs_child_flip_rate_by_sub": parent_vs_child_flip_rate_by_sub,
    }


def compute_episode_win_calibration(
    win_probs: Any,
    win_labels: Any,
    episode_ids: Any,
) -> Dict[str, Any]:
    """Compute episode-weighted pure-victory calibration (`val_win_brier_episode`, `val_win_auc_or_sep`).

    Aggregates per-row win probabilities to one equally-weighted scalar per unique episode_id so
    long 330-turn games never dominate short games, then computes episode-level Brier, AUROC, and
    mean win-vs-loss probability separation.
    """
    p = _to_numpy_array(win_probs, dtype=np.float64).reshape(-1)
    y = _to_numpy_array(win_labels, dtype=np.float64).reshape(-1)
    ep = _to_numpy_array(episode_ids, dtype=np.int64).reshape(-1)
    if p.shape != y.shape or p.shape != ep.shape:
        raise ValueError(
            f"Shape mismatch: win_probs={p.shape}, win_labels={y.shape}, episode_ids={ep.shape}"
        )

    valid = np.isfinite(p) & np.isfinite(y) & (y >= 0.0) & (y <= 1.0)
    if not np.any(valid):
        return {
            "val_win_brier_episode": None,
            "val_win_auroc_episode": None,
            "val_win_sep_episode": None,
            "val_win_auc_or_sep": None,
            "val_win_ep_n": 0,
            "val_win_ep_pos": 0,
            "val_win_ep_neg": 0,
        }

    p_v = np.clip(p[valid], 0.0, 1.0)
    y_v = y[valid]
    ep_v = ep[valid]

    uniq_eps, inv = np.unique(ep_v, return_inverse=True)
    n_eps = int(uniq_eps.size)
    ep_cnt = np.bincount(inv, minlength=n_eps).astype(np.float64)
    ep_p = np.bincount(inv, weights=p_v, minlength=n_eps) / np.maximum(ep_cnt, 1.0)
    ep_y = (np.bincount(inv, weights=y_v, minlength=n_eps) / np.maximum(ep_cnt, 1.0) >= 0.5).astype(np.float64)

    cal = compute_binary_calibration_metrics(ep_p, ep_y)
    brier_ep = round(float(cal["brier"]), 5) if math.isfinite(cal["brier"]) else None
    auroc_ep = round(float(cal["auroc"]), 5) if math.isfinite(cal["auroc"]) else None

    pos_mask = ep_y >= 0.5
    n_pos = int(np.sum(pos_mask))
    n_neg = int(n_eps - n_pos)
    sep_ep: Optional[float] = (
        round(float(np.mean(ep_p[pos_mask]) - np.mean(ep_p[~pos_mask])), 5)
        if (n_pos > 0 and n_neg > 0)
        else None
    )
    auc_or_sep = auroc_ep if auroc_ep is not None else sep_ep
    return {
        "val_win_brier_episode": brier_ep,
        "val_win_auroc_episode": auroc_ep,
        "val_win_sep_episode": sep_ep,
        "val_win_auc_or_sep": auc_or_sep,
        "val_win_ep_n": n_eps,
        "val_win_ep_pos": n_pos,
        "val_win_ep_neg": n_neg,
    }


def unroll_bptt_chunk_minibatch(
    model: Any,
    bptt_chunks: Mapping[str, Any],
    mb_chunk_ids: np.ndarray,
    *,
    wf: Any,
    wt: Any,
    wm: Any,
    wqr: Any,
    wrel_p: Any,
    mp: Any,
    plan_probs_override_t: Optional[Any],
    map_w: int,
    dev: Any,
    use_bf16: bool,
    freeze_backbone: bool,
    unpack_rel_fn: Any,
    autocast_ctx_fn: Any,
    world_len: Optional[Any] = None,
    l_stored: Optional[int] = None,
    checkpoint_world: bool = False,
    checkpoint_world_min_l: int = 0,
) -> Dict[str, Any]:
    """Unroll an R2D2-style contiguous chunk minibatch across `burn_in + bptt_len` turns.

    - `t < burn_in`: runs `encode_world` under `torch.no_grad()` on turn-anchor decisions only
      to refresh stale `mem_state` with current weights (resetting `mem_state = 0` on `turn == 0`).
    - `t >= burn_in`: keeps `mem_state` ATTACHED in the autograd graph so `mem_next` from each
      turn's anchor decision feeds directly as `mem_prev` into turn `t + 1` (matching C++
      `CivFullControlNet.h` once-per-turn `mem_gru` update semantics!).
    - Returns concatenated active-step `(idx, H_w, mem_n, ws_pma, plan_logits, l_world)` plus recurrent
      state drift diagnostics (`mem_drift_sum`, `mem_drift_cnt`, `mem_state_post_burn_in`,
      `mem_state_final`).
    """
    import torch

    cids_np = np.asarray(mb_chunk_ids, dtype=np.int64).reshape(-1)
    b_c = int(cids_np.shape[0])
    burn_in = int(bptt_chunks["burn_in"])
    window_len = int(bptt_chunks["window_len"])
    valid_mask = bptt_chunks["valid_mask"]
    turn_numbers = bptt_chunks["turn_numbers"]
    anchor_decision_idx = bptt_chunks["anchor_decision_idx"]
    turn_dec_offsets = bptt_chunks["turn_dec_offsets"]
    turn_dec_indices = bptt_chunks["turn_dec_indices"]
    chunk_init_dec = bptt_chunks["chunk_init_decision_idx"][cids_np]
    chunk_reset_mem = bptt_chunks["chunk_reset_mem"][cids_np]
    d_mem = int(mp.shape[1])
    l_stored_eff = int(l_stored) if l_stored is not None else int(wf.shape[1])

    # Determine unified active-window world length L_mb so all active H_w_t concatenate cleanly
    if world_len is not None and l_stored_eff > bm.L_WORLD:
        active_dec_parts: List[np.ndarray] = []
        for t_a in range(burn_in, window_len):
            vp_a = np.flatnonzero(valid_mask[cids_np, t_a])
            if vp_a.size == 0:
                continue
            vc_a = cids_np[vp_a]
            os_a = turn_dec_offsets[vc_a, t_a, 0]
            oe_a = turn_dec_offsets[vc_a, t_a, 1]
            for s_i, e_i in zip(os_a.tolist(), oe_a.tolist()):
                if e_i > s_i:
                    active_dec_parts.append(turn_dec_indices[s_i:e_i])
        if active_dec_parts:
            all_act_t = torch.from_numpy(np.concatenate(active_dec_parts, axis=0).astype(np.int64, copy=False)).to(dev)
            l_active_mb = _resolve_mb_world_len(world_len, all_act_t, l_stored_eff)
        else:
            l_active_mb = min(bm.L_WORLD, l_stored_eff)
    else:
        l_active_mb = l_stored_eff

    def _unpack_rel_slice(packed_sub: Any, l_trim: int) -> Any:
        if l_stored_eff == bm.L_WORLD and l_trim == bm.L_WORLD:
            return unpack_rel_fn(packed_sub)
        return _unpack_rel_2bit_varlen_gpu(packed_sub, l_src=l_stored_eff, l_trim=l_trim)

    init_dec_t = torch.from_numpy(chunk_init_dec.astype(np.int64, copy=False)).to(dev)
    reset_t = torch.from_numpy(chunk_reset_mem.astype(np.bool_, copy=False)).to(dev)
    zero_init = torch.zeros((b_c, d_mem), device=dev, dtype=mp.dtype)
    mem_state = torch.where(reset_t.unsqueeze(-1), zero_init, mp.index_select(0, init_dec_t))

    dec_idx_list: List[Any] = []
    h_w_list: List[Any] = []
    mem_n_list: List[Any] = []
    mem_in_list: List[Any] = []
    pma_list: List[Any] = []
    plan_lg_list: List[Any] = []
    mem_drift_sum = 0.0
    mem_drift_cnt = 0
    mem_gap_resync_cnt = 0
    mem_state_post_burn_in: Optional[Any] = None
    prev_valid_turn = np.full((b_c,), -1, dtype=np.int64)
    prev_last_is_post = np.zeros((b_c,), dtype=np.bool_)
    prev_last_mp = torch.zeros((b_c, d_mem), device=dev, dtype=torch.float32)

    # Precompute per-(chunk, turn) internal mp split & last decision in one vectorized device op
    # (zero per-chunk .item() syncs!). Used by Bug #19 + Bug #21 C++-parity turn-mode classification.
    valid_cids_mat = valid_mask[cids_np]  # (b_c, window_len)
    anc_mat_np = np.where(valid_cids_mat, anchor_decision_idx[cids_np], 0).astype(np.int64, copy=False)
    off_e_mat_np = turn_dec_offsets[cids_np, :, 1]
    last_pos_mat_np = np.where(valid_cids_mat & (off_e_mat_np > 0), off_e_mat_np - 1, 0)
    last_dec_mat_np = np.where(valid_cids_mat, turn_dec_indices[last_pos_mat_np], 0).astype(np.int64, copy=False)
    anc_flat_t_all = torch.from_numpy(anc_mat_np.reshape(-1)).to(dev)
    last_flat_t_all = torch.from_numpy(last_dec_mat_np.reshape(-1)).to(dev)
    split_diff_mat = (
        (mp.index_select(0, last_flat_t_all).float() - mp.index_select(0, anc_flat_t_all).float())
        .norm(dim=-1)
        .reshape(b_c, window_len)
        > 1e-2
    )
    has_split_mat_np = split_diff_mat.detach().cpu().numpy() & valid_cids_mat
    chunk_has_any_split_np = has_split_mat_np.any(axis=1)

    for t in range(window_len):
        if t == burn_in:
            # Strict detachment boundary between no-grad burn-in and active BPTT window
            mem_state = mem_state.detach()
            mem_state_post_burn_in = mem_state.detach().float().clone()

        valid_t_np = valid_mask[cids_np, t]
        valid_pos_np = np.flatnonzero(valid_t_np)
        if valid_pos_np.size == 0:
            continue
        valid_cids_np = cids_np[valid_pos_np]
        turns_t_np = turn_numbers[valid_cids_np, t]

        # Strict episode-start / turn == 0 zero-memory reset (out-of-place for autograd safety)
        t0_local = np.flatnonzero(turns_t_np == 0)
        if t0_local.size > 0:
            reset_pos_t = torch.from_numpy(valid_pos_np[t0_local].astype(np.int64, copy=False)).to(dev)
            mem_state = mem_state.index_copy(
                0,
                reset_pos_t,
                torch.zeros((int(t0_local.size), d_mem), device=dev, dtype=mem_state.dtype),
            )

        # Turn-gap resync: when subsampling skipped intermediate turns (cur_turn > prev_turn + 1),
        # C++ stepped mem_gru on unrecorded turns — cleanly resync to stored mp[anchor_dec] so
        # mem_state never drifts across missing turns!
        prev_t_np = prev_valid_turn[valid_pos_np]
        is_gap_local_np = (prev_t_np >= 0) & (turns_t_np > (prev_t_np + 1)) & (turns_t_np != 0)
        gap_local = np.flatnonzero(is_gap_local_np)
        if gap_local.size > 0:
            gap_pos_t = torch.from_numpy(valid_pos_np[gap_local].astype(np.int64, copy=False)).to(dev)
            gap_anc_dec_np = anchor_decision_idx[valid_cids_np[gap_local], t]
            gap_anc_dec_t = torch.from_numpy(gap_anc_dec_np.astype(np.int64, copy=False)).to(dev)
            gap_mem_t = mp.index_select(0, gap_anc_dec_t).detach().to(dtype=mem_state.dtype)
            mem_state = mem_state.index_copy(0, gap_pos_t, gap_mem_t)
            mem_gap_resync_cnt += int(gap_local.size)
        prev_valid_turn[valid_pos_np] = turns_t_np

        valid_pos_t = torch.from_numpy(valid_pos_np.astype(np.int64, copy=False)).to(dev)

        # Bug #19 + Bug #21 Fix (1:1 C++ CivFullControlPlayer.h + CivFullControlNet.h memory parity):
        # In C++, RunFullControlTurnPre unconditionally calls EncodeWorld(isNewTurn=true) committing
        # cache.mem = M_t, and RunFullControlCities unconditionally re-encodes (isNewTurn=false) with
        # cache.mem = M_t:
        #   - Turn 0: CvPlayer::doTurn() does not call TurnPre on Turn 0 -> cache.mem stays 0 all turn.
        #   - Pre+Post turns (~88.9%): internal mp split (M_{t-1} on TurnPre/Diplo -> M_t on Cities/Units).
        #   - Post-only turns (~11.1%): TurnPre/Diplo emitted 0 recorded decisions, so ALL recorded
        #     decisions on turn t (starting with SUB_CITY_CITIZENS) already read M_t!
        #     For consecutive post-only turns (entering with M_{t-1}), we advance mem_state = GRU(anc, M_{t-1})
        #     FIRST (autograd ATTACHED!) and feed live M_t to all rows of turn t — eliminating the 1-turn
        #     cascading lag on consecutive post-only turns while preserving full BPTT gradient flow!
        anc_dec_t_all = torch.from_numpy(anchor_decision_idx[valid_cids_np, t].astype(np.int64, copy=False)).to(dev)
        last_dec_t_all = torch.from_numpy(last_dec_mat_np[valid_pos_np, t].astype(np.int64, copy=False)).to(dev)
        anc_mp_all = mp.index_select(0, anc_dec_t_all).float()
        anc_mp_norm_np = anc_mp_all.norm(dim=-1).detach().cpu().numpy()
        has_split_t_np = has_split_mat_np[valid_pos_np, t]
        chunk_split_t_np = chunk_has_any_split_np[valid_pos_np]

        turn0_nocommit_local_np = (turns_t_np == 0) & (~has_split_t_np) & chunk_split_t_np

        # Detect post-only turns via:
        #   (a) Inductive consecutive rule: prev turn's last row was committed M_{t-1} and mp[anc] != M_{t-1}
        #   (b) Next-turn lookahead eq_next: mp[anc] == mp[next_anc] (catches post-only followed by pre+post)
        #   (c) Chunk-start rule: t == first valid turn of a real 2-phase chunk with no internal split
        is_consec_prev_np = (prev_t_np >= 0) & (turns_t_np == (prev_t_np + 1))
        diff_prev_mp_np = (anc_mp_all - prev_last_mp.index_select(0, valid_pos_t)).norm(dim=-1).detach().cpu().numpy()
        post_by_prev_np = is_consec_prev_np & prev_last_is_post[valid_pos_np] & (diff_prev_mp_np > 1e-2)
        post_by_start_np = (prev_t_np < 0) & chunk_split_t_np
        post_by_next_np = np.zeros((int(valid_pos_np.size),), dtype=np.bool_)
        if t + 1 < window_len:
            next_valid = valid_mask[valid_cids_np, t + 1]
            next_consec = next_valid & (turns_t_np != 0) & (turn_numbers[valid_cids_np, t + 1] == (turns_t_np + 1))
            if bool(np.any(next_consec)):
                nc_idx = np.flatnonzero(next_consec)
                next_anc_t = torch.from_numpy(
                    anchor_decision_idx[valid_cids_np[nc_idx], t + 1].astype(np.int64, copy=False)
                ).to(dev)
                next_mp_f = mp.index_select(0, next_anc_t).float()
                cur_mp_f = anc_mp_all[torch.from_numpy(nc_idx).to(dev)]
                eq_next_np = ((cur_mp_f - next_mp_f).norm(dim=-1) <= 1e-2).detach().cpu().numpy()
                post_by_next_np[nc_idx] = eq_next_np

        post_only_local_np = (
            (turns_t_np != 0)
            & (~has_split_t_np)
            & (anc_mp_norm_np > 1e-2)
            & (post_by_prev_np | post_by_next_np | post_by_start_np)
        )
        # Bug #21 (Reopened Root Cause): In C++ CvPlayer::doTurn(), RunFullControlTurnPre commits
        # M_t = GRU(world_TurnPre, M_{t-1}) BEFORE pLoopCity->doTurn() mutates city pop/builds/units/yields.
        # On post_only turns (~8% of active turns, concentrated in early game T1..T55), TurnPre emitted
        # 0 recorded decisions so world_TurnPre is ABSENT from .fct1 and anc holds post-doCities() world_Cities.
        # Feeding world_Cities into GRU injects 0.30-0.83 L2 phantom drift that cascades across 3-5 turns.
        # Just like turn-gap resync (is_gap_local_np) for unrecorded turns, cleanly resync mem_state to
        # the exact stored M_t = mp[anc] on all post_only turns; 91.5%+ pre+post turns keep unbroken BPTT!
        post_only_resync_np = post_only_local_np
        if bool(np.any(post_only_resync_np)):
            po_r_local = np.flatnonzero(post_only_resync_np)
            po_r_pos_t = torch.from_numpy(valid_pos_np[po_r_local].astype(np.int64, copy=False)).to(dev)
            po_r_anc_t = anc_dec_t_all[torch.from_numpy(po_r_local).to(dev)]
            po_r_mem_t = mp.index_select(0, po_r_anc_t).detach().to(dtype=mem_state.dtype)
            mem_state = mem_state.index_copy(0, po_r_pos_t, po_r_mem_t)
            mem_gap_resync_cnt += int(po_r_local.size)

        if t < burn_in:
            # Advance M_{t-1} -> M_t on pre+post turns; skip post_only (already resynced to M_t)
            # and turn0_nocommit (C++ kept M=0).
            step_local = np.flatnonzero((~post_only_resync_np) & (~turn0_nocommit_local_np))
            if step_local.size > 0:
                step_pos_t = torch.from_numpy(valid_pos_np[step_local].astype(np.int64, copy=False)).to(dev)
                anc_dec_t = anc_dec_t_all[torch.from_numpy(step_local).to(dev)]
                l_burn = _resolve_mb_world_len(world_len, anc_dec_t, l_stored_eff)
                wrel_b = _unpack_rel_slice(wrel_p.index_select(0, anc_dec_t), l_burn)
                ppo_b = (
                    plan_probs_override_t.index_select(0, anc_dec_t)
                    if plan_probs_override_t is not None
                    else None
                )
                with torch.no_grad():
                    with autocast_ctx_fn(dev, use_bf16):
                        _, mem_next_b, _ = model.encode_world(
                            wf.index_select(0, anc_dec_t)[:, :l_burn],
                            wt.index_select(0, anc_dec_t)[:, :l_burn],
                            wm.index_select(0, anc_dec_t)[:, :l_burn],
                            wqr.index_select(0, anc_dec_t)[:, :l_burn],
                            world_rel=wrel_b,
                            mem_prev=mem_state.index_select(0, step_pos_t),
                            map_w=map_w,
                            plan_probs_override=ppo_b,
                            use_sdpa=True,
                        )
                mem_next_det = mem_next_b.detach().to(dtype=mem_state.dtype)
                if int(step_pos_t.shape[0]) == b_c:
                    mem_state = mem_next_det
                else:
                    mem_state = mem_state.index_copy(0, step_pos_t, mem_next_det)
            prev_last_is_post[valid_pos_np] = has_split_t_np | post_only_local_np | turn0_nocommit_local_np
            prev_last_mp = prev_last_mp.index_copy(0, valid_pos_t, mp.index_select(0, last_dec_t_all).float())
            continue

        # Active BPTT turn (t >= burn_in):
        # Phase 1 (pre-reencode rows with M_{t-1}, plus turn0_nocommit rows with 0) ->
        # advance mem_state = M_t (autograd ATTACHED!) ->
        # Phase 2 (mid-turn post-reencode rows + ALL rows of post_only turns with exact M_t!).
        off_s_t = turn_dec_offsets[valid_cids_np, t, 0]
        off_e_t = turn_dec_offsets[valid_cids_np, t, 1]
        cnt_t = off_e_t - off_s_t
        if bool(np.all(cnt_t == 1)) and (not bool(np.any(post_only_local_np))):
            pre_dec_idx_t: Optional[Any] = anc_dec_t_all
            pre_chunk_pos_t: Optional[Any] = valid_pos_t
            adv_local = np.flatnonzero((~post_only_local_np) & (~turn0_nocommit_local_np))
            adv_pos_t = torch.from_numpy(valid_pos_np[adv_local].astype(np.int64, copy=False)).to(dev)
            adv_flat_t = torch.from_numpy(adv_local.astype(np.int64, copy=False)).to(dev)
            post_dec_idx_t: Optional[Any] = None
            post_chunk_pos_t: Optional[Any] = None
        else:
            all_slices: List[np.ndarray] = []
            cpos_slices: List[np.ndarray] = []
            anc_rep_slices: List[np.ndarray] = []
            t0_rep_slices: List[np.ndarray] = []
            po_rep_slices: List[np.ndarray] = []
            anc_flat_all: List[int] = []
            flat_off = 0
            for j_v, (pos_i, os_i, oe_i) in enumerate(zip(valid_pos_np.tolist(), off_s_t.tolist(), off_e_t.tolist())):
                c_i = oe_i - os_i
                decs_j = turn_dec_indices[os_i:oe_i]
                all_slices.append(decs_j)
                cpos_slices.append(np.full((c_i,), pos_i, dtype=np.int64))
                anc_rep_slices.append(np.full((c_i,), int(decs_j[0]), dtype=np.int64))
                t0_rep_slices.append(np.full((c_i,), bool(int(turns_t_np[j_v]) == 0), dtype=np.bool_))
                po_rep_slices.append(np.full((c_i,), bool(post_only_local_np[j_v]), dtype=np.bool_))
                anc_flat_all.append(flat_off)
                flat_off += c_i
            all_dec_t = torch.from_numpy(np.concatenate(all_slices, axis=0).astype(np.int64, copy=False)).to(dev)
            all_cpos_t = torch.from_numpy(np.concatenate(cpos_slices, axis=0).astype(np.int64, copy=False)).to(dev)
            all_anc_t = torch.from_numpy(np.concatenate(anc_rep_slices, axis=0).astype(np.int64, copy=False)).to(dev)
            all_t0_t = torch.from_numpy(np.concatenate(t0_rep_slices, axis=0).astype(np.bool_, copy=False)).to(dev)
            all_po_t = torch.from_numpy(np.concatenate(po_rep_slices, axis=0).astype(np.bool_, copy=False)).to(dev)
            # Vectorized single-kernel pre vs post-reencode classification on device (0 per-chunk syncs!)
            anc_ref_mp = torch.where(
                all_t0_t.unsqueeze(-1),
                torch.zeros((int(all_dec_t.shape[0]), d_mem), device=dev, dtype=torch.float32),
                mp.index_select(0, all_anc_t).float(),
            )
            mp_diff_norm = (mp.index_select(0, all_dec_t).float() - anc_ref_mp).norm(dim=-1)
            is_post_t = (mp_diff_norm > 1e-2) | all_po_t
            # Turn anchors of non-post-only turns are ALWAYS Phase-1 pre-reencode
            non_po_anc_flats = [anc_flat_all[j_v] for j_v in range(len(anc_flat_all)) if not bool(post_only_local_np[j_v])]
            if non_po_anc_flats:
                is_post_t[torch.tensor(non_po_anc_flats, dtype=torch.long, device=dev)] = False
            if bool(is_post_t.any().item()):
                is_pre_t = ~is_post_t
                post_pos_in_all = torch.nonzero(is_post_t, as_tuple=False).reshape(-1)
                post_dec_idx_t = all_dec_t.index_select(0, post_pos_in_all)
                post_chunk_pos_t = all_cpos_t.index_select(0, post_pos_in_all)
                if bool(is_pre_t.any().item()):
                    pre_pos_in_all = torch.nonzero(is_pre_t, as_tuple=False).reshape(-1)
                    pre_dec_idx_t = all_dec_t.index_select(0, pre_pos_in_all)
                    pre_chunk_pos_t = all_cpos_t.index_select(0, pre_pos_in_all)
                    pre_rank_map = torch.cumsum(is_pre_t.long(), dim=0) - 1
                    adv_local = np.flatnonzero((~post_only_local_np) & (~turn0_nocommit_local_np))
                    adv_pos_t = torch.from_numpy(valid_pos_np[adv_local].astype(np.int64, copy=False)).to(dev)
                    anc_orig_adv = torch.tensor([anc_flat_all[int(k)] for k in adv_local.tolist()], dtype=torch.long, device=dev)
                    adv_flat_t = pre_rank_map.index_select(0, anc_orig_adv)
                else:
                    pre_dec_idx_t = None
                    pre_chunk_pos_t = None
                    adv_pos_t = torch.zeros((0,), dtype=torch.long, device=dev)
                    adv_flat_t = torch.zeros((0,), dtype=torch.long, device=dev)
            else:
                pre_dec_idx_t = all_dec_t
                pre_chunk_pos_t = all_cpos_t
                adv_local = np.flatnonzero((~post_only_local_np) & (~turn0_nocommit_local_np))
                adv_pos_t = torch.from_numpy(valid_pos_np[adv_local].astype(np.int64, copy=False)).to(dev)
                adv_flat_t = torch.tensor([anc_flat_all[int(k)] for k in adv_local.tolist()], dtype=torch.long, device=dev)
                post_dec_idx_t = None
                post_chunk_pos_t = None

        def _run_world_phase(p_dec_t: Any, p_cpos_t: Any) -> Tuple[Any, Any, Any]:
            nonlocal mem_drift_sum, mem_drift_cnt
            p_mem_in = mem_state.index_select(0, p_cpos_t)
            with torch.no_grad():
                p_drift = (p_mem_in.detach().float() - mp.index_select(0, p_dec_t).float()).norm(dim=-1)
                mem_drift_sum += float(p_drift.sum().item())
                mem_drift_cnt += int(p_drift.numel())
            p_wrel = _unpack_rel_slice(wrel_p.index_select(0, p_dec_t), l_active_mb)
            p_ppo = (
                plan_probs_override_t.index_select(0, p_dec_t)
                if plan_probs_override_t is not None
                else None
            )
            with autocast_ctx_fn(dev, use_bf16):
                if freeze_backbone:
                    with torch.no_grad():
                        p_hw, p_mn, _ = model.encode_world(
                            wf.index_select(0, p_dec_t)[:, :l_active_mb],
                            wt.index_select(0, p_dec_t)[:, :l_active_mb],
                            wm.index_select(0, p_dec_t)[:, :l_active_mb],
                            wqr.index_select(0, p_dec_t)[:, :l_active_mb],
                            world_rel=p_wrel,
                            mem_prev=p_mem_in,
                            map_w=map_w,
                            plan_probs_override=p_ppo,
                            use_sdpa=True,
                        )
                    p_pma = getattr(model, "_last_pma_summary", None)
                    p_plan_lg = getattr(model, "_last_plan_logits", None)
                elif (
                    bool(checkpoint_world)
                    and int(l_active_mb) >= int(checkpoint_world_min_l or 0)
                    and torch.is_grad_enabled()
                ):
                    # Bug #34: Activation-checkpoint encode_world per turn-phase on <=28 GiB GPUs (e.g. L4)
                    # so single oversized L=192 8-turn chunks (~1400+ rows) never exceed 22 GiB VRAM.
                    wf_s = wf.index_select(0, p_dec_t)[:, :l_active_mb]
                    wt_s = wt.index_select(0, p_dec_t)[:, :l_active_mb]
                    wm_s = wm.index_select(0, p_dec_t)[:, :l_active_mb]
                    wqr_s = wqr.index_select(0, p_dec_t)[:, :l_active_mb]
                    has_ppo = p_ppo is not None
                    pma_box: List[Any] = [None, None]

                    def _enc_world_ckpt(wf_i, wt_i, wm_i, wqr_i, wrel_i, mem_i, *opt_ppo):
                        ppo_i = opt_ppo[0] if opt_ppo else None
                        hw_i, mn_i, _ = model.encode_world(
                            wf_i, wt_i, wm_i, wqr_i,
                            world_rel=wrel_i,
                            mem_prev=mem_i,
                            map_w=map_w,
                            plan_probs_override=ppo_i,
                            use_sdpa=True,
                        )
                        pma_i = getattr(model, "_last_pma_summary", None)
                        plg_i = getattr(model, "_last_plan_logits", None)
                        pma_box[0] = pma_i is not None
                        pma_box[1] = plg_i is not None
                        ret_t = [hw_i, mn_i]
                        if pma_i is not None:
                            ret_t.append(pma_i)
                        if plg_i is not None:
                            ret_t.append(plg_i)
                        return tuple(ret_t)

                    ckpt_args = (wf_s, wt_s, wm_s, wqr_s, p_wrel, p_mem_in, p_ppo) if has_ppo else (wf_s, wt_s, wm_s, wqr_s, p_wrel, p_mem_in)
                    ckpt_out = torch.utils.checkpoint.checkpoint(
                        _enc_world_ckpt, *ckpt_args, use_reentrant=False
                    )
                    p_hw, p_mn = ckpt_out[0], ckpt_out[1]
                    c_pos = 2
                    p_pma = ckpt_out[c_pos] if pma_box[0] else None
                    if pma_box[0]:
                        c_pos += 1
                    p_plan_lg = ckpt_out[c_pos] if pma_box[1] else None
                else:
                    p_hw, p_mn, _ = model.encode_world(
                        wf.index_select(0, p_dec_t)[:, :l_active_mb],
                        wt.index_select(0, p_dec_t)[:, :l_active_mb],
                        wm.index_select(0, p_dec_t)[:, :l_active_mb],
                        wqr.index_select(0, p_dec_t)[:, :l_active_mb],
                        world_rel=p_wrel,
                        mem_prev=p_mem_in,
                        map_w=map_w,
                        plan_probs_override=p_ppo,
                        use_sdpa=True,
                    )
                    p_pma = getattr(model, "_last_pma_summary", None)
                    p_plan_lg = getattr(model, "_last_plan_logits", None)
            dec_idx_list.append(p_dec_t)
            h_w_list.append(p_hw)
            mem_n_list.append(p_mn)
            mem_in_list.append(p_mem_in)
            pma_list.append(p_pma)
            plan_lg_list.append(p_plan_lg)
            return p_hw, p_mn, p_mem_in

        # Phase 1: pre-reencode decisions with M_{t-1}
        if pre_dec_idx_t is not None and pre_chunk_pos_t is not None and int(pre_dec_idx_t.shape[0]) > 0:
            _, mem_n_pre, _ = _run_world_phase(pre_dec_idx_t, pre_chunk_pos_t)

            # Advance turn-level mem_state ONCE per turn from turn-anchor decisions (autograd ATTACHED!)
            if int(adv_pos_t.shape[0]) > 0:
                mem_next_anchors = mem_n_pre.index_select(0, adv_flat_t).to(dtype=mem_state.dtype)
                if int(adv_pos_t.shape[0]) == b_c:
                    mem_state = mem_next_anchors
                else:
                    mem_state = mem_state.index_copy(0, adv_pos_t, mem_next_anchors)

        # Phase 2: mid-turn post-reencode + post-only decisions with live M_t (autograd ATTACHED through mem_state!)
        if post_dec_idx_t is not None and post_chunk_pos_t is not None and int(post_dec_idx_t.shape[0]) > 0:
            _run_world_phase(post_dec_idx_t, post_chunk_pos_t)

        prev_last_is_post[valid_pos_np] = has_split_t_np | post_only_local_np | turn0_nocommit_local_np
        prev_last_mp = prev_last_mp.index_copy(0, valid_pos_t, mp.index_select(0, last_dec_t_all).float())

    if mem_state_post_burn_in is None:
        mem_state_post_burn_in = mem_state.detach().float().clone()

    idx_out = torch.cat(dec_idx_list, dim=0)
    h_w_out = torch.cat(h_w_list, dim=0)
    mem_n_out = torch.cat(mem_n_list, dim=0)
    mem_in_out = torch.cat(mem_in_list, dim=0)
    mp_active_f = mp.index_select(0, idx_out).detach().float()
    mem_drift_mse = ((mem_in_out.float() - mp_active_f) ** 2).mean()
    ws_pma_out = torch.cat(pma_list, dim=0) if all(x is not None for x in pma_list) else None
    plan_lg_out = torch.cat(plan_lg_list, dim=0) if all(x is not None for x in plan_lg_list) else None
    return {
        "idx": idx_out,
        "H_w": h_w_out,
        "mem_n": mem_n_out,
        "mem_in": mem_in_out,
        "mem_drift_mse": mem_drift_mse,
        "mem_gap_resync_cnt": mem_gap_resync_cnt,
        "ws_pma": ws_pma_out,
        "plan_logits": plan_lg_out,
        "l_world": l_active_mb,
        "mem_drift_sum": mem_drift_sum,
        "mem_drift_cnt": mem_drift_cnt,
        "mem_state_post_burn_in": mem_state_post_burn_in,
        "mem_state_final": mem_state,
    }


def _join_rl_shards(shards: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """Join aligned columns without duplicating an already merged actor batch."""
    arrays: Dict[str, List[np.ndarray]] = {}
    for shard in shards:
        if "source_seed" not in shard and "seed" in shard:
            arrays.setdefault("source_seed", []).append(shard["seed"])
        for key, value in shard.items():
            arrays.setdefault(key, []).append(value)
    if "behavior_macro_eps" in arrays and len(arrays["behavior_macro_eps"]) != len(shards):
        raise ValueError("Mixed shards with missing behavior_macro_eps provenance")
    rows = sum(map(len, arrays["sub_id"]))
    return {k: parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
            for k, parts in arrays.items() if sum(map(len, parts)) == rows}


class _HostTensor:
    """Stage an oversized host tensor by minibatch to prevent GPU VRAM OOM."""
    def __init__(self, tensor, device, dtype=None):
        self.tensor = tensor
        self.device = device
        self.dtype = dtype if dtype is not None else tensor.dtype
        self.shape = tensor.shape
        self.ndim = tensor.ndim
        self.nbytes = tensor.nbytes

    def _cpu_key(self, key):
        if isinstance(key, tuple):
            return tuple(k.cpu() if hasattr(k, "cpu") else k for k in key)
        return key.cpu() if hasattr(key, "cpu") else key

    def __getitem__(self, key):
        out = self.tensor[self._cpu_key(key)]
        return out.to(self.device, dtype=self.dtype)

    def index_select(self, dim, idx):
        out = self.tensor.index_select(dim, idx.cpu() if hasattr(idx, "cpu") else idx)
        return out.to(self.device, dtype=self.dtype)


class _HostRelations(_HostTensor):
    """Stage only requested packed rows when the full relation table cannot fit."""
    def __init__(self, packed, device):
        super().__init__(packed, device, dtype=packed.dtype)
        self.packed = packed


def build_pbrs_turn_snapshots(
    data: Mapping[str, np.ndarray],
    fidx: np.ndarray,
    *,
    wf: Any,
    wt: Any,
    wm: Any,
    wqr: Any,
    wrel_p: Any,
    mp: Any,
    pbrs_dw: int,
) -> Dict[str, np.ndarray]:
    """Extract per-turn world snapshots for frozen PBRS critic inference (Bug #351).

    `cmd_train` pops large world/memory arrays out of `data` into GPU tensors or
    `_HostTensor`/`_HostRelations` wrappers (potentially `torch.bfloat16`) before
    PBRS runs. Reconstructs the exact NumPy snapshot dict expected by
    `fc_train_value_critic._predict_all` safely across CPU/CUDA/bfloat16/HostTensor
    and `d_world_in=32 -> pbrs_dw=24` slicing.
    """
    import torch

    fidx_np = np.asarray(fidx, dtype=np.int64)
    fidx_cpu = torch.from_numpy(fidx_np)

    def _take_np(src: Any, *, as_float32: bool = False, slice_last: Optional[int] = None) -> np.ndarray:
        if isinstance(src, _HostTensor):
            t = src.tensor[fidx_cpu]
        elif isinstance(src, torch.Tensor):
            idx_t = fidx_cpu.to(device=src.device) if src.device.type != "cpu" else fidx_cpu
            t = src[idx_t]
        else:
            arr = np.asarray(src)[fidx_np]
            if slice_last is not None and arr.ndim >= 1 and arr.shape[-1] > slice_last:
                arr = arr[..., :slice_last]
            return arr.astype(np.float32, copy=False) if as_float32 else arr
        if slice_last is not None and t.ndim >= 1 and int(t.shape[-1]) > slice_last:
            t = t[..., :slice_last]
        if as_float32 or t.dtype == torch.bfloat16:
            t = t.to(dtype=torch.float32)
        return t.detach().cpu().numpy()

    snaps: Dict[str, np.ndarray] = {
        "world_feat": _take_np(wf, as_float32=True, slice_last=int(pbrs_dw)),
        "world_type": _take_np(wt),
        "world_mask": _take_np(wm),
        "world_hex_qr": _take_np(wqr),
        "world_rel_packed": _take_np(wrel_p),
        "mem_prev": _take_np(mp, as_float32=True),
        "turn": np.asarray(data["turn"][fidx_np]),
        "diff_id": (
            np.asarray(data["diff_id"][fidx_np])
            if "diff_id" in data
            else np.zeros((len(fidx_np),), dtype=np.int64)
        ),
    }
    for opt_k in ("world_len", "map_w"):
        if opt_k in data:
            snaps[opt_k] = np.asarray(data[opt_k][fidx_np])
    return snaps


def cmd_train(args: argparse.Namespace) -> int:
    import torch
    import torch.nn.functional as F
    from civ_ai.civ5.models.pure_civformer import PureCivFormer, export_cvfc_binary, hl_gauss_loss, load_cvfc_binary
    from civ_ai.civ5.training.fc_gpu_rl_trainer import (
        RealBNWPreservationBank,
        _autocast_ctx,
        _unpack_rel_2bit_gpu,
        freeze_unused_bc_aux_heads,
        freeze_world_backbone,
    )
    from fc_space_imitation_train import SpaceDemoTensorBank

    torch.manual_seed(args.seed)
    require_cuda = bool(getattr(args, "require_cuda", False)) or str(
        os.environ.get("CIV5_REQUIRE_CUDA", "")
    ).strip().lower() in {"1", "true", "yes"}
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError(
            "[bnw-rl-train] CUDA required (--require-cuda / CIV5_REQUIRE_CUDA=1) but "
            "torch.cuda.is_available() is False; refusing silent CPU fallback "
            "(check nvidia-smi / NVIDIA kernel module)"
        )
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda"

    model = load_cvfc_binary(args.init_cvfc, device=dev)
    assert isinstance(model, PureCivFormer)
    model.use_sdpa = True
    req_v_win_min = float(getattr(args, "v_win_min", DEFAULT_RL_V_WIN_MIN))
    req_v_win_max = float(getattr(args, "v_win_max", DEFAULT_RL_V_WIN_MAX))
    if hasattr(model.training_heads, "configure_v_win_range"):
        model.training_heads.configure_v_win_range(req_v_win_min, req_v_win_max)

    # Load persistent critic & aux heads sidecar if provided or sibling `<init_cvfc>.critic.pt` exists
    init_sidecar_arg = str(getattr(args, "init_critic_sidecar", "") or "").strip()
    auto_sidecar = critic_sidecar_path(args.init_cvfc)
    init_sidecar_path: Optional[Path] = None
    if init_sidecar_arg:
        cand_sc = Path(init_sidecar_arg)
        if not cand_sc.is_file():
            raise FileNotFoundError(f"--init-critic-sidecar not found: {cand_sc}")
        init_sidecar_path = cand_sc
    elif auto_sidecar.is_file():
        init_sidecar_path = auto_sidecar
    critic_sidecar_info: Dict[str, Any] = {"loaded": False, "path": None}
    if init_sidecar_path is not None:
        critic_sidecar_info = load_critic_sidecar(
            model,
            init_sidecar_path,
            device=dev,
            requested_v_win_min=req_v_win_min,
            requested_v_win_max=req_v_win_max,
        )
        print(
            f"[bnw-rl-train] Loaded critic sidecar={init_sidecar_path} "
            f"(v_win=[{critic_sidecar_info['v_win_min']}, {critic_sidecar_info['v_win_max']}], "
            f"range_preserved={critic_sidecar_info.get('range_preserved', False)})",
            flush=True,
        )
    v_win_min_eff = float(
        getattr(model.training_heads, "v_win_min", float(model.training_heads.win_supports[0].item()))
    )
    v_win_max_eff = float(
        getattr(model.training_heads, "v_win_max", float(model.training_heads.win_supports[-1].item()))
    )

    freeze_unused_bc_aux_heads(model)
    # Keep cap_risk_20t_head frozen during critic warm-fit (unfrozen below if --cap-risk-aux-coef > 0)
    if hasattr(model.training_heads, "cap_risk_20t_head"):
        for p in model.training_heads.cap_risk_20t_head.parameters():
            p.requires_grad_(False)
    if args.freeze_backbone:
        freeze_world_backbone(model)

    anchor_info = resolve_trust_region_anchor(
        getattr(args, "anchor_mode", "frozen_ref"),
        init_cvfc=args.init_cvfc,
        ref_cvfc=(args.ref_cvfc or None),
        prev_cvfc=(getattr(args, "prev_cvfc", "") or None),
    )
    resolved_anchor_mode = str(anchor_info["anchor_mode"])
    is_dual_anchor = resolved_anchor_mode == "dual_anchor"
    ref_path = str(anchor_info["effective_anchor_path"])
    same_ref_as_init = bool(anchor_info["same_anchor_as_init"])
    frozen_anchor_path = (
        str(anchor_info["frozen_anchor_path"])
        if anchor_info.get("frozen_anchor_path") is not None
        else ref_path
    )
    same_frozen_as_init = bool(anchor_info["same_frozen_as_init"]) if is_dual_anchor else same_ref_as_init
    # Under dual_anchor, ref_model holds the frozen Arm D anchor (reusing existing ref_logits_anchor buffer
    # with zero extra VRAM); under frozen_ref/moving_prev, ref_model holds effective_anchor_path as before.
    ref_model_path = frozen_anchor_path if is_dual_anchor else ref_path
    ref_model = load_cvfc_binary(ref_model_path, device=dev).eval()
    ref_model.use_sdpa = True
    for p in ref_model.parameters():
        p.requires_grad_(False)
    moving_ref_model: Optional[PureCivFormer] = None
    if is_dual_anchor and not same_ref_as_init:
        moving_ref_model = load_cvfc_binary(ref_path, device=dev).eval()
        moving_ref_model.use_sdpa = True
        for p in moving_ref_model.parameters():
            p.requires_grad_(False)
    if is_dual_anchor:
        print(
            f"[bnw-rl-train] anchor_mode={resolved_anchor_mode} moving_anchor={ref_path} "
            f"(same_as_init={same_ref_as_init}) frozen_anchor={frozen_anchor_path} "
            f"(same_frozen_as_init={same_frozen_as_init})",
            flush=True,
        )
    else:
        print(
            f"[bnw-rl-train] anchor_mode={resolved_anchor_mode} effective_anchor={ref_path} "
            f"(same_as_init={same_ref_as_init})",
            flush=True,
        )

    # Load one or more collected real-BNW RL `.npz` batches
    batch_paths = [Path(p.strip()) for p in args.rl_batch.split(",") if p.strip()]
    raw_shards: List[Dict[str, np.ndarray]] = []
    for bp in batch_paths:
        with np.load(bp) as z:
            shard = {k: z[k] for k in z.files}
            n_bp = int(shard["sub_id"].shape[0])
            if "diff_id" not in shard:
                shard["diff_id"] = np.zeros((n_bp,), dtype=np.uint8)
            if "world_len" not in shard:
                shard["world_len"] = np.full((n_bp,), int(shard["world_feat"].shape[1]), dtype=np.int16)
            raw_shards.append(shard)
    if any(("cap_risk_20t_label" in s and "cap_risk_20t_valid" in s) for s in raw_shards):
        for s in raw_shards:
            n_bp = int(s["sub_id"].shape[0])
            if "cap_risk_20t_label" not in s or "cap_risk_20t_valid" not in s:
                s["cap_risk_20t_label"] = np.full((n_bp,), -1.0, dtype=np.float32)
                s["cap_risk_20t_valid"] = np.zeros((n_bp,), dtype=np.bool_)
    if any(("behavior_temp" in s) for s in raw_shards):
        for s in raw_shards:
            n_bp = int(s["sub_id"].shape[0])
            if "behavior_temp" not in s:
                s["behavior_temp"] = np.ones((n_bp,), dtype=np.float32)
    # Harmonize variable world_len / K across multi-VM shards before concatenation
    if raw_shards:
        global_l_max = max(int(s["world_feat"].shape[1]) for s in raw_shards)
        global_k_max = max(int(s["cand_feat"].shape[1]) for s in raw_shards)
        for s in raw_shards:
            n_bp = int(s["sub_id"].shape[0])
            l_s = int(s["world_feat"].shape[1])
            if l_s < global_l_max:
                wf_p = np.zeros((n_bp, global_l_max, int(s["world_feat"].shape[2])), dtype=s["world_feat"].dtype)
                wf_p[:, :l_s] = s["world_feat"]
                s["world_feat"] = wf_p
                wt_p = np.zeros((n_bp, global_l_max), dtype=s["world_type"].dtype)
                wt_p[:, :l_s] = s["world_type"]
                s["world_type"] = wt_p
                wm_p = np.zeros((n_bp, global_l_max), dtype=np.bool_)
                wm_p[:, :l_s] = s["world_mask"]
                s["world_mask"] = wm_p
                wqr_p = np.full((n_bp, global_l_max, 2), -1, dtype=np.int16)
                wqr_p[:, :l_s] = s["world_hex_qr"]
                s["world_hex_qr"] = wqr_p
                dst_rel_bytes = (global_l_max * global_l_max + 3) // 4
                wrel_new = np.empty((n_bp, dst_rel_bytes), dtype=np.uint8)
                src_rel = s["world_rel_packed"]
                for ri in range(n_bp):
                    wrel_new[ri] = _pad_rel_packed_2bit(src_rel[ri], l_s, global_l_max)
                s["world_rel_packed"] = wrel_new
            k_s = int(s["cand_feat"].shape[1])
            if k_s < global_k_max:
                cf_p = np.zeros((n_bp, global_k_max, int(s["cand_feat"].shape[2])), dtype=s["cand_feat"].dtype)
                cf_p[:, :k_s] = s["cand_feat"]
                s["cand_feat"] = cf_p
                cv_p = np.zeros((n_bp, global_k_max), dtype=s["cand_verb"].dtype)
                cv_p[:, :k_s] = s["cand_verb"]
                s["cand_verb"] = cv_p
                cp_p = np.full((n_bp, global_k_max), -1, dtype=np.int16)
                cp_p[:, :k_s] = s["cand_ptr"].astype(np.int16, copy=False)
                s["cand_ptr"] = cp_p
                cr_p = np.zeros((n_bp, global_k_max, 2), dtype=s["cand_rel_qr"].dtype)
                cr_p[:, :k_s] = s["cand_rel_qr"]
                s["cand_rel_qr"] = cr_p
                cm_p = np.zeros((n_bp, global_k_max), dtype=np.bool_)
                cm_p[:, :k_s] = s["cand_mask"]
                s["cand_mask"] = cm_p
            else:
                s["cand_ptr"] = s["cand_ptr"].astype(np.int16, copy=False)
    data = _join_rl_shards(raw_shards)
    del raw_shards
    N = int(data["sub_id"].shape[0])
    feat_dt = torch.bfloat16 if use_bf16 else torch.float32
    emp_wf0_np = np.ascontiguousarray(data["world_feat"][:, 0, :])
    data["world_feat_emp"] = emp_wf0_np

    wf_cpu = torch.from_numpy(data.pop("world_feat"))
    if dev.type == "cuda" and wf_cpu.nbytes > torch.cuda.mem_get_info(dev)[0] // 3:
        print(f"[bnw-rl-train] staging {wf_cpu.nbytes} bytes of world_feat by minibatch", flush=True)
        wf = _HostTensor(wf_cpu, dev, dtype=feat_dt)
    else:
        wf = wf_cpu.to(dev, dtype=feat_dt)
        del wf_cpu
    wt = torch.from_numpy(data.pop("world_type").astype(np.uint8, copy=False)).to(dev)
    wm = torch.from_numpy(data.pop("world_mask").astype(np.bool_, copy=False)).to(dev)
    wqr = torch.from_numpy(data.pop("world_hex_qr").astype(np.int16, copy=False)).to(dev)
    packed = torch.from_numpy(data.pop("world_rel_packed").astype(np.uint8, copy=False))
    # At 2.1M decisions the packed relations alone take 18 GiB. Allow for
    # candidates, anchors and training activations on a 40 GiB A100.
    if dev.type == "cuda" and packed.nbytes > torch.cuda.mem_get_info(dev)[0] // 3:
        print(f"[bnw-rl-train] staging {packed.nbytes} bytes of relations by minibatch", flush=True)
        wrel_p = _HostRelations(packed, dev)
    else:
        wrel_p = packed.to(dev)
        del packed
    l_world_stored = int(wf.shape[1])
    world_len_t: Optional[torch.Tensor] = (
        torch.from_numpy(data["world_len"].astype(np.int16, copy=False)).to(dev)
        if "world_len" in data
        else None
    )
    mp = torch.from_numpy(data.pop("mem_prev")).to(dev, dtype=feat_dt)
    af = torch.from_numpy(data.pop("act_feat")).to(dev, dtype=feat_dt)
    aqr = torch.from_numpy(data.pop("act_qr").astype(np.int16, copy=False)).to(dev)
    sid = torch.from_numpy(data["sub_id"].astype(np.uint8, copy=False)).to(dev)
    cf = torch.from_numpy(data.pop("cand_feat")).to(dev, dtype=feat_dt)
    cv = torch.from_numpy(data.pop("cand_verb").astype(np.uint8, copy=False)).to(dev)
    cp = torch.from_numpy(data.pop("cand_ptr").astype(np.int16, copy=False)).to(dev)
    cr = torch.from_numpy(data.pop("cand_rel_qr").astype(np.int16, copy=False)).to(dev)
    cm = torch.from_numpy(data.pop("cand_mask").astype(np.bool_, copy=False)).to(dev)
    act = torch.from_numpy(data["chosen_idx"].astype(np.int64, copy=False)).to(dev)
    import gc
    gc.collect()
    mc_returns_t = torch.from_numpy(data["returns"].astype(np.float32, copy=False)).to(dev)
    ret = mc_returns_t
    diff_id = (
        torch.from_numpy(data["diff_id"].astype(np.int64, copy=False)).to(dev)
        if "diff_id" in data
        else torch.zeros((N,), dtype=torch.int64, device=dev)
    )
    mw_arr = data["map_w"].astype(np.int64) if "map_w" in data else np.full((N,), 66, dtype=np.int64)
    map_w = int(np.bincount(np.maximum(mw_arr, 0)).argmax()) if N > 0 else 66

    # PPO optimizes the same mixture that sampled actions. Preserve the explicitly
    # off-policy target for CISPO and the unregularized imitation target for AWR.
    eps_t = macro_uniform_eps(data, sid) if args.loss == "ppo" else None

    # Validate exact behavior old_logp BEFORE precompute when --use-behavior-logp is requested
    beh_lp_t: Optional[torch.Tensor] = None
    beh_valid_t: Optional[torch.Tensor] = None
    beh_logp_stats: Optional[Dict[str, Any]] = None
    if args.use_behavior_logp:
        beh_logp_stats = validate_behavior_old_logp(data, cand_mask=data.get("cand_mask"))
        beh_lp_t, beh_valid_t = extract_behavior_old_logp(data, N, device=dev)
        if beh_lp_t is None or beh_valid_t is None or not bool(beh_valid_t.all().item()):
            raise ValueError("behavior old_logp failed extract_behavior_old_logp finite/domain check")

    behavior_temp_t: Optional[torch.Tensor] = None
    has_behavior_temp = False
    behavior_temp_mean = 1.0
    if "behavior_temp" in data:
        bt_raw = np.asarray(data["behavior_temp"], dtype=np.float32).reshape(N)
        bt_valid = np.isfinite(bt_raw) & (bt_raw > 1e-4)
        bt_clean = np.where(bt_valid, bt_raw, 1.0).astype(np.float32, copy=False)
        behavior_temp_t = torch.from_numpy(bt_clean).to(dev)
        has_behavior_temp = bool(bt_valid.any())
        behavior_temp_mean = float(bt_clean.mean()) if N > 0 else 1.0

    # Map-grouped (by seed), outcome-stratified train/val split BEFORE critic warm-fit (ZERO val map leak!)
    val_frac = float(getattr(args, "val_frac", 0.0))
    train_idx_t = torch.arange(N, dtype=torch.long, device=dev)
    val_idx_t: Optional[torch.Tensor] = None
    outcome_key_early = next((k for k in ("official_outcome", "outcome", "won") if k in data), None)
    val_split_info: Dict[str, Any] = {
        "val_n_seeds": 0,
        "train_n_seeds": int(np.unique(data["seed"]).size) if "seed" in data else N,
        "val_pos_seeds": 0,
        "val_neg_seeds": 0,
        "stratified": False,
    }
    if 0.0 < val_frac < 0.5:
        seeds_np = validation_openings(data, N)
        tr_np, va_np, val_split_info = build_stratified_seed_val_split(
            seeds_np,
            val_frac=val_frac,
            rng_seed=int(args.seed),
            official_outcome=(data[outcome_key_early] if outcome_key_early is not None else None),
            returns=data["returns"],
            diff_ids=(data["diff_id"].astype(np.int64, copy=False) if "diff_id" in data else None),
        )
        if int(va_np.size) > 0:
            train_idx_t = torch.from_numpy(tr_np.astype(np.int64)).to(dev)
            val_idx_t = torch.from_numpy(va_np.astype(np.int64)).to(dev)
            print(
                f"[bnw-rl-train] Stratified map-grouped split: train={len(tr_np)} "
                f"({val_split_info['train_n_seeds']} seeds), val={len(va_np)} "
                f"({val_split_info['val_n_seeds']} seeds: pos={val_split_info['val_pos_seeds']}, "
                f"neg={val_split_info['val_neg_seeds']}, stratified={val_split_info['stratified']})",
                flush=True,
            )

    requested_plan_pg_coef = float(getattr(args, "plan_pg_coef", 0.0))
    if not math.isfinite(requested_plan_pg_coef) or requested_plan_pg_coef < 0:
        raise ValueError("--plan-pg-coef must be finite and nonnegative")
    plan_pg_disabled_reason = None
    commitments = None
    if requested_plan_pg_coef > 0:
        if args.freeze_backbone:
            plan_pg_disabled_reason = "frozen_backbone"
        elif getattr(args, "plan_pg_smdp", False) and not {"turn_reward", "done", "turn"} <= data.keys():
            plan_pg_disabled_reason = "missing_smdp_inputs"
        else:
            commitments = logged_plan_commitments(data, N, bm.N_PLANS, dev)
            if commitments is None:
                plan_pg_disabled_reason = "missing_or_invalid_sampled_plan_idx_or_plan_behavior_logp"
    if plan_pg_disabled_reason:
        raise ValueError(f"Cannot apply --plan-pg-coef: {plan_pg_disabled_reason}")
    old_plan_idx, old_plan_lp = commitments if commitments is not None else (None, None)
    plan_pg_active = commitments is not None
    plan_pg_coef = requested_plan_pg_coef if plan_pg_active else 0.0
    plan_pg_smdp = bool(getattr(args, "plan_pg_smdp", False)) and plan_pg_active
    plan_commit_interval = max(1, int(getattr(args, "plan_commit_interval", 10)))
    plan_smdp_lambda = float(getattr(args, "plan_smdp_lambda", 0.0))
    compute_plan_pg_loss_fn: Optional[Any] = None
    compute_smdp_plan_advantages_fn: Optional[Any] = None
    if plan_pg_active:
        from civ_ai.civ5.models.recurrent_plan import (
            compute_plan_pg_loss as compute_plan_pg_loss_fn,
            compute_smdp_plan_advantages as compute_smdp_plan_advantages_fn,
        )

    batch_plan_probs_np: Optional[np.ndarray] = None
    plan_probs_override_t: Optional[torch.Tensor] = None
    plan_probs_override_frac: float = 0.0
    if "plan_probs" in data:
        pp_raw = np.asarray(data["plan_probs"], dtype=np.float32)
        if pp_raw.ndim == 2 and pp_raw.shape[0] == N and pp_raw.shape[1] == bm.N_PLANS:
            batch_plan_probs_np = pp_raw
            pp_sum = pp_raw.sum(axis=-1)
            pp_ok = (
                np.all(np.isfinite(pp_raw), axis=-1)
                & (pp_raw.min(axis=-1) >= -1e-4)
                & (pp_sum > 0.5)
                & (pp_sum < 1.5)
            )
            if bool(pp_ok.any()):
                plan_probs_override_frac = float(pp_ok.mean())
                pp_clean = np.where(
                    pp_ok[:, None],
                    np.clip(pp_raw, 0.0, None) / np.maximum(pp_sum[:, None], 1e-8),
                    0.0,
                ).astype(np.float32, copy=False)
                plan_probs_override_t = torch.from_numpy(pp_clean).to(dev)

    # Recompute exact init-policy log_prob, anchor reference logits/log_prob, and baseline V(s)
    init_old_lp = torch.empty((N,), dtype=torch.float32, device=dev)
    ref_chosen_lp = torch.empty((N,), dtype=torch.float32, device=dev)
    old_val = torch.empty((N,), dtype=torch.float32, device=dev)
    ref_logits_anchor = torch.empty((N, int(cm.shape[1])), dtype=torch.float16, device=dev)
    require_parity = bool(getattr(args, "require_replay_parity", False))
    step0_ema_rows = torch.empty_like(init_old_lp) if require_parity else None
    old_logits_ref: Optional[torch.Tensor] = (
        torch.empty((N, int(cm.shape[1])), dtype=torch.float16, device=dev)
        if (args.ema_kl_coef > 0.0 or is_dual_anchor or require_parity)
        else None
    )
    model.eval()
    with torch.no_grad():
        for s in range(0, N, 512):
            e = min(N, s + 512)
            sl = slice(s, e)
            l_mb = _resolve_mb_world_len(world_len_t, sl, l_world_stored)
            wrel = _unpack_rel_2bit_varlen_gpu(wrel_p[sl], l_src=l_world_stored, l_trim=l_mb)
            ppo_se = plan_probs_override_t[sl] if plan_probs_override_t is not None else None
            H_w, mem_n, _ = model.encode_world(
                wf[sl, :l_mb].float(), wt[sl, :l_mb], wm[sl, :l_mb], wqr[sl, :l_mb],
                world_rel=wrel, mem_prev=mp[sl].float(), map_w=map_w,
                plan_probs_override=ppo_se, use_sdpa=True,
            )
            lg = model.score_actions(
                H_w, wm[sl, :l_mb], wqr[sl, :l_mb], af[sl].float(), aqr[sl], sid[sl],
                cf[sl].float(), cv[sl], cp[sl], cr[sl], cm[sl], map_w=map_w, use_sdpa=True,
            ).float()
            lg_fp16 = lg.clamp(-1e3, 1e3).to(torch.float16)
            lp_all = F.log_softmax(lg.masked_fill(~cm[sl], -1e9), dim=-1)
            init_lp_s = lp_all.gather(1, act[sl].unsqueeze(1)).squeeze(1)
            bt_se = behavior_temp_t[sl] if behavior_temp_t is not None else None
            init_old_lp[sl] = compute_behavior_log_probs(lg, cm[sl], act[sl], bt_se, eps_t[sl] if eps_t is not None else None)
            if is_dual_anchor:
                # Dual-anchor reuses the two existing FP16 logit buffers with ZERO extra VRAM:
                #   old_logits_ref    <- moving pi_{k-1} anchor (prev_cvfc or init_cvfc)
                #   ref_logits_anchor <- frozen Arm D pi_0 anchor (ref_cvfc or init_cvfc)
                if same_ref_as_init or moving_ref_model is None:
                    assert old_logits_ref is not None
                    old_logits_ref[sl] = lg_fp16
                    ref_chosen_lp[sl] = init_lp_s
                else:
                    H_mov, _, _ = moving_ref_model.encode_world(
                        wf[sl, :l_mb].float(), wt[sl, :l_mb], wm[sl, :l_mb], wqr[sl, :l_mb],
                        world_rel=wrel, mem_prev=mp[sl].float(), map_w=map_w,
                        plan_probs_override=ppo_se, use_sdpa=True,
                    )
                    lg_mov = moving_ref_model.score_actions(
                        H_mov, wm[sl, :l_mb], wqr[sl, :l_mb], af[sl].float(), aqr[sl], sid[sl],
                        cf[sl].float(), cv[sl], cp[sl], cr[sl], cm[sl], map_w=map_w, use_sdpa=True,
                    ).float()
                    assert old_logits_ref is not None
                    old_logits_ref[sl] = lg_mov.clamp(-1e3, 1e3).to(torch.float16)
                    mov_lp_all = F.log_softmax(lg_mov.masked_fill(~cm[sl], -1e9), dim=-1)
                    ref_chosen_lp[sl] = mov_lp_all.gather(1, act[sl].unsqueeze(1)).squeeze(1)
                if same_frozen_as_init:
                    ref_logits_anchor[sl] = lg_fp16
                else:
                    H_ref, _, _ = ref_model.encode_world(
                        wf[sl, :l_mb].float(), wt[sl, :l_mb], wm[sl, :l_mb], wqr[sl, :l_mb],
                        world_rel=wrel, mem_prev=mp[sl].float(), map_w=map_w,
                        plan_probs_override=ppo_se, use_sdpa=True,
                    )
                    lg_ref = ref_model.score_actions(
                        H_ref, wm[sl, :l_mb], wqr[sl, :l_mb], af[sl].float(), aqr[sl], sid[sl],
                        cf[sl].float(), cv[sl], cp[sl], cr[sl], cm[sl], map_w=map_w, use_sdpa=True,
                    ).float()
                    ref_logits_anchor[sl] = lg_ref.clamp(-1e3, 1e3).to(torch.float16)
            else:
                if old_logits_ref is not None:
                    old_logits_ref[sl] = lg_fp16
                if same_ref_as_init:
                    ref_logits_anchor[sl] = lg_fp16
                    ref_chosen_lp[sl] = init_lp_s
                else:
                    H_ref, _, _ = ref_model.encode_world(
                        wf[sl, :l_mb].float(), wt[sl, :l_mb], wm[sl, :l_mb], wqr[sl, :l_mb],
                        world_rel=wrel, mem_prev=mp[sl].float(), map_w=map_w,
                        plan_probs_override=ppo_se, use_sdpa=True,
                    )
                    lg_ref = ref_model.score_actions(
                        H_ref, wm[sl, :l_mb], wqr[sl, :l_mb], af[sl].float(), aqr[sl], sid[sl],
                        cf[sl].float(), cv[sl], cp[sl], cr[sl], cm[sl], map_w=map_w, use_sdpa=True,
                    ).float()
                    ref_logits_anchor[sl] = lg_ref.clamp(-1e3, 1e3).to(torch.float16)
                    ref_lp_all = F.log_softmax(lg_ref.masked_fill(~cm[sl], -1e9), dim=-1)
                    ref_chosen_lp[sl] = ref_lp_all.gather(1, act[sl].unsqueeze(1)).squeeze(1)
            if step0_ema_rows is not None:
                # Symmetric KL against the actual moving anchor, before any optimizer step.
                ref_lp = F.log_softmax(old_logits_ref[sl].float().masked_fill(~cm[sl], -1e9), dim=-1)
                step0_ema_rows[sl] = 0.5 * ((lp_all.exp() - ref_lp.exp()) * (lp_all - ref_lp)).sum(-1)
            cr_out = model.compute_critic_and_aux(
                H_w, wm[sl, :l_mb], mem_n, rl_critic_only=True,
                world_summary=getattr(model, "_last_pma_summary", None),
            )
            old_val[sl] = cr_out["v_win"].float()
    if moving_ref_model is not None:
        del moving_ref_model

    if args.use_behavior_logp:
        old_lp, old_lp_source, beh_lp_frac = merge_behavior_and_init_logp(init_old_lp, beh_lp_t, beh_valid_t)
    else:
        old_lp, old_lp_source, beh_lp_frac = init_old_lp, "init_model_recomputed", 0.0

    # Exact Step-0 (pre-update) PPO ratio parity diagnostic on train split
    _raw_rho_bar_init = getattr(args, "vtrace_rho_bar", None)
    if _raw_rho_bar_init is not None:
        eff_rho_bar_init = float(_raw_rho_bar_init) if float(_raw_rho_bar_init) > 0.0 else None
    else:
        eff_rho_bar_init = 1.2 if args.use_behavior_logp else None
    with torch.no_grad():
        s0_is = compute_clipped_is_ratio(
            init_old_lp[train_idx_t],
            old_lp[train_idx_t],
            clip_eps=float(args.clip_eps),
            rho_bar=eff_rho_bar_init,
        )
        step0_approx_kl = float((s0_is["log_ratio"].expm1() - s0_is["log_ratio"]).mean().item())
        step0_clip_fraction = float(((s0_is["ratio"] - 1.0).abs() > float(args.clip_eps)).float().mean().item())
    print(
        f"[bnw-rl-train] step0_parity: approx_kl={step0_approx_kl:.6f} clip_fraction={step0_clip_fraction:.5f} "
        f"has_behavior_temp={has_behavior_temp} mean_temp={behavior_temp_mean:.3f} "
        f"plan_override_frac={plan_probs_override_frac:.4f}",
        flush=True,
    )

    # Leak-free critic baseline for GAE `old_val`:
    #   - Sidecar loaded (iter >= 2): SKIP pre-GAE warm-fit completely so pre-update critic
    #     has ZERO in-sample exposure to this batch's outcomes!
    #   - Cold start (iter 1, no sidecar): 2-fold out-of-fold episode-grouped regularized warm-fit
    #     so fold A's `old_val` is predicted ONLY by fold B's critic (ZERO in-sample memorization leak!).
    if "episode_id" in data:
        ep_ids_all_np = data["episode_id"].astype(np.int64, copy=False)
    else:
        ep_ids_all_np = (
            data["diff_id"].astype(np.int64, copy=False) * 100_000_000
            + data["seed"].astype(np.int64, copy=False)
        )
    turns_all_np: Optional[np.ndarray] = (
        data["turn"].astype(np.int64, copy=False) if "turn" in data else None
    )
    bptt_len = int(getattr(args, "bptt_len", DEFAULT_BPTT_LEN))
    bptt_burn_in = int(getattr(args, "bptt_burn_in", DEFAULT_BPTT_BURN_IN))
    mem_drift_coef = max(0.0, float(getattr(args, "mem_drift_coef", DEFAULT_MEM_DRIFT_COEF)))
    if bptt_len < 1:
        raise ValueError(f"--bptt-len must be >= 1, got {bptt_len}")
    if bptt_burn_in < 0:
        raise ValueError(f"--bptt-burn-in must be >= 0, got {bptt_burn_in}")
    # Even feedforward online training must independently replay recurrent state.
    probe_len = max(2, bptt_len) if require_parity else bptt_len
    bptt_chunks: Optional[Dict[str, Any]] = None
    bptt_chunk_buckets: Optional[np.ndarray] = None
    n_bptt_chunks = 0
    bptt_ep_all: Optional[np.ndarray] = None
    bptt_turn_all: Optional[np.ndarray] = None
    step0_bptt_approx_kl: Optional[float] = None
    step0_bptt_mem_drift: Optional[float] = None
    bptt_mean_turns_per_chunk: Optional[float] = None
    bptt_mean_decisions_per_chunk: Optional[float] = None
    if probe_len > 1 and train_idx_t.numel() and (turns_all_np is not None or not require_parity):
        train_idx_np = train_idx_t.detach().cpu().numpy()
        bptt_ep_all = ep_ids_all_np
        bptt_turn_all = turns_all_np if turns_all_np is not None else np.arange(N, dtype=np.int64)
        bptt_dec_order = (
            data["decision_id"].astype(np.int64, copy=False)[train_idx_np]
            if "decision_id" in data
            else None
        )
        bptt_chunks = build_recurrent_turn_chunks(
            bptt_ep_all[train_idx_np],
            bptt_turn_all[train_idx_np],
            train_idx_np,
            bptt_len=probe_len,
            burn_in=bptt_burn_in,
            decision_order=bptt_dec_order,
        )
        n_bptt_chunks = int(bptt_chunks["n_chunks"])
        bptt_chunk_buckets = compute_bptt_chunk_world_buckets(bptt_chunks, world_len_t, l_world_stored)
        if n_bptt_chunks > 0:
            bptt_mean_turns_per_chunk = round(float(bptt_chunks["active_mask"].sum()) / float(n_bptt_chunks), 3)
            bptt_mean_decisions_per_chunk = round(
                float(bptt_chunks["n_active_decisions"]) / float(n_bptt_chunks), 3
            )
            # Pre-update Step-0 recurrent replay parity check (verifies BPTT unroll reproduces behavior policy!)
            model.eval()
            with torch.no_grad():
                n_probe = min(32, n_bptt_chunks)
                probe_cids = np.unique(np.linspace(0, n_bptt_chunks - 1, n_probe, dtype=np.int64))
                probe_out = unroll_bptt_chunk_minibatch(
                    model,
                    bptt_chunks,
                    probe_cids,
                    wf=wf,
                    wt=wt,
                    wm=wm,
                    wqr=wqr,
                    wrel_p=wrel_p,
                    mp=mp,
                    plan_probs_override_t=plan_probs_override_t,
                    map_w=map_w,
                    dev=dev,
                    use_bf16=use_bf16,
                    freeze_backbone=True,
                    unpack_rel_fn=_unpack_rel_2bit_gpu,
                    autocast_ctx_fn=_autocast_ctx,
                    world_len=world_len_t,
                    l_stored=l_world_stored,
                )
                p_idx = probe_out["idx"]
                p_l = int(probe_out["l_world"])
                with _autocast_ctx(dev, use_bf16):
                    p_lg = model.score_actions(
                        probe_out["H_w"], wm[p_idx, :p_l], wqr[p_idx, :p_l], af[p_idx], aqr[p_idx], sid[p_idx],
                        cf[p_idx], cv[p_idx], cp[p_idx], cr[p_idx], cm[p_idx], map_w=map_w, use_sdpa=True,
                    )
                p_bt = behavior_temp_t[p_idx] if behavior_temp_t is not None else None
                p_lp_beh = compute_behavior_log_probs(p_lg.float(), cm[p_idx], act[p_idx], p_bt, eps_t[p_idx] if eps_t is not None else None)
                p_is = compute_clipped_is_ratio(
                    p_lp_beh,
                    old_lp[p_idx],
                    clip_eps=float(args.clip_eps),
                    rho_bar=eff_rho_bar_init,
                )
                step0_bptt_approx_kl = float((p_is["log_ratio"].expm1() - p_is["log_ratio"]).mean().item())
                step0_bptt_mem_drift = round(
                    float(probe_out["mem_drift_sum"]) / float(max(1, int(probe_out["mem_drift_cnt"]))), 6
                )
        print(
            f"[bnw-rl-train] Recurrent parity probe: bptt_len={probe_len}, burn_in={bptt_burn_in}, "
            f"n_chunks={n_bptt_chunks}, n_turns={bptt_chunks['n_unique_turns']}, "
            f"n_active_decisions={bptt_chunks['n_active_decisions']}, "
            f"mean_turns_per_chunk={bptt_mean_turns_per_chunk}, "
            f"mean_decs_per_chunk={bptt_mean_decisions_per_chunk}, "
            f"step0_bptt_approx_kl={step0_bptt_approx_kl}, step0_bptt_mem_drift={step0_bptt_mem_drift}"
            + (f", length_bucketed=True" if bptt_chunk_buckets is not None else ""),
            flush=True,
        )

    if require_parity:
        from fc_referee_audit import ppo_step0_check, ppo_step0_mismatch

        replay = ppo_step0_check({
            "step0_approx_kl": step0_approx_kl,
            "step0_clip_fraction": step0_clip_fraction,
            "step0_bptt_approx_kl": step0_bptt_approx_kl,
            "mean_ema_kl": step0_ema_rows[train_idx_t].mean().item(),
        })
        if ppo_step0_mismatch(replay):
            print(f"[bnw-rl-train] PPO_STEP0_MISMATCH: {replay}", flush=True)
            if not args.metrics_json:
                return 2
            # Return a quarantine receipt instead of exporting a candidate.
            receipt = Path(args.metrics_json)
            receipt.parent.mkdir(parents=True, exist_ok=True)
            receipt.write_text(json.dumps(dict(
                replay, replay_quarantined=True, optimizer_samples=0,
                plan_pg_active=plan_pg_active, plan_pg_disabled_reason=plan_pg_disabled_reason,
            )), encoding="utf-8")
            return 0

    turn_inv_w_np = compute_turn_inverse_decision_weights(ep_ids_all_np, turns_all_np, n_samples=N)
    turn_inv_w_t = torch.from_numpy(turn_inv_w_np).to(dev)
    trunc_row_mask_np = np.zeros(N, dtype=np.bool_)
    if "done" in data and N > 0:
        _dones_pre = data["done"].astype(np.bool_, copy=False)
        _ep_b = np.flatnonzero(ep_ids_all_np[1:] != ep_ids_all_np[:-1]) + 1
        _ep_s = np.concatenate(([0], _ep_b))
        _ep_e = np.concatenate((_ep_b, [N]))
        for _es, _ee in zip(_ep_s, _ep_e):
            if not bool(_dones_pre[_ee - 1]):
                trunc_row_mask_np[_es:_ee] = True
    if critic_sidecar_info.get("loaded") and not critic_sidecar_info.get("range_preserved", False):
        critic_warmfit_mode = "skipped_sidecar_loaded"
        critic_warmfit_info: Dict[str, Any] = {"mode": critic_warmfit_mode, "ran": False}
    else:
        critic_warmfit_mode = (
            "oof_2fold_support_range_changed"
            if critic_sidecar_info.get("range_preserved", False)
            else "oof_2fold_cold_start"
        )
        old_val, critic_warmfit_info = run_oof_cold_start_critic_warmfit(
            model,
            train_idx_t,
            ep_ids_all_np,
            old_val,
            ret,
            v_win_min_eff=v_win_min_eff,
            v_win_max_eff=v_win_max_eff,
            wf=wf,
            wt=wt,
            wm=wm,
            wqr=wqr,
            wrel_p=wrel_p,
            mp=mp,
            plan_probs_override_t=plan_probs_override_t,
            world_len_t=world_len_t,
            l_world_stored=l_world_stored,
            map_w=map_w,
            minibatch_size=args.minibatch_size,
            dev=dev,
            use_bf16=use_bf16,
            autocast_ctx_fn=_autocast_ctx,
            hl_gauss_loss_fn=hl_gauss_loss,
            rng_seed=int(args.seed),
            turn_weights_t=turn_inv_w_t,
            complete_row_mask_np=(~trunc_row_mask_np),
        )
    print(f"[bnw-rl-train] critic_warmfit={critic_warmfit_info}", flush=True)

    # Per-turn GAE(lambda) when `turn_reward` & `done` exist, keeping `mc_returns_t` intact for
    # BOTH CRN-GRPO outcome ranking AND critic HL-Gauss targets (never overwriting `ret` with
    # self-referential `gae_ret_t` which copies `old_val` and breaks train/val EV parity!).
    gamma_turn_eff = float(getattr(args, "gamma_turn", DEFAULT_GAMMA_TURN))
    gae_lambda_eff = float(getattr(args, "gae_lambda", DEFAULT_GAE_LAMBDA))
    pbrs_stats: Optional[Dict[str, Any]] = None
    pbrs_deltas_np: Optional[np.ndarray] = None
    pbrs_critic_pt_str = str(getattr(args, "pbrs_critic_pt", "") or "").strip()
    pbrs_coef_eff = float(getattr(args, "pbrs_coef", 0.0) or 0.0)
    if (
        pbrs_critic_pt_str
        and pbrs_coef_eff > 0.0
        and ("turn_reward" in data)
        and ("done" in data)
        and ("turn" in data)
    ):
        import fc_critic_awr_distill as _cad  # noqa: E402
        import fc_train_value_critic as _vc  # noqa: E402

        pbrs_base_str = str(getattr(args, "pbrs_critic_base", "") or "").strip() or str(args.init_cvfc)
        pbrs_critic = _cad.load_frozen_value_critic(Path(pbrs_critic_pt_str), Path(pbrs_base_str), dev)
        fidx = extract_episode_turn_first_indices(ep_ids_all_np, data["turn"].astype(np.int64, copy=False))
        pbrs_dw = int(getattr(getattr(pbrs_critic, "encoder", pbrs_critic), "d_world_in", 24))
        snaps_pbrs = build_pbrs_turn_snapshots(
            data,
            fidx,
            wf=wf,
            wt=wt,
            wm=wm,
            wqr=wqr,
            wrel_p=wrel_p,
            mp=mp,
            pbrs_dw=pbrs_dw,
        )
        wl_p, cl20_p, cl50_p = _vc._predict_all(
            pbrs_critic, snaps_pbrs, device=dev, batch_size=512, use_bf16=use_bf16, return_cap50=True
        )
        del pbrs_critic
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        p_win_s = 1.0 / (1.0 + np.exp(-np.clip(wl_p.astype(np.float64), -30.0, 30.0)))
        p_c20_s = 1.0 / (1.0 + np.exp(-np.clip(cl20_p.astype(np.float64), -30.0, 30.0)))
        p_c50_s = (
            1.0 / (1.0 + np.exp(-np.clip(cl50_p.astype(np.float64), -30.0, 30.0)))
            if cl50_p is not None
            else np.zeros_like(p_win_s)
        )
        c50_lam = float(getattr(args, "pbrs_cap50_lambda", 0.80))
        c20_lam = float(getattr(args, "pbrs_cap20_lambda", 0.40))
        phi_s = pbrs_coef_eff * (p_win_s - c50_lam * p_c50_s - c20_lam * p_c20_s)
        pbrs_deltas_np, pbrs_stats = compute_clipped_pbrs_decision_deltas(
            N,
            ep_ids_all_np,
            data["turn"].astype(np.int64, copy=False),
            data["done"].astype(np.bool_, copy=False),
            fidx,
            phi_s,
            gamma=gamma_turn_eff,
            pbrs_clip=float(getattr(args, "pbrs_clip", 0.08)),
        )
        pbrs_stats["pbrs_coef"] = round(float(pbrs_coef_eff), 5)
        pbrs_stats["pbrs_clip"] = round(float(getattr(args, "pbrs_clip", 0.08)), 5)
        pbrs_stats["pbrs_cap50_lambda"] = round(float(c50_lam), 5)
        pbrs_stats["pbrs_cap20_lambda"] = round(float(c20_lam), 5)
        print(f"[bnw-rl-train] pbrs={pbrs_stats}", flush=True)

    if ("turn_reward" in data) and ("done" in data) and ("turn" in data):
        ep_ids_np = ep_ids_all_np
        raw_turn_rew_np = data["turn_reward"].astype(np.float32, copy=False)
        gae_turn_rew_np = (raw_turn_rew_np + pbrs_deltas_np) if pbrs_deltas_np is not None else raw_turn_rew_np
        gae_adv_t, _gae_ret_t = compute_decision_level_turn_gae(
            torch.from_numpy(gae_turn_rew_np).to(dev),
            old_val,
            torch.from_numpy(data["turn"].astype(np.int64, copy=False)).to(dev),
            torch.from_numpy(data["done"].astype(np.bool_, copy=False)).to(dev),
            episode_ids=ep_ids_np,
            gamma=gamma_turn_eff,
            lam=gae_lambda_eff,
            normalize=False,
            bootstrap_truncated=True,
        )
        raw_adv = gae_adv_t
        adv_mode = "decision_level_turn_gae_pbrs" if pbrs_deltas_np is not None else "decision_level_turn_gae"
        # Exact truncation bootstrap for critic & CRN-GRPO targets (Playbook §3.3, Bug #38):
        # Complete episodes (`done == True` on final row) keep exact realized `mc_returns_t` (unshaped!),
        # preserving full-game train/val EV parity and strict G_0(win) > G_0(loss) dominance!
        if bool(trunc_row_mask_np.any()):
            if pbrs_deltas_np is not None:
                # Recompute unshaped truncated return bootstrap so critic targets stay strictly unshaped
                _, _unshaped_gae_ret_t = compute_decision_level_turn_gae(
                    torch.from_numpy(raw_turn_rew_np).to(dev),
                    old_val,
                    torch.from_numpy(data["turn"].astype(np.int64, copy=False)).to(dev),
                    torch.from_numpy(data["done"].astype(np.bool_, copy=False)).to(dev),
                    episode_ids=ep_ids_np,
                    gamma=gamma_turn_eff,
                    lam=gae_lambda_eff,
                    normalize=False,
                    bootstrap_truncated=True,
                )
                trunc_ret_src = _unshaped_gae_ret_t
            else:
                trunc_ret_src = _gae_ret_t
            trunc_mask_t = torch.from_numpy(trunc_row_mask_np).to(dev)
            mc_returns_t = torch.where(trunc_mask_t, trunc_ret_src.to(mc_returns_t.dtype), mc_returns_t)
    else:
        raw_adv = mc_returns_t - old_val
        adv_mode = "legacy_mc_return"
    # Always keep `ret = mc_returns_t` (exact realized G_t on complete games; bootstrapped on truncated scenarios)
    ret = mc_returns_t

    # Pre-update critic EV against realized MC returns (train & held-out val) so every iteration
    # directly verifies whether training improved real outcome prediction on the exact same target.
    old_val_ev_train = (
        round(
            float(
                compute_explained_variance(
                    old_val[train_idx_t].detach().float().cpu().numpy(),
                    mc_returns_t[train_idx_t].detach().float().cpu().numpy(),
                )
            ),
            5,
        )
        if int(train_idx_t.shape[0]) >= 2
        else None
    )
    old_val_ev_val = (
        round(
            float(
                compute_explained_variance(
                    old_val[val_idx_t].detach().float().cpu().numpy(),
                    mc_returns_t[val_idx_t].detach().float().cpu().numpy(),
                )
            ),
            5,
        )
        if (val_idx_t is not None and int(val_idx_t.shape[0]) >= 2)
        else None
    )

    # Multi-episode CRN GRPO advantage normalization with per-difficulty fallback for single-episode seeds
    # (prevents single-episode `(diff, seed)` groups from normalizing win/loss against themselves
    # AND prevents mixed-turn `G_t` zombie & opening inversion via episode-level scalar outcome R_ep!).
    seed_t = torch.from_numpy(data["seed"].astype(np.int64, copy=False)).to(dev)
    ep_id_t: Optional[torch.Tensor] = (
        torch.from_numpy(data["episode_id"].astype(np.int64, copy=False)).to(dev)
        if "episode_id" in data
        else None
    )
    done_adv_t: Optional[torch.Tensor] = (
        torch.from_numpy(data["done"].astype(np.bool_, copy=False)).to(dev)
        if "done" in data
        else None
    )
    adv_cf_key = next((k for k in ("cf_score", "outcome_score", "branch_score") if k in data), None)
    adv_cf_t: Optional[torch.Tensor] = (
        torch.from_numpy(data[adv_cf_key].astype(np.float32, copy=False)).to(dev)
        if adv_cf_key is not None
        else None
    )
    adv_turn_t: Optional[torch.Tensor] = (
        torch.from_numpy(data["turn"].astype(np.int64, copy=False)).to(dev)
        if "turn" in data
        else None
    )
    dynamic_min_std = float(getattr(args, "dynamic_sampling_min_std", 0.0) or 0.0)
    pg_active = torch.zeros_like(raw_adv, dtype=torch.bool) if dynamic_min_std > 0 else None
    adv, adv_norm_stats = normalize_training_advantages(
        train_idx_t,
        raw_adv,
        ret,
        diff_id,
        seed_t,
        ep_id_t,
        crn_grpo=bool(args.crn_grpo),
        crn_grpo_weight=float(getattr(args, "crn_grpo_weight", DEFAULT_CRN_GRPO_WEIGHT)),
        dr_grpo=bool(getattr(args, "dr_grpo", False)),
        dynamic_sampling_min_std=dynamic_min_std,
        pg_active_t=pg_active,
        done_t=done_adv_t,
        cf_score_t=adv_cf_t,
        turn_t=adv_turn_t,
        turn_weights_t=turn_inv_w_t,
    )
    if not adv_norm_stats["dynamic_sampling_dropped_groups"]:
        pg_active = None
    print(f"[bnw-rl-train] advantage_norm={adv_norm_stats}", flush=True)

    # Optional SMDP option-level [PLAN] returns & revision-boundary masking (--plan-pg-smdp)
    plan_opt_adv: Optional[torch.Tensor] = None
    plan_rev_mask = old_plan_idx >= 0 if plan_pg_active else None
    if plan_rev_mask is not None and pg_active is not None:
        plan_rev_mask &= pg_active
    plan_smdp_stats: Optional[Dict[str, Any]] = None
    if plan_pg_smdp and compute_smdp_plan_advantages_fn is not None:
        smdp_rew = torch.from_numpy(data["turn_reward"].astype(np.float32, copy=False)).to(dev)
        smdp_turns = torch.from_numpy(data["turn"].astype(np.int64, copy=False)).to(dev)
        smdp_dones = torch.from_numpy(data["done"].astype(np.bool_, copy=False)).to(dev)
        raw_opt_adv, _raw_opt_ret, rev_m = compute_smdp_plan_advantages_fn(
            smdp_rew,
            old_val,
            smdp_turns,
            smdp_dones,
            ep_ids_all_np,
            # Use every draw to end its predecessor, including draws later
            # excluded from the optimizer by validation or dynamic sampling.
            sampled_revisions=old_plan_idx >= 0,
            commit_interval=plan_commit_interval,
            gamma=gamma_turn_eff,
            lam_opt=plan_smdp_lambda,
        )
        plan_opt_adv, plan_rev_mask = normalize_training_plan_advantages(
            raw_opt_adv, rev_m.to(device=dev) & plan_rev_mask, train_idx_t,
        )
        n_rev = int(plan_rev_mask.sum().item())
        plan_smdp_stats = {
            "n_revisions": n_rev,
            "rev_frac": round(float(n_rev) / float(max(1, N)), 5),
            "has_plan_probs": batch_plan_probs_np is not None,
            "commit_interval": plan_commit_interval,
            "lam_opt": plan_smdp_lambda,
        }
        print(f"[bnw-rl-train] plan_pg_smdp={plan_smdp_stats}", flush=True)

    if plan_pg_active and not plan_rev_mask[train_idx_t].any():
        raise ValueError("Cannot apply --plan-pg-coef: no eligible training revisions")

    # Counterfactual outcome scores & group IDs for optional `--cf-rank-coef > 0`
    cf_score_key = next((k for k in ("cf_score", "outcome_score", "branch_score") if k in data), None)
    cf_scores = (
        torch.from_numpy(data[cf_score_key].astype(np.float32, copy=False)).to(dev)
        if cf_score_key is not None
        else ret
    )
    cf_gid_key = next((k for k in ("cf_group_id", "save_group_id", "group_id") if k in data), None)
    if cf_gid_key is not None:
        cf_group_id = torch.from_numpy(data[cf_gid_key].astype(np.int64, copy=False)).to(dev)
    else:
        turn_key = "save_turn" if "save_turn" in data else ("turn" if "turn" in data else None)
        turn_t = (
            torch.from_numpy(data[turn_key].astype(np.int64, copy=False)).to(dev)
            if turn_key is not None
            else torch.zeros((N,), dtype=torch.int64, device=dev)
        )
        cf_group_id = ((diff_id * 10_000_000_000 + seed_t) * 2048 + turn_t) * 32 + sid.to(torch.int64)

    preserve = (
        RealBNWPreservationBank(args.preserve_bank, ref_model=ref_model, device=dev, use_bf16=use_bf16)
        if (args.preserve_bank and args.preserve_coef > 0.0)
        else None
    )
    space_tr = SpaceDemoTensorBank(Path(args.space_bank), dev, use_bf16=use_bf16) if (args.space_bank and args.space_coef > 0.0) else None

    eff_target_kl = (
        (0.02 if args.adaptive_kl else 0.03)
        if args.target_kl is None
        else float(args.target_kl)
    )
    preserve_kl_ctrl: Optional[AdaptiveKLController] = (
        AdaptiveKLController(
            args.preserve_coef,
            target_kl=eff_target_kl,
            kl_min=args.kl_min,
            kl_max=args.kl_max,
        )
        if (args.adaptive_kl and preserve is not None)
        else None
    )
    ema_kl_ctrl: Optional[AdaptiveKLController] = (
        AdaptiveKLController(
            args.ema_kl_coef,
            target_kl=eff_target_kl,
            kl_min=args.kl_min,
            kl_max=args.kl_max,
        )
        if (args.adaptive_kl and old_logits_ref is not None and args.ema_kl_coef > 0.0)
        else None
    )

    sub_balance_alpha = float(getattr(args, "sub_balance_alpha", DEFAULT_SUB_BALANCE_ALPHA))
    sub_kl_balance = bool(getattr(args, "sub_kl_balance", False))
    sub12_kl_mult = max(0.0, float(getattr(args, "sub12_kl_mult", 1.0)))
    threat_kl_peace_mult = float(getattr(args, "threat_kl_peace_mult", 1.0))
    threat_kl_threat_mult = float(getattr(args, "threat_kl_threat_mult", 1.0))
    threat_kl_active = (threat_kl_peace_mult != 1.0) or (threat_kl_threat_mult != 1.0)
    cap_risk_head_trained = bool(critic_sidecar_info.get("cap_risk_head_trained", False))
    dual_anchor_sub12_coef = (
        max(0.0, float(getattr(args, "dual_anchor_sub12_coef", DEFAULT_DUAL_ANCHOR_SUB12_COEF)))
        if is_dual_anchor
        else 0.0
    )
    dual_anchor_sub1_peace_coef = (
        max(0.0, float(getattr(args, "dual_anchor_sub1_peace_coef", DEFAULT_DUAL_ANCHOR_SUB1_PEACE_COEF)))
        if is_dual_anchor
        else 0.0
    )
    dual_anchor_frozen_active = is_dual_anchor and (
        dual_anchor_sub12_coef > 0.0 or dual_anchor_sub1_peace_coef > 0.0
    )
    dual_anchor_needs_threat = is_dual_anchor and (dual_anchor_sub1_peace_coef > 0.0)

    cap_risk_coef = float(getattr(args, "cap_risk_aux_coef", 0.0))
    cap_risk_targets = resolve_cap_risk_targets_from_batch(data, horizon=20)
    cap_risk_active = (cap_risk_coef > 0.0) and (cap_risk_targets is not None)
    cap_risk_label_t: Optional[torch.Tensor] = None
    cap_risk_valid_t: Optional[torch.Tensor] = None
    if cap_risk_targets is not None:
        cap_risk_label_t = torch.from_numpy(cap_risk_targets[0].astype(np.float32, copy=False)).to(dev)
        cap_risk_valid_t = torch.from_numpy(cap_risk_targets[1].astype(np.bool_, copy=False)).to(dev)
    if cap_risk_active:
        for p in model.training_heads.aux_trunk.parameters():
            p.requires_grad_(True)
        for p in model.training_heads.cap_risk_20t_head.parameters():
            p.requires_grad_(True)
    elif cap_risk_coef > 0.0 and cap_risk_targets is None:
        print(
            f"[bnw-rl-train] WARN: --cap-risk-aux-coef={cap_risk_coef} requested but batch has no "
            "cap_risk_20t_label/valid or trajectory metadata; skipping cap-risk aux.",
            flush=True,
        )

    plan_aux_coef = float(getattr(args, "plan_aux_coef", 0.0))
    plan_aux_active = (plan_aux_coef > 0.0) and (not args.freeze_backbone)
    plan_soft_tgt_t: Optional[torch.Tensor] = None
    if plan_aux_coef > 0.0 and args.freeze_backbone:
        print(
            f"[bnw-rl-train] WARN: --plan-aux-coef={plan_aux_coef} requested with --freeze-backbone; "
            "plan_fc1/plan_fc2 are frozen, skipping plan aux.",
            flush=True,
        )
    elif plan_aux_active:
        plan_soft_np = resolve_plan_regime_targets_from_batch(
            data, cap_risk_targets=cap_risk_targets
        )
        plan_soft_tgt_t = torch.from_numpy(plan_soft_np.astype(np.float32, copy=False)).to(dev)

    critic_grad_scale_eff = resolve_rl_critic_grad_scale(
        bptt_len,
        explicit_scale=getattr(args, "critic_grad_scale", None),
    )

    param_groups, trainable, opt_lr_info = build_ppo_optimizer_param_groups(
        model,
        base_lr=float(args.lr),
        bptt_len=bptt_len,
    )
    opt = torch.optim.AdamW(param_groups, lr=args.lr, eps=1e-5, fused=(dev.type == "cuda"))

    run_id, trace_id = _resolve_run_trace_context(getattr(args, "run_id", ""))
    unique_decisions = count_unique_decisions(data)
    outcome_key = next((k for k in ("official_outcome", "outcome", "won") if k in data), None)
    outcome_win_t: Optional[torch.Tensor] = (
        torch.from_numpy((np.asarray(data[outcome_key], dtype=np.float32) > 0.0).astype(np.float32, copy=False)).to(dev)
        if outcome_key is not None
        else None
    )
    outcome_flip_frac: Optional[float] = (
        round(compute_outcome_flip_fraction(cf_group_id, data[outcome_key]), 6)
        if outcome_key is not None
        else None
    )
    v_win_clamped_frac = (
        float(((mc_returns_t < v_win_min_eff) | (mc_returns_t > v_win_max_eff)).float().mean().item())
        if N > 0
        else 0.0
    )
    out_p = Path(args.out_cvfc)
    metrics_jsonl_arg = getattr(args, "metrics_jsonl", "")
    metrics_jsonl_path = Path(metrics_jsonl_arg) if metrics_jsonl_arg else (out_p.parent / "train_metrics.jsonl")
    tb_writer = create_tb_writer(getattr(args, "tb_dir", ""))

    if sub12_kl_mult != 1.0 and float(args.ema_kl_coef) <= 0.0:
        print(
            f"[bnw-rl-train] WARN: --sub12-kl-mult={sub12_kl_mult} requested with --ema-kl-coef={args.ema_kl_coef}; "
            "set --ema-kl-coef > 0 for on-batch SUB 12 reference KL locking.",
            flush=True,
        )

    # Per-subsystem inverse-frequency PG weight balancing + per-subsystem KL multiplier
    sub_pg_weights = compute_sub_pg_weights(
        sid[train_idx_t] if pg_active is None else sid[pg_active],
        n_subsystems=bm.N_SUBSYSTEMS,
        alpha=sub_balance_alpha,
        clamp_min=SUB_PG_WEIGHT_MIN,
        clamp_max=SUB_PG_WEIGHT_MAX,
    ).to(dev)
    sub_kl_mult = torch.ones((bm.N_SUBSYSTEMS,), dtype=torch.float32, device=dev)
    # Peaceful KL anchor subsystems (SUB 1=PROD, 3=CITY_PURCHASE, 8=TRADE_ROUTE, 11=UNIT_ORDER, 12=DIPLOMACY_PROACTIVE)
    econ_anchor_mask = torch.from_numpy(build_peace_kl_anchor_mask(bm.N_SUBSYSTEMS)).to(device=dev)

    bptt_bucket_scales: Optional[Dict[int, float]] = None
    vram_ckpt_cfg: Dict[str, Any] = {"checkpoint_world": False, "max_score_rows": {}}
    if dev.type == "cuda":
        try:
            _gpu_vram_gb = float(torch.cuda.get_device_properties(dev).total_memory) / float(1024 ** 3)
            if bptt_len > 1:
                bptt_bucket_scales = resolve_bptt_bucket_target_scales(
                    _gpu_vram_gb, bptt_len, minibatch_size=int(args.minibatch_size)
                )
            vram_ckpt_cfg = resolve_vram_checkpoint_config(
                _gpu_vram_gb, bptt_len, minibatch_size=int(args.minibatch_size)
            )
            if vram_ckpt_cfg.get("checkpoint_world") or vram_ckpt_cfg.get("max_score_rows"):
                print(
                    f"[bnw-rl-train] VRAM-safe checkpointing enabled (gpu_vram_gb={_gpu_vram_gb:.2f}, "
                    f"checkpoint_world={vram_ckpt_cfg['checkpoint_world']}, "
                    f"checkpoint_world_min_l={vram_ckpt_cfg.get('checkpoint_world_min_l', 0)}, "
                    f"max_score_rows={vram_ckpt_cfg['max_score_rows']})",
                    flush=True,
                )
        except Exception:
            bptt_bucket_scales = None
            vram_ckpt_cfg = {"checkpoint_world": False, "checkpoint_world_min_l": 0, "max_score_rows": {}}
    bptt_checkpoint_world = bool(vram_ckpt_cfg.get("checkpoint_world", False))
    bptt_checkpoint_world_min_l = int(vram_ckpt_cfg.get("checkpoint_world_min_l", 0) or 0)
    vram_max_score_rows: Dict[int, int] = dict(vram_ckpt_cfg.get("max_score_rows") or {})

    t0 = time.perf_counter()
    model.train()
    stats_last: Dict[str, Any] = {}
    cum_optimizer_samples = 0
    best_safe_state: Dict[str, torch.Tensor] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_safe_ep = 0
    try:
        for ep in range(1, args.epochs + 1):
            pre_ep_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            use_bptt_loop = bptt_len > 1 and bptt_chunks is not None and n_bptt_chunks > 0
            if use_bptt_loop:
                assert bptt_chunks is not None
                step_batches: List[Any] = build_length_bucketed_bptt_minibatches(
                    bptt_chunks["chunk_active_dec_counts"],
                    bptt_chunk_buckets,
                    args.minibatch_size,
                    bucket_target_scales=bptt_bucket_scales,
                )
            else:
                step_batches = build_length_bucketed_minibatches(
                    train_idx_t,
                    world_len_t,
                    l_world_stored,
                    args.minibatch_size,
                    cf_group_id=cf_group_id,
                    cf_rank_coef=float(args.cf_rank_coef),
                )
            acc = {
                "pg": 0.0, "vf": 0.0, "cf": 0.0, "cap_risk": 0.0, "plan_aux": 0.0, "plan_pg": 0.0,
                "kl": 0.0, "clip": 0.0, "ent": 0.0, "beh_ent": 0.0, "ema_kl": 0.0, "pres": 0.0, "sp": 0.0, "n": 0,
                "mem_gru_grad_norm": 0.0, "actor_trunk_grad_norm": 0.0, "action_head_grad_norm": 0.0,
                "critic_head_grad_norm": 0.0, "actor_clip_scale": 0.0, "critic_clip_scale": 0.0,
                "bptt_step_ms": 0.0, "mem_drift_sum": 0.0, "mem_drift_cnt": 0,
            }
            sub_grad_norm_sum = np.zeros((bm.N_SUBSYSTEMS,), dtype=np.float64)
            ep_plan_ok_t = torch.zeros((), dtype=torch.long, device=dev)
            ep_plan_n_t = torch.zeros((), dtype=torch.long, device=dev)
            ep_plan_ent_t = torch.zeros((), dtype=torch.float32, device=dev)
            ep_plan_dead_t = torch.zeros((), dtype=torch.float32, device=dev)
            ep_plan_steps = 0
            ep_dual_fzn_kl_t = torch.zeros((), dtype=torch.float32, device=dev)
            sub_kl_sum = np.zeros((bm.N_SUBSYSTEMS,), dtype=np.float64)
            sub_kl_cnt = np.zeros((bm.N_SUBSYSTEMS,), dtype=np.int64)
            armd_sub_kl_sum_t = torch.zeros((bm.N_SUBSYSTEMS,), dtype=torch.float64, device=dev)
            armd_sub_kl_cnt_t = torch.zeros((bm.N_SUBSYSTEMS,), dtype=torch.long, device=dev)
            ep_v_preds: List[np.ndarray] = []
            ep_v_trues: List[np.ndarray] = []
            ep_cap_probs: List[np.ndarray] = []
            ep_cap_labels: List[np.ndarray] = []
            ep_cap_valid: List[np.ndarray] = []
            cur_preserve_coef = preserve_kl_ctrl.beta if preserve_kl_ctrl is not None else float(args.preserve_coef)
            cur_ema_kl_coef = ema_kl_ctrl.beta if ema_kl_ctrl is not None else float(args.ema_kl_coef)
            for step_batch in step_batches:
                step_t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                if use_bptt_loop:
                    assert bptt_chunks is not None
                    bptt_out = unroll_bptt_chunk_minibatch(
                        model,
                        bptt_chunks,
                        step_batch,
                        wf=wf,
                        wt=wt,
                        wm=wm,
                        wqr=wqr,
                        wrel_p=wrel_p,
                        mp=mp,
                        plan_probs_override_t=plan_probs_override_t,
                        map_w=map_w,
                        dev=dev,
                        use_bf16=use_bf16,
                        freeze_backbone=args.freeze_backbone,
                        unpack_rel_fn=_unpack_rel_2bit_gpu,
                        autocast_ctx_fn=_autocast_ctx,
                        world_len=world_len_t,
                        l_stored=l_world_stored,
                        checkpoint_world=bptt_checkpoint_world,
                        checkpoint_world_min_l=bptt_checkpoint_world_min_l,
                    )
                    idx = bptt_out["idx"]
                    H_w = bptt_out["H_w"]
                    mem_n = bptt_out["mem_n"]
                    ws_pma_mb = bptt_out["ws_pma"]
                    plan_logits_mb = bptt_out["plan_logits"]
                    l_mb = int(bptt_out["l_world"])
                    acc["mem_drift_sum"] += float(bptt_out["mem_drift_sum"])
                    acc["mem_drift_cnt"] += int(bptt_out["mem_drift_cnt"])
                    cum_optimizer_samples += int(idx.shape[0])
                    _score_cap = int(vram_max_score_rows.get(l_mb, 0) or 0)
                    with _autocast_ctx(dev, use_bf16):
                        lg = score_actions_vram_safe(
                            model,
                            H_w, wm[idx, :l_mb], wqr[idx, :l_mb], af[idx], aqr[idx], sid[idx],
                            cf[idx], cv[idx], cp[idx], cr[idx], cm[idx],
                            map_w=map_w, use_sdpa=True,
                            max_chunk_rows=_score_cap,
                            use_checkpoint=True,
                        )
                        cr_out = model.compute_critic_and_aux(
                            H_w, wm[idx, :l_mb], mem_n,
                            grad_scale_factor=critic_grad_scale_eff,
                            rl_critic_only=True,
                            include_cap_risk=(cap_risk_active or threat_kl_active or dual_anchor_needs_threat),
                            world_summary=ws_pma_mb,
                        )
                else:
                    idx = step_batch
                    cum_optimizer_samples += int(idx.shape[0])
                    l_mb = _resolve_mb_world_len(world_len_t, idx, l_world_stored)
                    wrel = _unpack_rel_2bit_varlen_gpu(wrel_p[idx], l_src=l_world_stored, l_trim=l_mb)
                    ppo_idx = plan_probs_override_t[idx] if plan_probs_override_t is not None else None
                    with _autocast_ctx(dev, use_bf16):
                        if args.freeze_backbone:
                            with torch.no_grad():
                                H_w, mem_n, _ = model.encode_world(
                                    wf[idx, :l_mb], wt[idx, :l_mb], wm[idx, :l_mb], wqr[idx, :l_mb],
                                    world_rel=wrel, mem_prev=mp[idx], map_w=map_w,
                                    plan_probs_override=ppo_idx, use_sdpa=True,
                                )
                        else:
                            H_w, mem_n, _ = model.encode_world(
                                wf[idx, :l_mb], wt[idx, :l_mb], wm[idx, :l_mb], wqr[idx, :l_mb],
                                world_rel=wrel, mem_prev=mp[idx], map_w=map_w,
                                plan_probs_override=ppo_idx, use_sdpa=True,
                            )
                        plan_logits_mb = getattr(model, "_last_plan_logits", None)
                        lg = model.score_actions(
                            H_w, wm[idx, :l_mb], wqr[idx, :l_mb], af[idx], aqr[idx], sid[idx],
                            cf[idx], cv[idx], cp[idx], cr[idx], cm[idx], map_w=map_w, use_sdpa=True,
                        )
                        cr_out = model.compute_critic_and_aux(
                            H_w, wm[idx, :l_mb], mem_n,
                            grad_scale_factor=critic_grad_scale_eff,
                            rl_critic_only=True,
                            include_cap_risk=(cap_risk_active or threat_kl_active or dual_anchor_needs_threat),
                            world_summary=getattr(model, "_last_pma_summary", None),
                        )

                cf_v = 0.0
                cap_risk_v = 0.0
                plan_aux_v = 0.0
                plan_pg_v = 0.0
                ema_kl_v = 0.0
                raw_clip_hi = getattr(args, "clip_eps_high", None)
                eff_clip_hi = float(raw_clip_hi) if raw_clip_hi is not None else float(args.clip_eps)
                raw_rho_bar = getattr(args, "vtrace_rho_bar", None)
                if raw_rho_bar is not None:
                    eff_rho_bar = float(raw_rho_bar) if float(raw_rho_bar) > 0.0 else None
                else:
                    eff_rho_bar = max(1.2, 1.0 + eff_clip_hi) if args.use_behavior_logp else None
                with torch.amp.autocast(device_type=dev.type, enabled=False):
                    lg_f = lg.float()
                    lp_all = F.log_softmax(lg_f.masked_fill(~cm[idx], -1e9), dim=-1)
                    probs = lp_all.exp()
                    new_lp = lp_all.gather(1, act[idx].unsqueeze(1)).squeeze(1)
                    bt_idx = behavior_temp_t[idx] if behavior_temp_t is not None else None
                    new_lp_beh = compute_behavior_log_probs(lg_f, cm[idx], act[idx], bt_idx, eps_t[idx] if eps_t is not None else None)
                    ent = -torch.where(cm[idx], probs * lp_all, torch.zeros_like(probs)).sum(dim=-1).mean()
                    ent_reg, beh_ent_raw = compute_behavior_entropy_bonus(lg_f, cm[idx], bt_idx, eps_t[idx] if eps_t is not None else None)
                    is_out = compute_clipped_is_ratio(
                        new_lp_beh,
                        old_lp[idx],
                        clip_eps=float(args.clip_eps),
                        clip_eps_high=eff_clip_hi,
                        rho_bar=eff_rho_bar,
                    )
                    log_ratio = is_out["log_ratio"]
                    ratio = is_out["ratio"]
                    vtrace_rho = is_out["vtrace_rho"]
                    r_clip = is_out["clipped_ratio"]
                    r_clip_vt = is_out.get("vtrace_clipped_ratio", r_clip)
                    clip_frac = ((ratio < (1.0 - float(args.clip_eps))) | (ratio > (1.0 + eff_clip_hi))).float().mean()
                    adv_eff = adv[idx]
                    active_mb = pg_active[idx] if pg_active is not None else None
                    w_pg = sub_pg_weights[sid[idx].long().clamp(0, bm.N_SUBSYSTEMS - 1)] if sub_balance_alpha > 0.0 else None
                    if args.loss == "cispo":
                        pg_row = compute_cispo_pg_row(
                            r_clip_vt,
                            adv_eff,
                            new_lp_beh,
                            ratio=ratio,
                            clip_eps=float(args.clip_eps),
                            behavior_temp=bt_idx,
                        )
                    elif args.loss == "awr":
                        # Advantage-Weighted Regression: strictly positive weights exp(beta * adv), zero negative push instability!
                        pg_row = compute_awr_pg_row(
                            adv_eff,
                            new_lp_beh,
                            awr_beta=float(args.awr_beta),
                            active=active_mb,
                            vtrace_rho=(vtrace_rho if eff_rho_bar is not None else None),
                            behavior_temp=bt_idx,
                        )
                    else:
                        pg_row = compute_ppo_pg_row(
                            ratio,
                            r_clip,
                            vtrace_rho,
                            adv_eff,
                            clip_eps=float(args.clip_eps),
                            clip_eps_high=eff_clip_hi,
                            rho_bar=eff_rho_bar,
                            behavior_temp=bt_idx,
                        )
                    pg_loss = reduce_pg_rows(pg_row, w_pg, active_mb)
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    tw_mb = turn_inv_w_t[idx]
                    v_loss_mask = tw_mb / tw_mb.mean().clamp(min=1e-8)
                    v_loss = hl_gauss_loss(
                        cr_out["v_win_logits"].float(),
                        ret[idx].clamp(v_win_min_eff, v_win_max_eff),
                        model.training_heads.win_supports,
                        model.training_heads.win_sigma,
                        mask=v_loss_mask,
                    )
                    loss = pg_loss + float(args.vf_coef) * v_loss - float(args.ent_coef) * ent_reg
                    if use_bptt_loop and mem_drift_coef > 0.0 and "mem_drift_mse" in bptt_out:
                        loss = loss + mem_drift_coef * bptt_out["mem_drift_mse"]
                    if cap_risk_active and cap_risk_label_t is not None and cap_risk_valid_t is not None:
                        cap_lg = cr_out["cap_risk_20t_logit"].float()
                        cap_loss = compute_masked_cap_risk_bce_loss(
                            cap_lg,
                            cap_risk_label_t[idx],
                            cap_risk_valid_t[idx],
                            sample_weights=tw_mb,
                        )
                        loss = loss + cap_risk_coef * cap_loss
                        cap_risk_v = float(cap_loss.item())
                        with torch.no_grad():
                            ep_cap_probs.append(torch.sigmoid(cap_lg.detach()).cpu().numpy())
                            ep_cap_labels.append(cap_risk_label_t[idx].detach().cpu().numpy())
                            ep_cap_valid.append(cap_risk_valid_t[idx].detach().cpu().numpy())
                    if (
                        plan_aux_active
                        and plan_logits_mb is not None
                        and plan_soft_tgt_t is not None
                    ):
                        pl_q = plan_soft_tgt_t[idx]
                        pl_loss, pl_glogp, pl_ent, pl_dead = compute_grouped_plan_aux_loss(
                            plan_logits_mb, pl_q
                        )
                        loss = loss + plan_aux_coef * pl_loss
                        plan_aux_v = float(pl_loss.item())
                        with torch.no_grad():
                            ep_plan_ok_t = ep_plan_ok_t + (pl_glogp.argmax(dim=-1) == pl_q.argmax(dim=-1)).sum()
                            ep_plan_n_t = ep_plan_n_t + pl_q.shape[0]
                            ep_plan_ent_t = ep_plan_ent_t + pl_ent
                            ep_plan_dead_t = ep_plan_dead_t + pl_dead
                            ep_plan_steps += 1
                    if (
                        plan_pg_active
                        and compute_plan_pg_loss_fn is not None
                        and plan_logits_mb is not None
                        and old_plan_idx is not None
                        and old_plan_lp is not None
                    ):
                        pl_pg_loss = compute_plan_pg_loss_fn(
                            plan_logits_mb,
                            old_plan_idx[idx],
                            plan_opt_adv[idx] if plan_opt_adv is not None else adv[idx],
                            entropy_coef=float(getattr(args, "plan_pg_ent_coef", 0.01)),
                            mask=plan_rev_mask[idx],
                            old_log_probs=old_plan_lp[idx],
                            clip_eps=float(args.clip_eps),
                        )
                        loss = loss + plan_pg_coef * pl_pg_loss
                        plan_pg_v = float(pl_pg_loss.item())
                    if args.cf_rank_coef > 0.0:
                        action_counts_mb = cm[idx].sum(dim=-1)
                        cf_valid = (action_counts_mb >= 2) & cm[idx].gather(1, act[idx].unsqueeze(1)).squeeze(1)
                        cf_loss = compute_ref_normalized_cf_dpo_loss(
                            new_lp,
                            ref_chosen_lp[idx],
                            cf_group_id[idx],
                            cf_scores[idx],
                            beta=float(getattr(args, "cf_dpo_beta", DEFAULT_CF_DPO_BETA)),
                            margin=float(args.cf_rank_margin),
                            action_counts=action_counts_mb,
                            valid_mask=cf_valid,
                            score_temp=float(args.cf_rank_temp),
                        )
                        loss = loss + float(args.cf_rank_coef) * cf_loss
                        cf_v = float(cf_loss.item())
                    p_thr: Optional[torch.Tensor] = None
                    if threat_kl_active or dual_anchor_needs_threat:
                        p_thr = resolve_safe_p_threat(
                            sid[idx],
                            cand_feat=cf[idx],
                            cand_mask=cm[idx],
                            world_feat=wf[idx, 0, :],
                            cap_risk_logit=cr_out.get("cap_risk_20t_logit"),
                            cap_risk_label=(cap_risk_label_t[idx] if cap_risk_label_t is not None else None),
                            cap_risk_valid=(cap_risk_valid_t[idx] if cap_risk_valid_t is not None else None),
                            cap_risk_head_trained=cap_risk_head_trained,
                        )
                    # Moving R-NaD symmetric KL magnet to pi_{k-1} (reverse KL clamps mass leaking onto p_ref~0 actions!)
                    if old_logits_ref is not None and (cur_ema_kl_coef > 0.0 or require_parity):
                        ref_lg = old_logits_ref[idx].float().masked_fill(~cm[idx], -1e9)
                        ref_p = F.softmax(ref_lg, dim=-1)
                        ref_lp = F.log_softmax(ref_lg, dim=-1)
                        fwd_kl = torch.where(cm[idx], ref_p * (ref_lp - lp_all), torch.zeros_like(ref_p)).sum(dim=-1).clamp(min=0.0)
                        rev_kl = torch.where(cm[idx], probs * (lp_all - ref_lp), torch.zeros_like(probs)).sum(dim=-1).clamp(min=0.0)
                        ema_kl_row = 0.5 * (fwd_kl + rev_kl)
                        w_kl_row = compute_ema_kl_row_weights(
                            sid[idx],
                            n_subsystems=bm.N_SUBSYSTEMS,
                            sub_kl_balance=sub_kl_balance,
                            sub_kl_mult=sub_kl_mult,
                            sub12_kl_mult=sub12_kl_mult,
                            threat_kl_peace_mult=threat_kl_peace_mult,
                            threat_kl_threat_mult=threat_kl_threat_mult,
                            p_threat=p_thr,
                            peace_anchor_mask=econ_anchor_mask,
                        )
                        ema_kl = (ema_kl_row * w_kl_row).mean()
                        loss = loss + cur_ema_kl_coef * ema_kl
                        ema_kl_v = float(ema_kl_row.mean().item())

                    # Dual-anchor frozen Arm D KL strictly on SUB 12 (unconditional) + peace-gated SUB 1 (*(1 - p_threat)).
                    # Reuses precomputed ref_logits_anchor with ZERO extra VRAM, ZERO extra forward passes, ZERO .item() syncs.
                    fzn_fwd_kl_for_log: Optional[torch.Tensor] = None
                    if dual_anchor_frozen_active:
                        fzn_lg = ref_logits_anchor[idx].float().masked_fill(~cm[idx], -1e9)
                        fzn_p = F.softmax(fzn_lg, dim=-1)
                        fzn_lp = F.log_softmax(fzn_lg, dim=-1)
                        fzn_fwd_kl = torch.where(cm[idx], fzn_p * (fzn_lp - lp_all), torch.zeros_like(fzn_p)).sum(dim=-1).clamp(min=0.0)
                        fzn_rev_kl = torch.where(cm[idx], probs * (lp_all - fzn_lp), torch.zeros_like(probs)).sum(dim=-1).clamp(min=0.0)
                        fzn_sym_kl_row = 0.5 * (fzn_fwd_kl + fzn_rev_kl)
                        dual_fzn_kl = compute_dual_anchor_frozen_kl_loss(
                            fzn_sym_kl_row,
                            sid[idx],
                            n_subsystems=bm.N_SUBSYSTEMS,
                            sub12_coef=dual_anchor_sub12_coef,
                            sub1_peace_coef=dual_anchor_sub1_peace_coef,
                            p_threat=p_thr,
                        )
                        loss = loss + dual_fzn_kl
                        ep_dual_fzn_kl_t = ep_dual_fzn_kl_t + dual_fzn_kl.detach()
                        fzn_fwd_kl_for_log = fzn_fwd_kl.detach()

                    # Accumulate per-subsystem policy drift vs active step anchor & critic predictions
                    with torch.no_grad():
                        step_src_logits = old_logits_ref[idx] if (is_dual_anchor and old_logits_ref is not None) else ref_logits_anchor[idx]
                        anc_lg = step_src_logits.float().masked_fill(~cm[idx], -1e9)
                        anc_p = F.softmax(anc_lg, dim=-1)
                        anc_lp = F.log_softmax(anc_lg, dim=-1)
                        row_kl = torch.where(cm[idx], anc_p * (anc_lp - lp_all.detach()), torch.zeros_like(anc_p)).sum(dim=-1).clamp(min=0.0)
                        row_kl_np = row_kl.cpu().numpy()
                        row_sid_np = sid[idx].cpu().numpy()
                        for sid_i, kl_i in zip(row_sid_np.tolist(), row_kl_np.tolist()):
                            if math.isfinite(kl_i) and 0 <= sid_i < bm.N_SUBSYSTEMS:
                                sub_kl_sum[sid_i] += kl_i
                                sub_kl_cnt[sid_i] += 1
                        if is_dual_anchor:
                            if fzn_fwd_kl_for_log is None:
                                fzn_lg_n = ref_logits_anchor[idx].float().masked_fill(~cm[idx], -1e9)
                                fzn_p_n = F.softmax(fzn_lg_n, dim=-1)
                                fzn_lp_n = F.log_softmax(fzn_lg_n, dim=-1)
                                fzn_fwd_kl_for_log = torch.where(
                                    cm[idx], fzn_p_n * (fzn_lp_n - lp_all.detach()), torch.zeros_like(fzn_p_n)
                                ).sum(dim=-1).clamp(min=0.0)
                            sid_mb = sid[idx].long().clamp(0, bm.N_SUBSYSTEMS - 1)
                            armd_row_kl = fzn_fwd_kl_for_log.double()
                            armd_fin = torch.isfinite(armd_row_kl)
                            armd_sub_kl_sum_t.scatter_add_(
                                0, sid_mb, torch.where(armd_fin, armd_row_kl, torch.zeros_like(armd_row_kl))
                            )
                            armd_sub_kl_cnt_t.scatter_add_(0, sid_mb, armd_fin.long())
                        ep_v_preds.append(cr_out["v_win"].detach().float().cpu().numpy())
                        ep_v_trues.append(ret[idx].detach().float().cpu().numpy())

                pres_v = 0.0
                if preserve is not None:
                    p_kl = preserve.sample_kl_loss(
                        model, args.preserve_batch, use_bf16=use_bf16, freeze_backbone=args.freeze_backbone
                    )
                    loss = loss + cur_preserve_coef * p_kl
                    pres_v = float(p_kl.item())

                sp_v = 0.0
                if space_tr is not None:
                    sp_idx = torch.randint(0, space_tr.N, (min(128, space_tr.N),), device=dev)
                    # Turn-invariant augmentation: randomize world_feat[:, 0, 0] (turn/330) across [0.15, 0.98]
                    # on half of samples so ERA_FUTURE Space closing fires 100% at Turn-0 T240..T325!
                    orig_t0 = space_tr.world_feat[sp_idx, 0, 0].clone()
                    if args.space_turn_aug:
                        aug_t = torch.empty((sp_idx.shape[0],), device=dev, dtype=orig_t0.dtype).uniform_(0.15, 0.98)
                        use_aug = torch.rand((sp_idx.shape[0],), device=dev) < 0.70
                        space_tr.world_feat[sp_idx, 0, 0] = torch.where(use_aug, aug_t, orig_t0)
                    sp_lg = space_tr.forward_idx(model, sp_idx, use_bf16=use_bf16, freeze_backbone=args.freeze_backbone)
                    sp_plan_logits = getattr(model, "_last_plan_logits", None)
                    if args.space_turn_aug:
                        space_tr.world_feat[sp_idx, 0, 0] = orig_t0
                    sp_lg = sp_lg.masked_fill(~space_tr.cand_mask[sp_idx], -1e9)
                    # Multi-positive marginal log-loss across byte-identical duplicate SS-part candidates
                    # (kills the 0.725 single-label CE floor that actively suppressed SS-part logits!)
                    ch_i = space_tr.chosen_idx[sp_idx]
                    ch_v = space_tr.cand_verb[sp_idx].gather(1, ch_i.unsqueeze(1))
                    ch_p = space_tr.cand_ptr[sp_idx].gather(1, ch_i.unsqueeze(1))
                    ch_f = space_tr.cand_feat[sp_idx].gather(1, ch_i.unsqueeze(1).unsqueeze(2).expand(-1, 1, space_tr.cand_feat.shape[-1]))
                    same_cand = (
                        space_tr.cand_mask[sp_idx]
                        & (space_tr.cand_verb[sp_idx] == ch_v)
                        & (space_tr.cand_ptr[sp_idx] == ch_p)
                        & ((space_tr.cand_feat[sp_idx] - ch_f).abs().amax(dim=-1) < 1e-4)
                    )
                    same_cand = same_cand.scatter(1, ch_i.unsqueeze(1), True)
                    log_z = torch.logsumexp(sp_lg, dim=-1)
                    log_pos = torch.logsumexp(sp_lg.masked_fill(~same_cand, -1e9), dim=-1)
                    sp_ce = (log_z - log_pos).mean()
                    loss = loss + float(args.space_coef) * sp_ce
                    sp_v = float(sp_ce.item())
                    if plan_aux_active and sp_plan_logits is not None and sp_plan_logits.requires_grad:
                        sp_pl_q = build_space_plan_soft_targets_torch(space_tr.world_feat[sp_idx, 0, :])
                        sp_pl_loss, sp_pl_glogp, _, _ = compute_grouped_plan_aux_loss(
                            sp_plan_logits, sp_pl_q
                        )
                        loss = loss + (0.25 * plan_aux_coef) * sp_pl_loss
                        plan_aux_v = plan_aux_v + 0.25 * float(sp_pl_loss.item())
                        with torch.no_grad():
                            ep_plan_ok_t = ep_plan_ok_t + (
                                sp_pl_glogp.argmax(dim=-1) == sp_pl_q.argmax(dim=-1)
                            ).sum()
                            ep_plan_n_t = ep_plan_n_t + sp_plan_logits.shape[0]

                loss.backward()
                head_gn = compute_per_head_grad_norms(model, n_subsystems=bm.N_SUBSYSTEMS)
                step_gru_gn = float(head_gn["mem_gru"])
                clip_stats = clip_ppo_param_group_grads(param_groups, actor_max_norm=1.0, critic_max_norm=1.0)
                opt.step()
                step_ms = (time.perf_counter() - step_t0) * 1000.0

                acc["pg"] += float(pg_loss.item())
                acc["vf"] += float(v_loss.item())
                acc["cf"] += cf_v
                acc["cap_risk"] += cap_risk_v
                acc["plan_aux"] += plan_aux_v
                acc["plan_pg"] += plan_pg_v
                acc["kl"] += float(approx_kl.item())
                acc["clip"] += float(clip_frac.item())
                acc["ent"] += float(ent.item())
                acc["beh_ent"] += float(beh_ent_raw.item())
                acc["ema_kl"] += ema_kl_v
                acc["pres"] += pres_v
                acc["sp"] += sp_v
                acc["mem_gru_grad_norm"] += step_gru_gn
                acc["actor_trunk_grad_norm"] += float(head_gn["actor_trunk"])
                acc["action_head_grad_norm"] += float(head_gn["action_head"])
                acc["critic_head_grad_norm"] += float(head_gn["critic_head"])
                acc["actor_clip_scale"] += float(clip_stats["actor_clip_scale"])
                acc["critic_clip_scale"] += float(clip_stats["critic_clip_scale"])
                for sid_g, gn_g in head_gn["sub_grad_norm_by_sub"].items():
                    sub_grad_norm_sum[int(sid_g)] += float(gn_g)
                acc["bptt_step_ms"] += step_ms
                acc["n"] += 1

            d = max(1, acc["n"])
            mean_approx_kl = acc["kl"] / d
            mean_ema_kl = acc["ema_kl"] / d
            ev_val = (
                compute_explained_variance(np.concatenate(ep_v_preds), np.concatenate(ep_v_trues))
                if ep_v_preds
                else 0.0
            )
            reuse_stats = compute_sample_reuse_stats(unique_decisions, cum_optimizer_samples)
            policy_drift_by_sub: Dict[int, Optional[float]] = {
                i: (round(float(sub_kl_sum[i] / sub_kl_cnt[i]), 6) if sub_kl_cnt[i] > 0 else None)
                for i in range(bm.N_SUBSYSTEMS)
            }
            head_grad_norms_ep = {
                "actor_trunk": round(acc["actor_trunk_grad_norm"] / d, 6),
                "action_head": round(acc["action_head_grad_norm"] / d, 6),
                "critic_head": round(acc["critic_head_grad_norm"] / d, 6),
                "mem_gru": round(acc["mem_gru_grad_norm"] / d, 6),
            }
            sub_grad_norm_by_sub_ep = {
                i: round(float(sub_grad_norm_sum[i] / d), 6)
                for i in range(bm.N_SUBSYSTEMS)
                if sub_kl_cnt[i] > 0 or sub_grad_norm_sum[i] > 0.0
            }
            stats_last = {
                "epoch": ep,
                "pg_loss": round(acc["pg"] / d, 5),
                "v_loss": round(acc["vf"] / d, 5),
                "approx_kl": round(mean_approx_kl, 5),
                "mean_ema_kl": (mean_ema_kl if acc["n"] and old_logits_ref is not None
                                and (cur_ema_kl_coef > 0.0 or require_parity) else None),
                "max_sub_kl": round(max((v for v in policy_drift_by_sub.values() if v is not None), default=0.0), 6),
                "sub_kl_12": policy_drift_by_sub.get(SUB_DIPLOMACY_PROACTIVE_ID),
                "clip_fraction": round(acc["clip"] / d, 5),
                "entropy": round(acc["ent"] / d, 5),
                "behavior_entropy": round(acc["beh_ent"] / d, 5),
                "explained_variance": round(ev_val, 5),
                "preserve_kl": round(acc["pres"] / d, 6),
                "space_ce": round(acc["sp"] / d, 5),
                "bptt_len": bptt_len,
                "bptt_burn_in": bptt_burn_in,
                "n_chunks": n_bptt_chunks,
                "mem_gru_grad_norm": round(acc["mem_gru_grad_norm"] / d, 6),
                "head_grad_norms": head_grad_norms_ep,
                "actor_clip_scale": round(acc["actor_clip_scale"] / d, 6),
                "critic_clip_scale": round(acc["critic_clip_scale"] / d, 6),
                "critic_grad_scale": round(float(critic_grad_scale_eff), 6),
                "sub_grad_norm_by_sub": sub_grad_norm_by_sub_ep,
                "bptt_step_ms": round(acc["bptt_step_ms"] / d, 3),
                "mem_drift_from_stored": round(
                    acc["mem_drift_sum"] / float(max(1, acc["mem_drift_cnt"])), 6
                ),
                **reuse_stats,
                "fraction_groups_with_outcome_flip": outcome_flip_frac,
                "policy_drift_by_subsystem": policy_drift_by_sub,
            }
            if args.cf_rank_coef > 0.0:
                stats_last["cf_rank_loss"] = round(acc["cf"] / d, 5)
            if is_dual_anchor:
                armd_sum_np = armd_sub_kl_sum_t.cpu().numpy()
                armd_cnt_np = armd_sub_kl_cnt_t.cpu().numpy()
                armd_drift_by_sub: Dict[int, Optional[float]] = {
                    i: (round(float(armd_sum_np[i] / armd_cnt_np[i]), 6) if armd_cnt_np[i] > 0 else None)
                    for i in range(bm.N_SUBSYSTEMS)
                }
                armd_vals = [v for v in armd_drift_by_sub.values() if v is not None]
                stats_last["dual_anchor_frozen_kl"] = round(float(ep_dual_fzn_kl_t.item()) / d, 6)
                stats_last["armd_sub_kl_1"] = armd_drift_by_sub.get(SUB_CITY_PRODUCTION_ID)
                stats_last["armd_sub_kl_12"] = armd_drift_by_sub.get(SUB_DIPLOMACY_PROACTIVE_ID)
                stats_last["armd_mean_sub_kl"] = (
                    round(float(sum(armd_vals) / len(armd_vals)), 6) if armd_vals else 0.0
                )
                stats_last["armd_policy_drift_by_subsystem"] = armd_drift_by_sub
            if cap_risk_active and ep_cap_probs:
                cap_m = compute_binary_calibration_metrics(
                    np.concatenate(ep_cap_probs),
                    np.concatenate(ep_cap_labels),
                    np.concatenate(ep_cap_valid),
                )
                n_cap_tot = int(cap_m["n_valid"]) + int(cap_m["n_censored"])
                stats_last["cap_risk_20t_loss"] = round(acc["cap_risk"] / d, 5)
                stats_last["cap_risk_20t_brier"] = (
                    round(float(cap_m["brier"]), 5) if math.isfinite(cap_m["brier"]) else None
                )
                stats_last["cap_risk_20t_auroc"] = (
                    round(float(cap_m["auroc"]), 5) if math.isfinite(cap_m["auroc"]) else None
                )
                stats_last["cap_risk_20t_valid_frac"] = round(float(cap_m["n_valid"]) / float(max(1, n_cap_tot)), 5)
                stats_last["cap_risk_20t_censored_frac"] = round(
                    float(cap_m["n_censored"]) / float(max(1, n_cap_tot)), 5
                )
            if plan_aux_active:
                ep_pl_n = int(ep_plan_n_t.item())
                ep_pl_ok = int(ep_plan_ok_t.item())
                stats_last["plan_aux_loss"] = round(acc["plan_aux"] / d, 5)
                stats_last["plan_entropy"] = (
                    round(float(ep_plan_ent_t.item()) / float(ep_plan_steps), 5) if ep_plan_steps > 0 else None
                )
                stats_last["plan_dead_slot_mass"] = (
                    round(float(ep_plan_dead_t.item()) / float(ep_plan_steps), 5) if ep_plan_steps > 0 else None
                )
                stats_last["plan_regime_acc"] = (
                    round(float(ep_pl_ok) / float(ep_pl_n), 5) if ep_pl_n > 0 else None
                )
            if plan_pg_active:
                stats_last["plan_pg_loss"] = round(acc["plan_pg"] / d, 5)
            if sub_kl_balance:
                for sid_i, kl_val in policy_drift_by_sub.items():
                    if kl_val is not None:
                        cur_m = float(sub_kl_mult[sid_i].item())
                        if kl_val > 1.25 * eff_target_kl:
                            sub_kl_mult[sid_i] = min(4.0, cur_m * 1.6)
                        elif kl_val < 0.50 * eff_target_kl:
                            sub_kl_mult[sid_i] = max(0.35, cur_m / 1.4)
                stats_last["sub_kl_mult"] = {
                    i: round(float(sub_kl_mult[i].item()), 3)
                    for i in range(bm.N_SUBSYSTEMS)
                    if sub_kl_cnt[i] > 0
                }
            if args.adaptive_kl:
                measured_kl = mean_ema_kl if (ema_kl_ctrl is not None) else mean_approx_kl
                if preserve_kl_ctrl is not None:
                    preserve_ctrl_kl = compute_preserve_kl_control_signal(
                        acc["pres"] / d,
                        float(stats_last["max_sub_kl"]),
                    )
                    stats_last["preserve_ctrl_kl"] = round(preserve_ctrl_kl, 6)
                    stats_last["preserve_beta"] = round(preserve_kl_ctrl.update(preserve_ctrl_kl), 5)
                if ema_kl_ctrl is not None:
                    stats_last["ema_kl_beta"] = round(ema_kl_ctrl.update(measured_kl), 5)

            jsonl_rec: Dict[str, Any] = {
                "timestamp_unix": round(time.time(), 3),
                "run_id": run_id,
                "trace_id": trace_id,
                **stats_last,
            }
            _append_metrics_jsonl(metrics_jsonl_path, jsonl_rec)

            tb_writer.add_scalar("losses/pg_loss", stats_last["pg_loss"], ep)
            tb_writer.add_scalar("losses/v_loss", stats_last["v_loss"], ep)
            tb_writer.add_scalar("losses/entropy", stats_last["entropy"], ep)
            tb_writer.add_scalar("diagnostics/approx_kl", stats_last["approx_kl"], ep)
            tb_writer.add_scalar("diagnostics/clip_fraction", stats_last["clip_fraction"], ep)
            tb_writer.add_scalar("diagnostics/explained_variance", stats_last["explained_variance"], ep)
            tb_writer.add_scalar("diagnostics/mem_gru_grad_norm", stats_last["mem_gru_grad_norm"], ep)
            tb_writer.add_scalar("diagnostics/bptt_step_ms", stats_last["bptt_step_ms"], ep)
            tb_writer.add_scalar("diagnostics/mem_drift_from_stored", stats_last["mem_drift_from_stored"], ep)
            tb_writer.add_scalar("diagnostics/unique_decisions", stats_last["unique_decisions"], ep)
            tb_writer.add_scalar("diagnostics/optimizer_samples", stats_last["optimizer_samples"], ep)
            tb_writer.add_scalar("diagnostics/sample_reuse_ratio", stats_last["sample_reuse_ratio"], ep)
            if outcome_flip_frac is not None:
                tb_writer.add_scalar("diagnostics/fraction_groups_with_outcome_flip", outcome_flip_frac, ep)
            if cap_risk_active and "cap_risk_20t_loss" in stats_last:
                tb_writer.add_scalar("losses/cap_risk_20t_loss", stats_last["cap_risk_20t_loss"], ep)
                if stats_last.get("cap_risk_20t_brier") is not None:
                    tb_writer.add_scalar("diagnostics/cap_risk_20t_brier", stats_last["cap_risk_20t_brier"], ep)
                if stats_last.get("cap_risk_20t_auroc") is not None:
                    tb_writer.add_scalar("diagnostics/cap_risk_20t_auroc", stats_last["cap_risk_20t_auroc"], ep)
                tb_writer.add_scalar("diagnostics/cap_risk_20t_valid_frac", stats_last["cap_risk_20t_valid_frac"], ep)
                tb_writer.add_scalar(
                    "diagnostics/cap_risk_20t_censored_frac", stats_last["cap_risk_20t_censored_frac"], ep
                )
            if plan_aux_active and "plan_aux_loss" in stats_last:
                tb_writer.add_scalar("losses/plan_aux_loss", stats_last["plan_aux_loss"], ep)
                if stats_last.get("plan_entropy") is not None:
                    tb_writer.add_scalar("diagnostics/plan_entropy", stats_last["plan_entropy"], ep)
                if stats_last.get("plan_dead_slot_mass") is not None:
                    tb_writer.add_scalar("diagnostics/plan_dead_slot_mass", stats_last["plan_dead_slot_mass"], ep)
                if stats_last.get("plan_regime_acc") is not None:
                    tb_writer.add_scalar("diagnostics/plan_regime_acc", stats_last["plan_regime_acc"], ep)
            if plan_pg_active and "plan_pg_loss" in stats_last:
                tb_writer.add_scalar("losses/plan_pg_loss", stats_last["plan_pg_loss"], ep)
            for sid_i, kl_val in policy_drift_by_sub.items():
                if kl_val is not None:
                    tb_writer.add_scalar(
                        f"policy_drift/{sid_i:02d}_{SUBSYSTEM_NAMES.get(sid_i, sid_i)}",
                        kl_val,
                        ep,
                    )

            print(f"[bnw-rl-train] ep {ep}/{args.epochs} {stats_last}", flush=True)
            stop_kl = (4.0 * eff_target_kl) if args.adaptive_kl else eff_target_kl
            # Early-stop & rollback on exact distribution KL OR any well-sampled subsystem blowing > max_sub_kl_stop OR approx_kl > 0.50
            # Guard tiny subsystem slices (e.g. SUB_RESEARCH at ~0.8% rows) with min-sample shrinkage so noise cannot roll back macro updates.
            early_stop_metric = mean_ema_kl if (old_logits_ref is not None and cur_ema_kl_coef > 0.0) else stats_last["approx_kl"]
            _eff_sub_drifts = {
                int(sid_i): float(v) * min(1.0, float(sub_kl_cnt[int(sid_i)]) / 512.0)
                for sid_i, v in policy_drift_by_sub.items()
                if v is not None and int(sub_kl_cnt[int(sid_i)]) >= 128
            }
            if _eff_sub_drifts:
                max_sub_drift_sid = max(_eff_sub_drifts, key=_eff_sub_drifts.get)
                max_sub_drift = float(_eff_sub_drifts[max_sub_drift_sid])
            else:
                max_sub_drift_sid = -1
                max_sub_drift = 0.0
            max_sub_stop = float(getattr(args, "max_sub_kl_stop", 0.05))
            kl_blown = (
                (eff_target_kl > 0 and early_stop_metric > stop_kl)
                or (max_sub_stop > 0.0 and max_sub_drift > max_sub_stop)
                or (stats_last["approx_kl"] > 0.50)
            )
            if kl_blown:
                _sid_lbl = f"{max_sub_drift_sid}:{SUBSYSTEM_NAMES.get(max_sub_drift_sid, 'none')}" if max_sub_drift_sid >= 0 else "none"
                print(
                    f"[bnw-rl-train] Early stop & ROLLBACK at ep {ep}: dist_kl={early_stop_metric:.5f}, "
                    f"max_sub_kl={max_sub_drift:.5f} ({_sid_lbl}), approx_kl={stats_last['approx_kl']:.5f}; "
                    f"reverting to safe pre-ep {ep - 1} weights!",
                    flush=True,
                )
                model.load_state_dict({k: v.to(dev) for k, v in pre_ep_state.items()})
                stats_last["rolled_back_to_epoch"] = ep - 1
                stats_last["rolled_back_sub_sid"] = max_sub_drift_sid
                break
            best_safe_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_safe_ep = ep
            # A rejected epoch must never lend credibility to the restored head.
            if cap_risk_active and ep_cap_probs and cap_m["n_valid"] > 0:
                cap_risk_head_trained |= any(
                    not torch.equal(t, pre_ep_state[k])
                    for k, t in best_safe_state.items()
                    if k.startswith("training_heads.cap_risk_20t_head.")
                )
    finally:
        tb_writer.flush()
        tb_writer.close()

    offline_val: Optional[Dict[str, Any]] = None
    if val_idx_t is not None and int(val_idx_t.shape[0]) > 0:
        model.eval()
        v_sub_sum = np.zeros((bm.N_SUBSYSTEMS,), dtype=np.float64)
        v_sub_cnt = np.zeros((bm.N_SUBSYSTEMS,), dtype=np.int64)
        v_sub_eff_cnt = np.zeros((bm.N_SUBSYSTEMS,), dtype=np.int64)
        v_sub_ent_sum = np.zeros((bm.N_SUBSYSTEMS,), dtype=np.float64)
        v_sub_flip_sum = np.zeros((bm.N_SUBSYSTEMS,), dtype=np.int64)
        v_sub_health_cnt = np.zeros((bm.N_SUBSYSTEMS,), dtype=np.int64)
        v_armd_sum = np.zeros((bm.N_SUBSYSTEMS,), dtype=np.float64)
        v_armd_cnt = np.zeros((bm.N_SUBSYSTEMS,), dtype=np.int64)
        v_cf_sum, v_cf_active_mb, v_cf_total_mb = 0.0, 0, 0
        v_cap_p, v_cap_l, v_cap_v = [], [], []
        v_preds_val, v_trues_val = [], []
        v_loss_val_sum, v_loss_val_cnt = 0.0, 0
        v_win_probs_val, v_win_labels_val, v_win_ep_ids_val = [], [], []
        # Calibrate win-return threshold strictly from train split realized MC returns vs binary
        # `official_outcome > 0` (zero val leak, avoiding false >=1.0 threshold on deity_v4_monotone).
        win_prob_thresh = 1.5 if v_win_max_eff >= 2.5 else 0.5
        if outcome_win_t is not None and int(train_idx_t.shape[0]) > 0:
            tr_mc = mc_returns_t[train_idx_t]
            tr_win_mask = outcome_win_t[train_idx_t] > 0.5
            if bool(tr_win_mask.any().item()) and bool((~tr_win_mask).any().item()):
                tr_win_mean = float(tr_mc[tr_win_mask].mean().item())
                tr_loss_mean = float(tr_mc[~tr_win_mask].mean().item())
                if math.isfinite(tr_win_mean) and math.isfinite(tr_loss_mean) and tr_win_mean > tr_loss_mean:
                    win_prob_thresh = 0.5 * (tr_win_mean + tr_loss_mean)
        win_sup_dev = model.training_heads.win_supports.to(device=dev)
        v_plan_loss_sum, v_plan_ent_sum, v_plan_dead_sum, v_plan_ok, v_plan_n = 0.0, 0.0, 0.0, 0, 0
        v_plan_sp_acc: Optional[float] = None
        val_idx_eval = sort_val_indices_by_cf_group(val_idx_t, cf_group_id)
        val_bptt_unrolled = False
        val_bptt_chunks: Optional[Dict[str, Any]] = None
        val_bptt_batches: List[np.ndarray] = []
        if bptt_len > 1 and bptt_ep_all is not None and bptt_turn_all is not None:
            val_idx_np = val_idx_t.detach().cpu().numpy()
            val_dec_order = (
                data["decision_id"].astype(np.int64, copy=False)[val_idx_np]
                if "decision_id" in data
                else None
            )
            val_bptt_chunks = build_recurrent_turn_chunks(
                bptt_ep_all[val_idx_np],
                bptt_turn_all[val_idx_np],
                val_idx_np,
                bptt_len=bptt_len,
                burn_in=bptt_burn_in,
                decision_order=val_dec_order,
            )
            if int(val_bptt_chunks["n_chunks"]) > 0:
                val_bptt_buckets = compute_bptt_chunk_world_buckets(
                    val_bptt_chunks, world_len_t, l_world_stored
                )
                val_bptt_batches = build_length_bucketed_bptt_minibatches(
                    val_bptt_chunks["chunk_active_dec_counts"],
                    val_bptt_buckets,
                    args.minibatch_size,
                    bucket_target_scales=bptt_bucket_scales,
                )
                val_bptt_unrolled = bool(val_bptt_batches)

        with torch.no_grad():
            val_iter = (
                val_bptt_batches
                if val_bptt_unrolled
                else [
                    val_idx_eval[s : s + args.minibatch_size]
                    for s in range(0, int(val_idx_eval.shape[0]), args.minibatch_size)
                ]
            )
            for v_item in val_iter:
                if val_bptt_unrolled:
                    assert val_bptt_chunks is not None
                    v_bptt_out = unroll_bptt_chunk_minibatch(
                        model,
                        val_bptt_chunks,
                        v_item,
                        wf=wf,
                        wt=wt,
                        wm=wm,
                        wqr=wqr,
                        wrel_p=wrel_p,
                        mp=mp,
                        plan_probs_override_t=plan_probs_override_t,
                        map_w=map_w,
                        dev=dev,
                        use_bf16=use_bf16,
                        freeze_backbone=True,
                        unpack_rel_fn=_unpack_rel_2bit_gpu,
                        autocast_ctx_fn=_autocast_ctx,
                        world_len=world_len_t,
                        l_stored=l_world_stored,
                    )
                    vidx = v_bptt_out["idx"]
                    H_w = v_bptt_out["H_w"]
                    mem_n = v_bptt_out["mem_n"]
                    v_plan_logits = v_bptt_out["plan_logits"]
                    v_ws_pma = v_bptt_out["ws_pma"]
                    l_mb = int(v_bptt_out["l_world"])
                    _val_score_cap = int(vram_max_score_rows.get(l_mb, 0) or 0)
                    with _autocast_ctx(dev, use_bf16):
                        lg = score_actions_vram_safe(
                            model,
                            H_w, wm[vidx, :l_mb], wqr[vidx, :l_mb], af[vidx], aqr[vidx], sid[vidx],
                            cf[vidx], cv[vidx], cp[vidx], cr[vidx], cm[vidx],
                            map_w=map_w, use_sdpa=True,
                            max_chunk_rows=_val_score_cap,
                            use_checkpoint=False,
                        )
                        cr_out = model.compute_critic_and_aux(
                            H_w, wm[vidx, :l_mb], mem_n, rl_critic_only=True,
                            include_cap_risk=(cap_risk_label_t is not None and cap_risk_valid_t is not None),
                            world_summary=v_ws_pma,
                        )
                else:
                    vidx = v_item
                    l_mb = _resolve_mb_world_len(world_len_t, vidx, l_world_stored)
                    wrel = _unpack_rel_2bit_varlen_gpu(wrel_p[vidx], l_src=l_world_stored, l_trim=l_mb)
                    ppo_vidx = plan_probs_override_t[vidx] if plan_probs_override_t is not None else None
                    with _autocast_ctx(dev, use_bf16):
                        H_w, mem_n, _ = model.encode_world(
                            wf[vidx, :l_mb], wt[vidx, :l_mb], wm[vidx, :l_mb], wqr[vidx, :l_mb],
                            world_rel=wrel, mem_prev=mp[vidx], map_w=map_w,
                            plan_probs_override=ppo_vidx, use_sdpa=True,
                        )
                        v_plan_logits = getattr(model, "_last_plan_logits", None)
                        lg = model.score_actions(
                            H_w, wm[vidx, :l_mb], wqr[vidx, :l_mb], af[vidx], aqr[vidx], sid[vidx],
                            cf[vidx], cv[vidx], cp[vidx], cr[vidx], cm[vidx], map_w=map_w, use_sdpa=True,
                        )
                        cr_out = model.compute_critic_and_aux(
                            H_w, wm[vidx, :l_mb], mem_n, rl_critic_only=True,
                            include_cap_risk=(cap_risk_label_t is not None and cap_risk_valid_t is not None),
                            world_summary=getattr(model, "_last_pma_summary", None),
                        )
                v_lg_mb = cr_out["v_win_logits"].float()
                # Evaluate held-out critic metrics against independent realized MC `mc_returns_t`
                # (NOT self-referential `gae_ret_t` which mixes in `old_val`!).
                v_mb_loss = hl_gauss_loss(
                    v_lg_mb,
                    mc_returns_t[vidx].clamp(v_win_min_eff, v_win_max_eff),
                    model.training_heads.win_supports,
                    model.training_heads.win_sigma,
                )
                n_vmb = int(vidx.shape[0])
                v_loss_val_sum += float(v_mb_loss.item()) * float(n_vmb)
                v_loss_val_cnt += n_vmb
                v_preds_val.append(cr_out["v_win"].float().cpu().numpy())
                v_trues_val.append(mc_returns_t[vidx].float().cpu().numpy())
                if outcome_win_t is not None:
                    v_probs_mb = F.softmax(v_lg_mb, dim=-1)
                    p_win_mb = (
                        v_probs_mb * (win_sup_dev >= win_prob_thresh).float().unsqueeze(0)
                    ).sum(dim=-1).clamp(0.0, 1.0)
                    vidx_np_mb = vidx.detach().cpu().numpy()
                    # Exclude censored truncated scenario rows (done[-1]==False) from pure-victory
                    # Brier/AUROC calibration when complete episodes exist in this minibatch.
                    comp_mb_np = ~trunc_row_mask_np[vidx_np_mb]
                    if bool(np.any(comp_mb_np)):
                        v_win_probs_val.append(p_win_mb.cpu().numpy()[comp_mb_np])
                        v_win_labels_val.append(outcome_win_t[vidx].cpu().numpy()[comp_mb_np])
                        v_win_ep_ids_val.append(ep_ids_all_np[vidx_np_mb][comp_mb_np])
                lg_f = lg.float()
                lg_new_masked = lg_f.masked_fill(~cm[vidx], -1e9)
                lp_all = F.log_softmax(lg_new_masked, dim=-1)
                p_new_all = lp_all.exp()
                new_lp = lp_all.gather(1, act[vidx].unsqueeze(1)).squeeze(1)
                step_v_logits = old_logits_ref[vidx] if (is_dual_anchor and old_logits_ref is not None) else ref_logits_anchor[vidx]
                anc_lg = step_v_logits.float().masked_fill(~cm[vidx], -1e9)
                anc_p = F.softmax(anc_lg, dim=-1)
                anc_lp = F.log_softmax(anc_lg, dim=-1)
                rkl = torch.where(cm[vidx], anc_p * (anc_lp - lp_all), torch.zeros_like(anc_p)).sum(dim=-1).clamp(min=0.0)
                v_sid_np = sid[vidx].cpu().numpy().astype(np.int64, copy=False)
                v_sid_list = v_sid_np.tolist()
                for sid_i, kl_i in zip(v_sid_list, rkl.cpu().numpy().tolist()):
                    if math.isfinite(kl_i) and 0 <= sid_i < bm.N_SUBSYSTEMS:
                        v_sub_sum[sid_i] += kl_i
                        v_sub_cnt[sid_i] += 1
                parent_v_logits = old_logits_ref[vidx] if old_logits_ref is not None else ref_logits_anchor[vidx]
                parent_lg = parent_v_logits.float().masked_fill(~cm[vidx], -1e9)
                v_cand_cnt_np = cm[vidx].sum(dim=-1).cpu().numpy().astype(np.int64, copy=False)
                v_row_ent_np = (
                    -torch.where(cm[vidx], p_new_all * lp_all, torch.zeros_like(p_new_all))
                    .sum(dim=-1)
                    .cpu()
                    .numpy()
                    .astype(np.float64, copy=False)
                )
                v_row_flip_np = (
                    (lg_new_masked.argmax(dim=-1) != parent_lg.argmax(dim=-1))
                    .cpu()
                    .numpy()
                    .astype(np.int64, copy=False)
                )
                v_valid_sub = (v_cand_cnt_np >= 1) & (v_sid_np >= 0) & (v_sid_np < bm.N_SUBSYSTEMS)
                if np.any(v_valid_sub):
                    s_ok = v_sid_np[v_valid_sub]
                    np.add.at(v_sub_health_cnt, s_ok, 1)
                    np.add.at(v_sub_eff_cnt, s_ok, (v_cand_cnt_np[v_valid_sub] >= 2).astype(np.int64))
                    np.add.at(
                        v_sub_ent_sum,
                        s_ok,
                        np.where(np.isfinite(v_row_ent_np[v_valid_sub]), v_row_ent_np[v_valid_sub], 0.0),
                    )
                    np.add.at(v_sub_flip_sum, s_ok, v_row_flip_np[v_valid_sub])
                if is_dual_anchor:
                    armd_lg = ref_logits_anchor[vidx].float().masked_fill(~cm[vidx], -1e9)
                    armd_p = F.softmax(armd_lg, dim=-1)
                    armd_lp = F.log_softmax(armd_lg, dim=-1)
                    armd_rkl = torch.where(cm[vidx], armd_p * (armd_lp - lp_all), torch.zeros_like(armd_p)).sum(dim=-1).clamp(min=0.0)
                    for sid_i, kl_i in zip(v_sid_list, armd_rkl.cpu().numpy().tolist()):
                        if math.isfinite(kl_i) and 0 <= sid_i < bm.N_SUBSYSTEMS:
                            v_armd_sum[sid_i] += kl_i
                            v_armd_cnt[sid_i] += 1
                if args.cf_rank_coef > 0.0:
                    v_action_counts = cm[vidx].sum(dim=-1)
                    cf_valid = (v_action_counts >= 2) & cm[vidx].gather(1, act[vidx].unsqueeze(1)).squeeze(1)
                    v_cf_mb = float(
                        compute_ref_normalized_cf_dpo_loss(
                            new_lp,
                            ref_chosen_lp[vidx],
                            cf_group_id[vidx],
                            cf_scores[vidx],
                            beta=float(getattr(args, "cf_dpo_beta", DEFAULT_CF_DPO_BETA)),
                            margin=float(args.cf_rank_margin),
                            action_counts=v_action_counts,
                            valid_mask=cf_valid,
                            score_temp=float(args.cf_rank_temp),
                        ).item()
                    )
                    v_cf_total_mb += 1
                    if v_cf_mb > 0.0:
                        v_cf_sum += v_cf_mb
                        v_cf_active_mb += 1
                if (cap_risk_head_trained and cap_risk_label_t is not None
                        and cap_risk_valid_t is not None and "cap_risk_20t_logit" in cr_out):
                    v_cap_p.append(torch.sigmoid(cr_out["cap_risk_20t_logit"].float()).cpu().numpy())
                    v_cap_l.append(cap_risk_label_t[vidx].cpu().numpy())
                    v_cap_v.append(cap_risk_valid_t[vidx].cpu().numpy())
                if (
                    plan_aux_active
                    and v_plan_logits is not None
                    and plan_soft_tgt_t is not None
                ):
                    v_pl_q = plan_soft_tgt_t[vidx]
                    v_pl_cnt = int(v_pl_q.shape[0])
                    if v_pl_cnt > 0:
                        v_pl_loss, v_pl_glogp, v_pl_ent, v_pl_dead = compute_grouped_plan_aux_loss(
                            v_plan_logits, v_pl_q
                        )
                        v_plan_loss_sum += float(v_pl_loss.item()) * float(v_pl_cnt)
                        v_plan_ent_sum += float(v_pl_ent.item()) * float(v_pl_cnt)
                        v_plan_dead_sum += float(v_pl_dead.item()) * float(v_pl_cnt)
                        v_plan_ok += int((v_pl_glogp.argmax(dim=-1) == v_pl_q.argmax(dim=-1)).sum().item())
                        v_plan_n += v_pl_cnt
            val_sp_ce = None
            if space_tr is not None and space_tr.N > 0:
                sp_idx = torch.arange(min(256, space_tr.N), device=dev)
                sp_lg = space_tr.forward_idx(model, sp_idx, use_bf16=use_bf16, freeze_backbone=False)
                v_sp_plan_logits = getattr(model, "_last_plan_logits", None)
                sp_lg = sp_lg.masked_fill(~space_tr.cand_mask[sp_idx], -1e9)
                v_ch_i = space_tr.chosen_idx[sp_idx]
                v_ch_v = space_tr.cand_verb[sp_idx].gather(1, v_ch_i.unsqueeze(1))
                v_ch_p = space_tr.cand_ptr[sp_idx].gather(1, v_ch_i.unsqueeze(1))
                v_ch_f = space_tr.cand_feat[sp_idx].gather(1, v_ch_i.unsqueeze(1).unsqueeze(2).expand(-1, 1, space_tr.cand_feat.shape[-1]))
                v_same = (
                    space_tr.cand_mask[sp_idx]
                    & (space_tr.cand_verb[sp_idx] == v_ch_v)
                    & (space_tr.cand_ptr[sp_idx] == v_ch_p)
                    & ((space_tr.cand_feat[sp_idx] - v_ch_f).abs().amax(dim=-1) < 1e-4)
                ).scatter(1, v_ch_i.unsqueeze(1), True)
                val_sp_ce = round(float((torch.logsumexp(sp_lg, dim=-1) - torch.logsumexp(sp_lg.masked_fill(~v_same, -1e9), dim=-1)).mean().item()), 5)
                if plan_aux_active and v_sp_plan_logits is not None:
                    v_sp_q = build_space_plan_soft_targets_torch(space_tr.world_feat[sp_idx, 0, :])
                    _, v_sp_glogp, _, _ = compute_grouped_plan_aux_loss(v_sp_plan_logits, v_sp_q)
                    sp_mask = v_sp_q.argmax(dim=-1) == PLAN_GROUP_SPACE_CLOSING
                    if bool(sp_mask.any().item()):
                        v_plan_sp_acc = round(
                            float((v_sp_glogp.argmax(dim=-1)[sp_mask] == PLAN_GROUP_SPACE_CLOSING).float().mean().item()),
                            5,
                        )
                    else:
                        v_plan_sp_acc = None
        v_drift = {i: round(float(v_sub_sum[i] / v_sub_cnt[i]), 6) for i in range(bm.N_SUBSYSTEMS) if v_sub_cnt[i] > 0}
        v_max_sub_kl, v_max_sub_kl_sid, _v_shrunk_drift = compute_shrunk_max_sub_kl(
            v_drift,
            v_sub_cnt,
            min_samples=DEFAULT_VAL_MAX_SUB_KL_MIN_SAMPLES,
            full_weight_samples=DEFAULT_VAL_MAX_SUB_KL_FULL_WEIGHT_SAMPLES,
        )
        v_max_sub_kl_raw = round(max(v_drift.values()), 6) if v_drift else 0.0
        v_armd_drift = (
            {i: round(float(v_armd_sum[i] / v_armd_cnt[i]), 6) for i in range(bm.N_SUBSYSTEMS) if v_armd_cnt[i] > 0}
            if is_dual_anchor
            else {}
        )
        v_cap_auroc = None
        if v_cap_p:
            v_cm = compute_binary_calibration_metrics(np.concatenate(v_cap_p), np.concatenate(v_cap_l), np.concatenate(v_cap_v))
            if math.isfinite(v_cm["auroc"]):
                v_cap_auroc = round(float(v_cm["auroc"]), 5)
        v_preds_cat = np.concatenate(v_preds_val) if v_preds_val else np.empty((0,), dtype=np.float32)
        v_trues_cat = np.concatenate(v_trues_val) if v_trues_val else np.empty((0,), dtype=np.float32)
        val_ev_val = (
            round(float(compute_explained_variance(v_preds_cat, v_trues_cat)), 5)
            if v_preds_cat.size > 0
            else None
        )
        val_target_std = round(float(np.std(v_trues_cat)), 5) if v_trues_cat.size > 0 else None
        val_pred_std = round(float(np.std(v_preds_cat)), 5) if v_preds_cat.size > 0 else None
        val_idx_np_stat = val_idx_t.detach().cpu().numpy()
        val_n_episodes = int(np.unique(ep_ids_all_np[val_idx_np_stat]).size) if val_idx_np_stat.size > 0 else 0
        val_v_loss_val = round(float(v_loss_val_sum / float(v_loss_val_cnt)), 5) if v_loss_val_cnt > 0 else None
        val_win_brier_val = (
            round(
                float(np.mean((np.concatenate(v_win_probs_val) - np.concatenate(v_win_labels_val)) ** 2)),
                5,
            )
            if v_win_probs_val
            else None
        )
        val_win_ep_cal = (
            compute_episode_win_calibration(
                np.concatenate(v_win_probs_val),
                np.concatenate(v_win_labels_val),
                np.concatenate(v_win_ep_ids_val),
            )
            if v_win_probs_val and v_win_ep_ids_val
            else None
        )
        val_sub_sample_count = {
            i: int(v_sub_health_cnt[i]) for i in range(bm.N_SUBSYSTEMS) if v_sub_health_cnt[i] > 0
        }
        val_sub_effective_sample_count = {
            i: int(v_sub_eff_cnt[i]) for i in range(bm.N_SUBSYSTEMS) if v_sub_health_cnt[i] > 0
        }
        val_sub_mean_entropy = {
            i: round(float(v_sub_ent_sum[i] / float(v_sub_health_cnt[i])), 6)
            for i in range(bm.N_SUBSYSTEMS)
            if v_sub_health_cnt[i] > 0
        }
        parent_vs_child_flip_rate_by_sub = {
            i: round(float(v_sub_flip_sum[i] / float(v_sub_health_cnt[i])), 6)
            for i in range(bm.N_SUBSYSTEMS)
            if v_sub_health_cnt[i] > 0
        }
        offline_val = {
            "n_val": int(val_idx_t.shape[0]),
            "val_n_seeds": int(val_split_info.get("val_n_seeds", 0)),
            "val_n_episodes": val_n_episodes,
            "val_pos_seeds": int(val_split_info.get("val_pos_seeds", 0)),
            "val_neg_seeds": int(val_split_info.get("val_neg_seeds", 0)),
            "val_stratified": bool(val_split_info.get("stratified", False)),
            "val_bptt_unrolled": bool(val_bptt_unrolled),
            "val_target_std": val_target_std,
            "val_pred_std": val_pred_std,
            "val_explained_variance": val_ev_val,
            "val_v_loss": val_v_loss_val,
            "val_win_brier": val_win_brier_val,
            "val_win_brier_episode": (
                val_win_ep_cal["val_win_brier_episode"] if val_win_ep_cal is not None else None
            ),
            "val_win_auroc_episode": (
                val_win_ep_cal["val_win_auroc_episode"] if val_win_ep_cal is not None else None
            ),
            "val_win_sep_episode": (
                val_win_ep_cal["val_win_sep_episode"] if val_win_ep_cal is not None else None
            ),
            "val_win_auc_or_sep": (
                val_win_ep_cal["val_win_auc_or_sep"] if val_win_ep_cal is not None else None
            ),
            "val_win_ep_n": (val_win_ep_cal["val_win_ep_n"] if val_win_ep_cal is not None else 0),
            "val_win_ep_pos": (val_win_ep_cal["val_win_ep_pos"] if val_win_ep_cal is not None else 0),
            "val_win_ep_neg": (val_win_ep_cal["val_win_ep_neg"] if val_win_ep_cal is not None else 0),
            "val_win_prob_thresh": round(float(win_prob_thresh), 4) if v_win_probs_val else None,
            "val_cap_risk_auroc": v_cap_auroc,
            "val_cf_rank_loss": (
                round(v_cf_sum / float(v_cf_active_mb), 5)
                if v_cf_active_mb > 0
                else (0.0 if v_cf_total_mb > 0 else None)
            ),
            "val_cf_active_mb_frac": (
                round(float(v_cf_active_mb) / float(v_cf_total_mb), 5)
                if v_cf_total_mb > 0
                else None
            ),
            "val_cap_risk_20t_auroc": v_cap_auroc,
            "val_space_ce": val_sp_ce,
            "val_max_sub_kl": v_max_sub_kl,
            "val_max_sub_kl_sid": v_max_sub_kl_sid,
            "val_max_sub_kl_raw": v_max_sub_kl_raw,
            "val_mean_sub_kl": round(float(sum(v_drift.values()) / max(1, len(v_drift))), 6) if v_drift else 0.0,
            "val_sub_kl_12": v_drift.get(SUB_DIPLOMACY_PROACTIVE_ID),
            "sub_kl_12": v_drift.get(SUB_DIPLOMACY_PROACTIVE_ID),
            "val_policy_drift_by_subsystem": v_drift,
            "val_sub_sample_count": val_sub_sample_count,
            "val_sub_effective_sample_count": val_sub_effective_sample_count,
            "val_sub_mean_entropy": val_sub_mean_entropy,
            "parent_vs_child_flip_rate_by_sub": parent_vs_child_flip_rate_by_sub,
        }
        if is_dual_anchor:
            offline_val["val_armd_sub_kl_1"] = v_armd_drift.get(SUB_CITY_PRODUCTION_ID)
            offline_val["val_armd_sub_kl_12"] = v_armd_drift.get(SUB_DIPLOMACY_PROACTIVE_ID)
            offline_val["val_armd_mean_sub_kl"] = (
                round(float(sum(v_armd_drift.values()) / max(1, len(v_armd_drift))), 6)
                if v_armd_drift
                else 0.0
            )
            offline_val["val_armd_policy_drift_by_subsystem"] = v_armd_drift
        if plan_aux_active:
            v_pl_loss_val = round(v_plan_loss_sum / float(v_plan_n), 5) if v_plan_n > 0 else None
            v_pl_ent_val = round(v_plan_ent_sum / float(v_plan_n), 5) if v_plan_n > 0 else None
            v_pl_dead_val = round(v_plan_dead_sum / float(v_plan_n), 5) if v_plan_n > 0 else None
            v_pl_acc_val = round(float(v_plan_ok) / float(v_plan_n), 5) if v_plan_n > 0 else None
            offline_val["plan_aux_loss"] = v_pl_loss_val
            offline_val["plan_entropy"] = v_pl_ent_val
            offline_val["plan_dead_slot_mass"] = v_pl_dead_val
            offline_val["plan_regime_acc"] = v_pl_acc_val
            offline_val["val_plan_aux_loss"] = v_pl_loss_val
            offline_val["val_plan_entropy"] = v_pl_ent_val
            offline_val["val_plan_dead_slot_mass"] = v_pl_dead_val
            offline_val["val_plan_regime_acc"] = v_pl_acc_val
            if v_plan_sp_acc is not None:
                offline_val["val_plan_space_acc"] = v_plan_sp_acc
        print(f"[bnw-rl-train] offline_val={offline_val}", flush=True)

    out_p.parent.mkdir(parents=True, exist_ok=True)
    export_cvfc_binary(model, out_p)
    save_sidecar_arg = str(getattr(args, "save_critic_sidecar", "") or "").strip()
    out_critic_sidecar = Path(save_sidecar_arg) if save_sidecar_arg else critic_sidecar_path(out_p)
    save_critic_sidecar(model, out_critic_sidecar, cap_risk_head_trained=cap_risk_head_trained)
    raw_rho_bar_rep = getattr(args, "vtrace_rho_bar", None)
    if raw_rho_bar_rep is not None:
        eff_rho_bar_rep = float(raw_rho_bar_rep) if float(raw_rho_bar_rep) > 0.0 else None
    else:
        eff_rho_bar_rep = 1.2 if args.use_behavior_logp else None
    rep = {
        "run_id": run_id,
        "trace_id": trace_id,
        "anchor_mode": resolved_anchor_mode,
        "effective_anchor_cvfc": ref_path,
        "same_anchor_as_init": same_ref_as_init,
        "frozen_anchor_cvfc": (
            frozen_anchor_path
            if is_dual_anchor
            else (str(anchor_info["frozen_ref_path"]) if anchor_info.get("frozen_ref_path") is not None else None)
        ),
        "dual_anchor_sub12_coef": dual_anchor_sub12_coef,
        "dual_anchor_sub1_peace_coef": dual_anchor_sub1_peace_coef,
        "old_logp_source": old_lp_source,
        "behavior_old_lp_frac": round(float(beh_lp_frac), 5),
        "behavior_old_lp_stats": beh_logp_stats,
        "has_behavior_temp": has_behavior_temp,
        "behavior_temp_mean": round(float(behavior_temp_mean), 5),
        "ppo_macro_mixture_rows": int((eps_t > 0).sum().item()) if eps_t is not None else 0,
        "step0_approx_kl": step0_approx_kl,
        "step0_clip_fraction": step0_clip_fraction,
        "step0_bptt_probe_len": probe_len,
        "step0_bptt_approx_kl": step0_bptt_approx_kl,
        "step0_bptt_mem_drift": step0_bptt_mem_drift,
        "bptt_mean_turns_per_chunk": bptt_mean_turns_per_chunk,
        "bptt_mean_decisions_per_chunk": bptt_mean_decisions_per_chunk,
        "mem_drift_coef": mem_drift_coef,
        "critic_warmfit_mode": critic_warmfit_mode,
        "critic_warmfit_info": critic_warmfit_info,
        "critic_target_mode": "realized_mc_returns",
        "old_val_ev_train": old_val_ev_train,
        "old_val_ev_val": old_val_ev_val,
        "optimizer_lrs": opt_lr_info,
        "crn_grpo_multi_ep_frac": adv_norm_stats["crn_grpo_multi_ep_frac"],
        "crn_grpo_multi_ep_groups": adv_norm_stats["crn_grpo_multi_ep_groups"],
        "crn_grpo_fallback_diff_frac": adv_norm_stats["crn_grpo_fallback_diff_frac"],
        "dr_grpo": adv_norm_stats.get("dr_grpo", False),
        "dr_grpo_global_scale": adv_norm_stats.get("dr_grpo_global_scale", 1.0),
        "dynamic_sampling_min_std": adv_norm_stats.get("dynamic_sampling_min_std", 0.0),
        "dynamic_sampling_dropped_groups": adv_norm_stats.get("dynamic_sampling_dropped_groups", 0),
        "dynamic_sampling_dropped_frac": adv_norm_stats.get("dynamic_sampling_dropped_frac", 0.0),
        "clip_eps_high": float(args.clip_eps_high) if getattr(args, "clip_eps_high", None) is not None else float(args.clip_eps),
        "pbrs_stats": pbrs_stats,
        "plan_probs_override_active": bool(plan_probs_override_t is not None),
        "plan_probs_override_frac": round(float(plan_probs_override_frac), 5),
        "v_win_min": round(float(v_win_min_eff), 4),
        "v_win_max": round(float(v_win_max_eff), 4),
        "v_win_clamped_frac": round(float(v_win_clamped_frac), 6),
        "init_critic_sidecar": critic_sidecar_info.get("path"),
        "critic_sidecar_loaded": bool(critic_sidecar_info.get("loaded", False)),
        "cap_risk_head_trained": cap_risk_head_trained,
        "out_critic_sidecar": str(out_critic_sidecar),
        "val_explained_variance": (offline_val["val_explained_variance"] if offline_val is not None else None),
        "val_v_loss": (offline_val["val_v_loss"] if offline_val is not None else None),
        "val_win_brier": (offline_val["val_win_brier"] if offline_val is not None else None),
        "val_win_brier_episode": (offline_val["val_win_brier_episode"] if offline_val is not None else None),
        "val_win_auroc_episode": (offline_val["val_win_auroc_episode"] if offline_val is not None else None),
        "val_win_sep_episode": (offline_val["val_win_sep_episode"] if offline_val is not None else None),
        "val_win_auc_or_sep": (offline_val["val_win_auc_or_sep"] if offline_val is not None else None),
        "val_sub_sample_count": (offline_val["val_sub_sample_count"] if offline_val is not None else {}),
        "val_sub_effective_sample_count": (
            offline_val["val_sub_effective_sample_count"] if offline_val is not None else {}
        ),
        "val_sub_mean_entropy": (offline_val["val_sub_mean_entropy"] if offline_val is not None else {}),
        "parent_vs_child_flip_rate_by_sub": (
            offline_val["parent_vs_child_flip_rate_by_sub"] if offline_val is not None else {}
        ),
        "head_grad_norms": stats_last.get("head_grad_norms", {}),
        "actor_clip_scale": stats_last.get("actor_clip_scale"),
        "critic_clip_scale": stats_last.get("critic_clip_scale"),
        "critic_grad_scale": round(float(critic_grad_scale_eff), 6),
        "sub_grad_norm_by_sub": stats_last.get("sub_grad_norm_by_sub", {}),
        "val_cap_risk_auroc": (offline_val["val_cap_risk_auroc"] if offline_val is not None else None),
        "vtrace_rho_bar": eff_rho_bar_rep,
        "advantage_mode": adv_mode,
        "gamma_turn": gamma_turn_eff,
        "gae_lambda": gae_lambda_eff,
        "bptt_len": bptt_len,
        "bptt_burn_in": bptt_burn_in,
        "n_chunks": n_bptt_chunks,
        "mem_gru_grad_norm": stats_last.get("mem_gru_grad_norm", 0.0),
        "bptt_step_ms": stats_last.get("bptt_step_ms", 0.0),
        "mem_drift_from_stored": stats_last.get("mem_drift_from_stored", 0.0),
        "cf_dpo_beta": float(getattr(args, "cf_dpo_beta", DEFAULT_CF_DPO_BETA)),
        "sub12_kl_mult": sub12_kl_mult,
        "threat_kl_peace_mult": threat_kl_peace_mult,
        "peace_kl_anchor_subsystems": list(PEACE_KL_ANCHOR_SUBSYSTEMS),
        "plan_pg_requested_coef": requested_plan_pg_coef,
        "plan_pg_active": plan_pg_active,
        "plan_pg_disabled_reason": plan_pg_disabled_reason,
        "plan_pg_coef": plan_pg_coef,
        "plan_pg_smdp": plan_pg_smdp,
        "plan_smdp_stats": plan_smdp_stats,
        "n_samples": N,
        "unique_decisions": unique_decisions,
        "optimizer_samples": cum_optimizer_samples,
        "sample_reuse_ratio": compute_sample_reuse_stats(unique_decisions, cum_optimizer_samples)["sample_reuse_ratio"],
        "fraction_groups_with_outcome_flip": outcome_flip_frac,
        "wall_s": round(time.perf_counter() - t0, 2),
        "out_cvfc": str(out_p),
        "metrics_jsonl": str(metrics_jsonl_path),
        "last_epoch": stats_last,
        "offline_val": offline_val,
    }
    if is_dual_anchor:
        rep["val_max_sub_kl"] = (
            offline_val["val_max_sub_kl"] if offline_val is not None else stats_last.get("max_sub_kl")
        )
        rep["val_armd_sub_kl_1"] = (
            offline_val["val_armd_sub_kl_1"] if offline_val is not None else stats_last.get("armd_sub_kl_1")
        )
        rep["val_armd_sub_kl_12"] = (
            offline_val["val_armd_sub_kl_12"] if offline_val is not None else stats_last.get("armd_sub_kl_12")
        )
        rep["val_armd_mean_sub_kl"] = (
            offline_val["val_armd_mean_sub_kl"] if offline_val is not None else stats_last.get("armd_mean_sub_kl")
        )
    if args.metrics_json:
        mp_out = Path(args.metrics_json)
        mp_out.parent.mkdir(parents=True, exist_ok=True)
        mp_out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"[bnw-rl-train] Exported -> {out_p} ({rep['wall_s']}s)", flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Real-BNW On-Policy Fleet PPO / CISPO Collector & Trainer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect")
    c.add_argument("--checkpoint", required=True)
    c.add_argument("--opp-checkpoint", default="")
    c.add_argument("--out-dir", required=True)
    c.add_argument("--mix", default="prince:18,king:24,emperor:12,deity:6")
    c.add_argument("--group-k", type=int, default=1, help="Identical-map CRN GRPO rollouts per seed (e.g. 4 eliminates map-luck variance!)")
    c.add_argument("--seed-start", type=int, default=840001)
    c.add_argument("--turns", type=int, default=360)
    c.add_argument("--temp", type=float, default=0.20)
    c.add_argument("--temp-schedule", default="", help="Optional comma-separated per-rep CRN temperature schedule (e.g. 0.15,0.25,0.35,0.45)")
    c.add_argument("--macro-eps", type=float, default=0.0, help="CIV5_FC_MACRO_EPS exploration on macro subsystems (keep 0.0 unless V-Trace IS enabled)")
    c.add_argument("--reward-mode", choices=("default", "non_time_v2", "deity_v3", "deity_v4_monotone"), default="default", help="default vs non_time_v2 vs deity_v3 vs deity_v4_monotone (strictly monotone survival-first reward)")
    c.add_argument("--gamma-turn", type=float, default=DEFAULT_GAMMA_TURN, help="Per-turn discount factor (default 0.9985 retains 61.9%% Turn-1 credit over 320 turns)")
    c.add_argument("--unit-keep-prob", type=float, default=0.12)
    c.add_argument("--micro-keep-prob", type=float, default=0.10, help="Subsample rate for repetitive CITIZENS(2)/SETTLER_WORKER(9)/DIPLO_PRO(12) so macro gets 8x more gradient share")
    c.add_argument("--max-samples", type=int, default=90000)
    c.add_argument("--vms", type=int, default=5)
    c.add_argument("--fleet-offset", type=int, default=0)
    c.add_argument("--skip-record", action="store_true")
    c.add_argument("--run-id", default="", help="Optional canonical run_id (defaults to CIV5_LAB_RUN_ID)")

    t = sub.add_parser("train")
    t.add_argument("--init-cvfc", required=True)
    t.add_argument("--ref-cvfc", default="")
    t.add_argument("--prev-cvfc", default="", help="Optional previous-wave pi_{k-1} checkpoint for --anchor-mode moving_prev/dual_anchor (defaults to --init-cvfc)")
    t.add_argument(
        "--anchor-mode",
        choices=(*VALID_ANCHOR_MODES, "arm_d"),
        default="frozen_ref",
        help="Trust-region KL/CF-DPO anchor mode: frozen_ref (or alias arm_d), moving_prev (anchors to prev_cvfc/init_cvfc), or dual_anchor (moving pi_{k-1} general KL + frozen ref_cvfc KL on SUB 12 & peace-gated SUB 1)",
    )
    t.add_argument(
        "--dual-anchor-sub12-coef",
        type=float,
        default=DEFAULT_DUAL_ANCHOR_SUB12_COEF,
        help="Per-subsystem masked-mean frozen ref_cvfc symmetric-KL weight on SUB 12 (unconditional) under --anchor-mode dual_anchor (default 0.40; recommended 0.12-0.40)",
    )
    t.add_argument(
        "--dual-anchor-sub1-peace-coef",
        type=float,
        default=DEFAULT_DUAL_ANCHOR_SUB1_PEACE_COEF,
        help="Per-subsystem masked-mean frozen ref_cvfc peace-gated symmetric-KL weight *(1 - p_threat) on SUB 1 under --anchor-mode dual_anchor (default 0.20; recommended 0.08-0.20)",
    )
    t.add_argument("--rl-batch", required=True, help="Comma-separated .npz real-BNW RL batch path(s)")
    t.add_argument("--preserve-bank", default="")
    t.add_argument("--preserve-coef", type=float, default=0.50)
    t.add_argument("--preserve-batch", type=int, default=512)
    t.add_argument("--space-bank", default="")
    t.add_argument("--space-coef", type=float, default=0.25)
    t.add_argument("--loss", choices=("ppo", "cispo", "awr"), default="ppo")
    t.add_argument("--crn-grpo", action="store_true", help="Compute exact same-seed CRN GRPO group-relative advantages on complete groups (n_eps>=4)")
    t.add_argument("--crn-grpo-weight", type=float, default=DEFAULT_CRN_GRPO_WEIGHT, help="Blend weight w_grpo in [0,1] for exact same-seed CRN-GRPO vs per-difficulty critic GAE (default 0.25; 1.0 = pure critic-free CRN-GRPO)")
    t.add_argument("--dr-grpo", action="store_true", help="Dr.GRPO: center complete CRN groups without per-group std division (removes difficulty/noise bias)")
    t.add_argument("--dynamic-sampling-min-std", type=float, default=0.0, help="DAPO Dynamic Sampling: drop zero-variance complete CRN groups with episode return std < threshold (0.0 disables)")
    t.add_argument("--awr-beta", type=float, default=1.0)
    t.add_argument("--space-turn-aug", action="store_true", help="Augment turn fraction on Space demo bank so ERA_FUTURE generalizes to Turn-0 T240..T325")
    t.add_argument("--epochs", type=int, default=4)
    t.add_argument("--minibatch-size", type=int, default=1024)
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--clip-eps", type=float, default=0.15)
    t.add_argument("--clip-eps-high", type=float, default=None, help="DAPO Clip-Higher upper clip epsilon (default None = symmetric clip_eps; e.g. 0.30 with --clip-eps 0.16)")
    t.add_argument("--pbrs-critic-pt", default="", help="Optional frozen PureCivFormerValueCritic .pt for clipped policy-invariant PBRS (e.g. arb1226 critic_real.pt)")
    t.add_argument("--pbrs-critic-base", default="", help="Base .cvfc backbone for --pbrs-critic-pt (defaults to --init-cvfc)")
    t.add_argument("--pbrs-coef", type=float, default=0.0, help="PBRS potential scale coefficient (0.0 disables; e.g. 0.15)")
    t.add_argument("--pbrs-clip", type=float, default=0.08, help="Bound PBRS potentials to half this magnitude (0 disables bounding, default 0.08)")
    t.add_argument("--pbrs-cap50-lambda", type=float, default=0.80, help="Weight on cap_risk_50t inside PBRS potential Phi(s) (default 0.80)")
    t.add_argument("--pbrs-cap20-lambda", type=float, default=0.40, help="Weight on cap_risk_20t inside PBRS potential Phi(s) (default 0.40)")
    t.add_argument("--ent-coef", type=float, default=0.005)
    t.add_argument("--vf-coef", type=float, default=0.5, help="Value head loss weight lambda_2")
    t.add_argument("--critic-grad-scale", type=float, default=None, help="Critic-to-world-trunk grad_scale_factor override (default None -> 0.1 for bptt=1, 0.015 for bptt>1)")
    t.add_argument("--gamma-turn", type=float, default=DEFAULT_GAMMA_TURN, help="Per-turn GAE discount factor when turn_reward & done are present (default 0.9985)")
    t.add_argument("--gae-lambda", type=float, default=DEFAULT_GAE_LAMBDA, help="Per-turn GAE(lambda) trace decay when turn_reward & done are present (default 0.95)")
    t.add_argument("--bptt-len", type=int, default=DEFAULT_BPTT_LEN, help="Recurrent BPTT unroll horizon in turns (1=fast single-step default; supports 1, 8, 16, 32)")
    t.add_argument("--bptt-burn-in", type=int, default=DEFAULT_BPTT_BURN_IN, help="R2D2 no-grad burn-in turns before active BPTT window to refresh stale mem_state (default 0; e.g. 4)")
    t.add_argument("--mem-drift-coef", type=float, default=DEFAULT_MEM_DRIFT_COEF, help="Recurrent state MSE trust-region anchor weight toward stored mem_prev when --bptt-len > 1 (default 0.02; 0.0 disables)")
    t.add_argument("--cap-risk-aux-coef", type=float, default=0.0, help="Weight for training-only right-censored capital_captured_within_20t auxiliary BCE loss (0.0 disables)")
    t.add_argument("--plan-aux-coef", type=float, default=0.0, help="Weight for dead-slot-aligned 7-group [PLAN] soft multi-regime routing aux loss + load-balance regularizer (0.0 disables; recommended 0.08)")
    t.add_argument("--require-replay-parity", action="store_true", help="Quarantine unsafe online batches before optimization")
    t.add_argument("--plan-pg-coef", type=float, default=0.0, help="Discrete PLAN PG weight (requires sampled_plan_idx and plan_behavior_logp)")
    t.add_argument("--plan-pg-ent-coef", type=float, default=0.01, help="Entropy bonus coefficient inside compute_plan_pg_loss when --plan-pg-coef > 0")
    t.add_argument("--plan-pg-smdp", action="store_true", help="Use SMDP option-level [PLAN] returns & revision-boundary masking via compute_smdp_plan_advantages")
    t.add_argument("--require-cuda", action="store_true", help="Fail closed if torch.cuda.is_available() is False (also honored via CIV5_REQUIRE_CUDA=1)")
    t.add_argument("--plan-commit-interval", type=int, default=10, help="Fallback [PLAN] commit interval (turns) for SMDP boundary detection when plan_probs is absent or EMA mode")
    t.add_argument("--plan-smdp-lambda", type=float, default=0.0, help="SMDP option-level GAE lambda_opt (default 0.0 = exact 1-option SMDP TD return)")
    t.add_argument("--cf-rank-coef", type=float, default=0.0, help="Counterfactual ranking distillation weight lambda_1 (0.0 disables)")
    t.add_argument("--cf-dpo-beta", type=float, default=DEFAULT_CF_DPO_BETA, help="Inverse temperature beta for K-invariant reference-normalized CF-DPO loss (default 0.25)")
    t.add_argument("--cf-rank-temp", type=float, default=0.25, help="Temperature tau for counterfactual pairwise weights sigmoid((s_i - s_j)/tau)")
    t.add_argument("--cf-rank-margin", type=float, default=0.0, help="Minimum score margin s_i > s_j + margin for counterfactual ranking pairs")
    t.add_argument("--ema-kl-coef", type=float, default=0.0, help="Moving R-NaD KL magnet to init_model on the current real-BNW batch (prevents drift without stale v20 anchor)")
    t.add_argument("--use-behavior-logp", action="store_true", help="Validate and use exact recorded C++ behavior old_logp with V-Trace IS truncation")
    t.add_argument("--vtrace-rho-bar", type=float, default=None, help="Optional V-Trace importance ratio truncation cap rho_bar (default None; 1.2 when --use-behavior-logp is set)")
    t.add_argument("--adaptive-kl", action="store_true", help="Enable AdaptiveKLController to adjust preserve/ema KL beta after each epoch")
    t.add_argument("--target-kl", type=float, default=None, help="Target KL (default 0.02 with --adaptive-kl, 0.03 otherwise)")
    t.add_argument("--kl-min", type=float, default=0.02, help="Lower floor on KL beta when --adaptive-kl is enabled")
    t.add_argument("--kl-max", type=float, default=1.0, help="Upper ceiling on KL beta when --adaptive-kl is enabled")
    t.add_argument("--max-sub-kl-stop", type=float, default=0.05, help="Per-subsystem KL early-stop/rollback ceiling (default 0.05; raise to 0.10-0.14 for v23_interface=1 SUB 13 / moving_prev basin escape)")
    t.add_argument("--sub-balance-alpha", type=float, default=DEFAULT_SUB_BALANCE_ALPHA, help="Inverse-frequency per-subsystem PG balancing exponent (default 0.70, clamp [0.15, 6.00] so SUB_UNIT_ORDER does not drown strategic heads)")
    t.add_argument("--sub-kl-balance", action="store_true", help="Per-subsystem adaptive KL multiplier clamping drifting subsystems while freeing starved macro subsystems")
    t.add_argument("--threat-kl-peace-mult", type=float, default=1.0, help="Peaceful-state KL anchor multiplier on SUB 1/3/8/11/12 (econ, units & SUB_DIPLOMACY_PROACTIVE) using cap_risk_20t threat probability")
    t.add_argument("--threat-kl-threat-mult", type=float, default=1.0, help="Threatened-state KL anchor multiplier using cap_risk_20t threat probability")
    t.add_argument("--sub12-kl-mult", type=float, default=1.0, help="Static reference-KL multiplier on SUB 12 (SUB_DIPLOMACY_PROACTIVE) decisions (e.g. 4.0 to keep val_policy_drift_by_subsystem[12] <= 0.02 even when --space-coef 0)")
    t.add_argument("--val-frac", type=float, default=0.0, help="Map-grouped held-out validation fraction (e.g. 0.10) for offline variant ranking")
    t.add_argument("--v-win-min", type=float, default=DEFAULT_RL_V_WIN_MIN, help="Lower bound of V_win HL-Gauss critic supports (default %(default)s)")
    t.add_argument("--v-win-max", type=float, default=DEFAULT_RL_V_WIN_MAX, help="Upper bound of V_win HL-Gauss critic supports (default %(default)s)")
    t.add_argument("--init-critic-sidecar", default="", help="Optional .critic.pt sidecar to initialize persistent critic/aux heads (auto-detects sibling <init-cvfc>.critic.pt when omitted)")
    t.add_argument("--save-critic-sidecar", default="", help="Optional output path for persistent critic/aux heads sidecar (defaults to sibling <out-cvfc>.critic.pt)")
    t.add_argument("--freeze-backbone", action="store_true")
    t.add_argument("--out-cvfc", required=True)
    t.add_argument("--metrics-json", default="")
    t.add_argument("--metrics-jsonl", default="", help="Per-epoch diagnostics JSONL path (default: <out-cvfc-dir>/train_metrics.jsonl)")
    t.add_argument("--tb-dir", default="", help="Optional TensorBoard log directory (gracefully no-op if tensorboard unavailable)")
    t.add_argument("--run-id", default="", help="Optional canonical run_id (defaults to CIV5_LAB_RUN_ID)")
    t.add_argument("--seed", type=int, default=42)

    args = ap.parse_args(argv)
    if args.cmd == "collect":
        return cmd_collect(args)
    return cmd_train(args)


if __name__ == "__main__":
    raise SystemExit(main())
