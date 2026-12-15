#!/usr/bin/env python3
"""Critic-Bootstrapped Multi-Step Advantage-Weighted Distillation (`scripts/fc_critic_awr_distill.py`).

Combines:
  1. Full-distribution Soft-KL trust-region anchoring to a FoW-certified multi-policy ensemble (`P_ens`), AND
  2. Dense, localized k-turn Critic-bootstrapped Advantage-Weighted Regression (IQL/AWR-style) using a
     frozen calibrated `PureCivFormerValueCritic` (`V_win`, `cap_risk_20t`):

       Δ_k(e, t) = (V(s_{t+k}) - V(s_t)) - λ_risk * (R_cap20(s_{t+k}) - R_cap20(s_t))
       A(e, t)   = Δ_k(e, t) + α_ep * (y_win(e) - mean_opening(y_win))
       w_awr(e,t)= clip(exp(β * max(0, z_A(e, t))) - 1.0, 0.0, w_max)
       L_i       = w_sub(sub_i) * [ KL(P_ens || π_θ) + η_awr * w_awr_i * (-log π_θ(a_i | s_i)) ]

Design guarantees:
  - Strictly positive convex AWR weights + forward KL trust-region anchor (zero PPO ratio/sign-flip collapse).
  - Exact matched causal control: swap `--critic-checkpoint critic_real.pt` vs `critic_perm.pt` on the
    exact same shards, init checkpoint, seed, and optimizer schedule.
  - Strict `source_seed` & `cf_group_id` zero-overlap train/holdout separation (`assert_disjoint_openings`).
  - Varlen `L=64/96/128/192` safe + exact `.cvfc` v1 export ready for local `v17` 6/6 + frontier FoW cert.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from civ_ai.civ5.models.pure_civformer import (  # noqa: E402
    PureCivFormer,
    export_cvfc_binary,
    load_cvfc_binary,
)
import fc_distill_ensemble as de  # noqa: E402
import fc_train_value_critic as vc  # noqa: E402


AWR_EXTRA_KEYS: Tuple[str, ...] = (
    "chosen_idx",
    "episode_id",
    "turn",
    "diff_id",
    "official_outcome",
)


def parse_sub_mult_spec(spec: Optional[str], *, n_subs: int = 16) -> np.ndarray:
    """Parse a comma-separated `sub_id:mult` specification (e.g. `12:12.0,14:4.0`) into a length-`n_subs` float32 array."""
    arr = np.ones(int(n_subs), dtype=np.float32)
    if not spec:
        return arr
    for raw in str(spec).split(","):
        tok = raw.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"Invalid sub-mult token {tok!r}; expected 'sub_id:mult'")
        k_s, v_s = tok.split(":", 1)
        sid = int(k_s.strip())
        mult = float(v_s.strip())
        if not (0 <= sid < int(n_subs)):
            raise ValueError(f"sub_id {sid} out of range [0, {n_subs})")
        if not math.isfinite(mult) or mult < 0.0:
            raise ValueError(f"Invalid multiplier {mult} for sub_id {sid}")
        arr[sid] = float(mult)
    return arr


def _cosine_lr_scale(step: int, total_steps: int, warmup_steps: int) -> float:
    if step <= warmup_steps:
        return max(0.05, float(step) / max(1, warmup_steps))
    prog = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))


def load_frozen_value_critic(
    critic_pt: Path,
    base_checkpoint: Path,
    device: torch.device,
) -> vc.PureCivFormerValueCritic:
    """Load a trained `PureCivFormerValueCritic` checkpoint in strict eval/frozen mode."""
    payload = torch.load(str(critic_pt), map_location="cpu", weights_only=False)
    unfreeze = int(payload.get("unfreeze_top_blocks", 0))
    sd = payload.get("state_dict") or {}
    use_cap50 = bool(payload.get("use_cap_risk_50t", False)) or ("cap_risk_50t_head.weight" in sd)
    base_model = load_cvfc_binary(str(base_checkpoint))
    critic = vc.PureCivFormerValueCritic(base_model, unfreeze_top_blocks=unfreeze, use_cap_risk_50t=use_cap50)
    critic.load_state_dict(sd, strict=True)
    critic.to(device=device).eval()
    for p in critic.parameters():
        p.requires_grad_(False)
    return critic


def compute_episode_critic_advantages(
    episode_id: np.ndarray,
    turn: np.ndarray,
    source_seed: np.ndarray,
    official_outcome: np.ndarray,
    win_prob: np.ndarray,
    cap_risk_prob: np.ndarray,
    *,
    cap_risk_50t_prob: Optional[np.ndarray] = None,
    horizon_turns: int = 15,
    risk_lambda: float = 0.75,
    cap50_lambda: float = 0.0,
    terminal_alpha: float = 0.35,
    awr_beta: float = 1.5,
    awr_w_max: float = 4.0,
    adv_mode: str = "awr",
    use_terminal_bootstrap: bool = True,
    tail_mode: str = "zero_mask",
    min_tail_turns: int = 10,
    permute_outcomes_seed: Optional[int] = None,
    permute_adv_seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Compute dense k-turn critic-bootstrapped advantages and strictly non-negative AWR weights
    (or zero-mean signed contrastive PPO advantages) over deduplicated `(episode_id, turn)` snapshots.

    Bug #238 & Bug #298 safety guarantees:
      - Setting `terminal_alpha=0.0` and `use_terminal_bootstrap=False` yields pure critic TD
        advantages with ZERO dependence on `official_outcome`.
      - Bug #298 fix: missing-horizon tail rows (`~valid_mask`) are EXCLUDED from Z-scoring and
        centering and forced to exact `w_awr = 0.0`, preventing negative-mean interior shards from
        inverting dummy-zero tail rows into `+0.5..+1.0` positive reinforcement of losing capital
        collapses and Space defeats.
      - `tail_mode="clamp_end"` (still 100% pure-critic, zero `official_outcome` leakage): for tail
        snapshots at least `min_tail_turns` before episode end (`j >= m`), uses the remaining-horizon
        critic transition `V(end) - V(t) - risk_lambda*(R(end) - R(t)) - cap50_lambda*(R50(end) - R50(t))`
        so final-30T capital collapses receive strongly negative advantage and Space finishes receive
        strongly positive advantage.
      - Setting `permute_outcomes_seed` deterministically shuffles episode-level `official_outcome`
        within each `source_seed` opening before computing `y_res` or terminal bootstrap, so null
        controls never leak true episode outcomes.

    Returns `(raw_adv, awr_weight, stats)` aligned 1-to-1 with the input snapshot arrays.
    """
    if tail_mode not in ("zero_mask", "clamp_end"):
        raise ValueError(f"Unsupported tail_mode: {tail_mode!r}; expected 'zero_mask' or 'clamp_end'")
    ep = np.asarray(episode_id, dtype=np.int64)
    tr = np.asarray(turn, dtype=np.int32)
    ss = np.asarray(source_seed, dtype=np.int64)
    yo_true = (np.asarray(official_outcome, dtype=np.int8) > 0).astype(np.float64)
    vp = np.asarray(win_prob, dtype=np.float64)
    rp = np.asarray(cap_risk_prob, dtype=np.float64)
    r50p = np.asarray(cap_risk_50t_prob, dtype=np.float64) if cap_risk_50t_prob is not None else None
    use_c50 = (r50p is not None) and (float(cap50_lambda) != 0.0)
    n = int(ep.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), {"n_snapshots": 0}

    # Episode-level opening win baseline (1 vote per unique episode_id inside each source_seed)
    ep_to_ss: Dict[int, int] = {}
    ep_to_win: Dict[int, float] = {}
    for e_i, s_i, y_i in zip(ep.tolist(), ss.tolist(), yo_true.tolist()):
        if e_i not in ep_to_win:
            ep_to_ss[e_i] = s_i
            ep_to_win[e_i] = y_i

    if permute_outcomes_seed is not None:
        rng_perm = np.random.default_rng(int(permute_outcomes_seed))
        by_ss_eps: Dict[int, List[int]] = {}
        for e_i, s_i in sorted(ep_to_ss.items()):
            by_ss_eps.setdefault(s_i, []).append(e_i)
        for s_i in sorted(by_ss_eps):
            eps_s = by_ss_eps[s_i]
            ys_s = [ep_to_win[e_i] for e_i in eps_s]
            perm = rng_perm.permutation(len(eps_s))
            for idx_p, e_i in enumerate(eps_s):
                ep_to_win[e_i] = ys_s[int(perm[idx_p])]

    ss_wins: Dict[int, List[float]] = {}
    for e_i, s_i in ep_to_ss.items():
        ss_wins.setdefault(s_i, []).append(ep_to_win[e_i])
    ss_mean_win = {s_i: float(np.mean(ws)) for s_i, ws in ss_wins.items()}

    raw_adv = np.zeros(n, dtype=np.float64)
    critic_only_adv = np.zeros(n, dtype=np.float64)
    valid_mask = np.zeros(n, dtype=bool)
    tail_mask = np.zeros(n, dtype=bool)
    # Group indices by episode_id
    order = np.argsort(ep, kind="mergesort")
    ep_sorted = ep[order]
    _, starts, counts = np.unique(ep_sorted, return_index=True, return_counts=True)
    h = max(1, int(horizon_turns))
    min_tail = max(1, int(min_tail_turns))
    for st, cnt in zip(starts.tolist(), counts.tolist()):
        idx = order[st : st + cnt]
        t_ep = tr[idx]
        t_ord = np.argsort(t_ep, kind="mergesort")
        idx = idx[t_ord]
        t_sorted = t_ep[t_ord]
        v_ep = vp[idx]
        r_ep = rp[idx]
        r50_ep = r50p[idx] if use_c50 and r50p is not None else None
        e_id = int(ep[idx[0]])
        y_win = ep_to_win[e_id]
        y_res = y_win - ss_mean_win[ep_to_ss[e_id]]
        m = len(idx)
        for i in range(m):
            target_t = int(t_sorted[i]) + h
            j = int(np.searchsorted(t_sorted, target_t, side="left"))
            if j < m:
                dv = v_ep[j] - v_ep[i]
                dr = r_ep[j] - r_ep[i]
                dr50 = (r50_ep[j] - r50_ep[i]) if r50_ep is not None else 0.0
                critic_only_adv[idx[i]] = dv - float(risk_lambda) * dr - float(cap50_lambda) * dr50
                valid_mask[idx[i]] = True
            elif use_terminal_bootstrap:
                tail_mask[idx[i]] = True
                dv = y_win - v_ep[i]
                dr = (1.0 - y_win) - r_ep[i]
                dr50 = ((1.0 - y_win) - r50_ep[i]) if r50_ep is not None else 0.0
                critic_only_adv[idx[i]] = 0.0
                valid_mask[idx[i]] = True
            elif tail_mode == "clamp_end" and (int(t_sorted[-1]) - int(t_sorted[i])) >= min_tail:
                tail_mask[idx[i]] = True
                dt = max(1, int(t_sorted[-1]) - int(t_sorted[i]))
                # Horizon-rate normalization (Bug #298b): scale remaining-horizon dt<h delta to the
                # same h-turn units as interior transitions so shorter losing tails never shrink
                # above a negative interior mean and sign-invert during Z-scoring.
                rate_scale = min(float(h) / float(dt), 3.0)
                dv = (v_ep[-1] - v_ep[i]) * rate_scale
                dr = (r_ep[-1] - r_ep[i]) * rate_scale
                dr50 = ((r50_ep[-1] - r50_ep[i]) * rate_scale) if r50_ep is not None else 0.0
                critic_only_adv[idx[i]] = dv - float(risk_lambda) * dr - float(cap50_lambda) * dr50
                valid_mask[idx[i]] = True
            else:
                tail_mask[idx[i]] = True
                dv = 0.0
                dr = 0.0
                dr50 = 0.0
                critic_only_adv[idx[i]] = 0.0
                valid_mask[idx[i]] = bool(float(terminal_alpha) != 0.0)
            raw_adv[idx[i]] = (
                dv
                - float(risk_lambda) * dr
                - float(cap50_lambda) * dr50
                + (float(terminal_alpha) * y_res if terminal_alpha != 0.0 else 0.0)
            )

    w_awr = np.zeros(n, dtype=np.float64)
    if np.any(valid_mask):
        v_raw = raw_adv[valid_mask]
        mean_a = float(np.mean(v_raw))
        raw_std = float(np.std(v_raw))
        if raw_std < 1e-6:
            z_valid = np.zeros_like(v_raw)
        else:
            z_valid = (v_raw - mean_a) / raw_std
        if adv_mode == "contrastive_ppo":
            a_raw_v = np.tanh(float(awr_beta) * z_valid)
            w_awr[valid_mask] = a_raw_v - float(np.mean(a_raw_v))
        elif adv_mode == "awr":
            pos_z = np.maximum(0.0, z_valid)
            w_awr[valid_mask] = np.clip(np.exp(float(awr_beta) * pos_z) - 1.0, 0.0, float(awr_w_max))
        else:
            raise ValueError(f"Unsupported adv_mode: {adv_mode!r}")
    else:
        mean_a = 0.0
        raw_std = 0.0

    if permute_adv_seed is not None:
        rng_adv = np.random.default_rng(int(permute_adv_seed))
        perm_idx = rng_adv.permutation(n)
        raw_adv = raw_adv[perm_idx]
        critic_only_adv = critic_only_adv[perm_idx]
        w_awr = w_awr[perm_idx]

    # Diagnostic: does raw_adv separate true winning vs losing episodes?
    win_mask = yo_true > 0.5
    loss_mask = ~win_mask
    tail_loss_mask = tail_mask & loss_mask
    tail_win_mask = tail_mask & win_mask
    stats = {
        "n_snapshots": n,
        "n_episodes": len(ep_to_win),
        "adv_mode": str(adv_mode),
        "tail_mode": str(tail_mode),
        "use_terminal_bootstrap": bool(use_terminal_bootstrap),
        "valid_td_frac": round(float(np.mean(valid_mask)), 4),
        "tail_masked_frac": round(float(np.mean(~valid_mask)), 4),
        "outcomes_permuted": permute_outcomes_seed is not None,
        "adv_permuted": permute_adv_seed is not None,
        "raw_adv_mean": round(mean_a, 5),
        "raw_adv_std": round(raw_std, 5),
        "raw_adv_win_mean": round(float(np.mean(raw_adv[win_mask])), 5) if np.any(win_mask) else None,
        "raw_adv_loss_mean": round(float(np.mean(raw_adv[loss_mask])), 5) if np.any(loss_mask) else None,
        "critic_only_win_mean": round(float(np.mean(critic_only_adv[win_mask])), 5) if np.any(win_mask) else None,
        "critic_only_loss_mean": round(float(np.mean(critic_only_adv[loss_mask])), 5) if np.any(loss_mask) else None,
        "tail_loss_w_mean": round(float(np.mean(w_awr[tail_loss_mask])), 5) if np.any(tail_loss_mask) else None,
        "tail_win_w_mean": round(float(np.mean(w_awr[tail_win_mask])), 5) if np.any(tail_win_mask) else None,
        "awr_weight_mean": round(float(np.mean(w_awr)), 5),
        "awr_weight_pos_frac": round(float(np.mean(w_awr > 0.0)), 4),
        "awr_weight_neg_frac": round(float(np.mean(w_awr < 0.0)), 4),
        "awr_weight_p95": round(float(np.percentile(w_awr, 95)), 4),
    }
    return raw_adv.astype(np.float32), w_awr.astype(np.float32), stats


def load_shard_with_critic_weights(
    shard_path: Path,
    critic: vc.PureCivFormerValueCritic,
    *,
    device: torch.device,
    max_rows: int = 0,
    seed: int = 42,
    horizon_turns: int = 15,
    risk_lambda: float = 0.75,
    cap50_lambda: float = 0.0,
    terminal_alpha: float = 0.35,
    awr_beta: float = 1.5,
    awr_w_max: float = 4.0,
    adv_mode: str = "awr",
    use_terminal_bootstrap: bool = True,
    tail_mode: str = "zero_mask",
    min_tail_turns: int = 10,
    permute_outcomes_seed: Optional[int] = None,
    permute_adv_seed: Optional[int] = None,
    critic_batch_size: int = 512,
    use_bf16: bool = True,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Score `(episode_id, turn)` snapshots in a shard with the frozen critic, compute k-turn AWR
    weights, and return non-singleton training rows aligned with `awr_weight` and `raw_adv`."""
    snaps = vc.extract_turn_snapshots_from_shards([shard_path], min_turn=0, max_turn=400)
    if float(cap50_lambda) != 0.0:
        win_logits, cap_logits, cap50_logits = vc._predict_all(
            critic, snaps, device=device, batch_size=critic_batch_size, use_bf16=use_bf16, return_cap50=True
        )
        cap50_prob = (
            1.0 / (1.0 + np.exp(-np.clip(cap50_logits, -30.0, 30.0)))
            if cap50_logits is not None
            else None
        )
    else:
        win_logits, cap_logits = vc._predict_all(
            critic, snaps, device=device, batch_size=critic_batch_size, use_bf16=use_bf16
        )
        cap50_prob = None
    win_prob = 1.0 / (1.0 + np.exp(-np.clip(win_logits, -30.0, 30.0)))
    cap_prob = 1.0 / (1.0 + np.exp(-np.clip(cap_logits, -30.0, 30.0)))
    raw_adv_snap, w_awr_snap, adv_stats = compute_episode_critic_advantages(
        snaps["episode_id"],
        snaps["turn"],
        vc._opening_ids(snaps),
        snaps["official_outcome"],
        win_prob,
        cap_prob,
        cap_risk_50t_prob=cap50_prob,
        horizon_turns=horizon_turns,
        risk_lambda=risk_lambda,
        cap50_lambda=cap50_lambda,
        terminal_alpha=terminal_alpha,
        awr_beta=awr_beta,
        awr_w_max=awr_w_max,
        adv_mode=adv_mode,
        use_terminal_bootstrap=use_terminal_bootstrap,
        tail_mode=tail_mode,
        min_tail_turns=min_tail_turns,
        permute_outcomes_seed=permute_outcomes_seed,
        permute_adv_seed=permute_adv_seed,
    )
    key_snap = snaps["episode_id"].astype(np.int64) * 10000 + snaps["turn"].astype(np.int64)
    w_map = {int(k): float(w) for k, w in zip(key_snap.tolist(), w_awr_snap.tolist())}
    a_map = {int(k): float(a) for k, a in zip(key_snap.tolist(), raw_adv_snap.tolist())}

    # Load non-singleton rows with both DISTILL_KEYS and AWR_EXTRA_KEYS
    with np.load(str(shard_path), allow_pickle=False) as z:
        cand_mask = np.asarray(z["cand_mask"], dtype=bool)
        valid_idx = np.flatnonzero(cand_mask.sum(axis=-1) >= 2)
        if len(valid_idx) == 0:
            return {}, adv_stats
        if max_rows > 0 and len(valid_idx) > max_rows:
            sub_all = np.asarray(z["sub_id"], dtype=np.int64)[valid_idx]
            rng = np.random.default_rng(int(seed))
            uniq_subs, counts = np.unique(sub_all, return_counts=True)
            chosen_parts: List[np.ndarray] = []
            remaining_budget = int(max_rows)
            order = np.argsort(counts)
            n_left = len(order)
            for idx_u in order:
                s_id = int(uniq_subs[idx_u])
                s_rows = valid_idx[sub_all == s_id]
                fair_cap = max(1, remaining_budget // max(1, n_left))
                if len(s_rows) <= fair_cap:
                    chosen_parts.append(s_rows)
                    remaining_budget -= len(s_rows)
                else:
                    chosen_parts.append(rng.choice(s_rows, size=fair_cap, replace=False))
                    remaining_budget -= fair_cap
                n_left -= 1
            valid_idx = np.sort(np.concatenate(chosen_parts, axis=0))
        all_keys = tuple(dict.fromkeys((*de.DISTILL_KEYS, *AWR_EXTRA_KEYS)))
        out: Dict[str, np.ndarray] = {}
        for k in all_keys:
            if k in z.files:
                out[k] = np.asarray(z[k][valid_idx])

    row_keys = out["episode_id"].astype(np.int64) * 10000 + out["turn"].astype(np.int64)
    out["awr_weight"] = np.array([w_map.get(int(k), 0.0) for k in row_keys.tolist()], dtype=np.float32)
    out["raw_adv"] = np.array([a_map.get(int(k), 0.0) for k in row_keys.tolist()], dtype=np.float32)
    return out, adv_stats


def compute_awr_nll_per_row(
    student_logits: torch.Tensor,
    chosen_idx: torch.Tensor,
    cand_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(nll_row, valid_action_mask)` in FP32 for legal `chosen_idx`."""
    mask = cand_mask.to(dtype=torch.bool)
    K = int(student_logits.shape[-1])
    a = chosen_idx.to(dtype=torch.long)
    in_bounds = (a >= 0) & (a < K)
    safe_a = a.clamp(min=0, max=max(0, K - 1))
    a_legal = in_bounds & mask.gather(1, safe_a.unsqueeze(-1)).squeeze(-1)
    s_masked = student_logits.float().masked_fill(~mask, -1e9)
    log_q = F.log_softmax(s_masked, dim=-1)
    logp_a = log_q.gather(1, safe_a.unsqueeze(-1)).squeeze(-1)
    nll = torch.where(a_legal, -logp_a, torch.zeros_like(logp_a))
    return nll, a_legal


def compute_contrastive_ppo_loss_per_row(
    student_logits: torch.Tensor,
    init_logits: torch.Tensor,
    chosen_idx: torch.Tensor,
    cand_mask: torch.Tensor,
    adv: torch.Tensor,
    *,
    clip_eps: float = 0.15,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-mean signed clipped-ratio PPO surrogate (`-min(A*r, A*clip(r, 1-eps, 1+eps))`).

    Solves the pred_0175 positive-mean AWR distillation confounder (`cos(real, perm)=+0.80`):
      - Positive advantages reinforce good decisions up to ratio `1 + clip_eps`,
      - Negative advantages actively suppress blunders (embarked bleed / siege greed) down to
        ratio `1 - clip_eps` without `-log pi -> +inf` instability,
      - Zero-mean advantages ensure `E[grad] == 0` under a permuted/null critic.
    """
    s_nll, a_ok = compute_awr_nll_per_row(student_logits, chosen_idx, cand_mask)
    with torch.no_grad():
        i_nll, _ = compute_awr_nll_per_row(init_logits.detach(), chosen_idx, cand_mask)
    log_ratio = (i_nll - s_nll).clamp(min=-5.0, max=5.0)
    ratio = torch.exp(log_ratio)
    eps = max(1e-3, float(clip_eps))
    adv_f = adv.float()
    surr1 = adv_f * ratio
    surr2 = adv_f * torch.clamp(ratio, 1.0 - eps, 1.0 + eps)
    pg_loss = -torch.minimum(surr1, surr2)
    pg_loss = torch.where(a_ok, pg_loss, torch.zeros_like(pg_loss))
    return pg_loss, a_ok


def evaluate_critic_awr_holdout(
    student: PureCivFormer,
    init_model: PureCivFormer,
    teachers: Sequence[PureCivFormer],
    val_shards: Sequence[Path],
    *,
    device: torch.device,
    batch_size: int = 512,
    max_val_rows_per_shard: int = 12000,
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """Evaluate student KL vs `P_ens` AND within-opening winning-vs-losing action log-prob lift
    (`D_holdout = mean_opening[mean_win(Δlogp) - mean_loss(Δlogp)]`) on disjoint holdout shards."""
    student.eval()
    init_model.eval()
    for t in teachers:
        t.eval()

    total_kl = 0.0
    total_kl_init = 0.0
    total_agree = 0
    total_n = 0
    sub_kl_init_sum: Dict[int, float] = {}
    sub_kl_init_cnt: Dict[int, int] = {}
    # Per (source_seed, episode_id) accumulate mean dlogp = logp_student - logp_init
    ep_dlogp_sum: Dict[Tuple[int, int, int], float] = {}
    ep_dlogp_cnt: Dict[Tuple[int, int, int], int] = {}
    ep_mid_sum: Dict[Tuple[int, int, int], float] = {}
    ep_mid_cnt: Dict[Tuple[int, int, int], int] = {}
    ep_tail30_sum: Dict[Tuple[int, int, int], float] = {}
    ep_tail30_cnt: Dict[Tuple[int, int, int], int] = {}

    with torch.no_grad():
        for sp in val_shards:
            with np.load(str(sp), allow_pickle=False) as z:
                cand_mask = np.asarray(z["cand_mask"], dtype=bool)
                valid_idx = np.flatnonzero(cand_mask.sum(axis=-1) >= 2)
                if len(valid_idx) == 0:
                    continue
                # Compute exact episode end_turn from full shard BEFORE row subsampling (Bug #298 audit)
                ep_full = np.asarray(z["episode_id"], dtype=np.int64)
                tr_full = np.asarray(z["turn"], dtype=np.int32)
                ep_max_turn: Dict[int, int] = {}
                for e_u in np.unique(ep_full).tolist():
                    ep_max_turn[int(e_u)] = int(tr_full[ep_full == e_u].max())
                if max_val_rows_per_shard > 0 and len(valid_idx) > max_val_rows_per_shard:
                    rng = np.random.default_rng(12345)
                    valid_idx = np.sort(rng.choice(valid_idx, size=max_val_rows_per_shard, replace=False))
                all_keys = tuple(dict.fromkeys((*de.DISTILL_KEYS, *AWR_EXTRA_KEYS)))
                batch = {k: np.asarray(z[k][valid_idx]) for k in all_keys if k in z.files}
            n = int(batch["sub_id"].shape[0])
            for st in range(0, n, batch_size):
                idx = np.arange(st, min(n, st + batch_size), dtype=np.int64)
                s_logits, cm = de._forward_logits_batch(student, batch, idx, device=device, use_bf16=use_bf16)
                i_logits, _ = de._forward_logits_batch(init_model, batch, idx, device=device, use_bf16=use_bf16)
                t_logits = [de._forward_logits_batch(t, batch, idx, device=device, use_bf16=use_bf16)[0] for t in teachers]
                p_ens = de.compute_ensemble_prob_targets(t_logits, cm)
                kl_row = de.compute_forward_kl_per_row(s_logits, p_ens, cm)
                p_init = F.softmax(i_logits.float().masked_fill(~cm, -1e9), dim=-1)
                kl_init_row = de.compute_forward_kl_per_row(s_logits, p_init, cm)
                s_top1 = s_logits.float().masked_fill(~cm, -1e9).argmax(dim=-1)
                e_top1 = p_ens.argmax(dim=-1)
                total_kl += float(kl_row.sum().item())
                total_kl_init += float(kl_init_row.sum().item())
                total_agree += int((s_top1 == e_top1).sum().item())
                total_n += int(len(idx))
                sid_np = batch["sub_id"][idx]
                kl_init_np = kl_init_row.detach().cpu().numpy()
                for s_u in np.unique(sid_np).tolist():
                    s_int = int(s_u)
                    m_s = sid_np == s_u
                    sub_kl_init_sum[s_int] = sub_kl_init_sum.get(s_int, 0.0) + float(kl_init_np[m_s].sum())
                    sub_kl_init_cnt[s_int] = sub_kl_init_cnt.get(s_int, 0) + int(m_s.sum())

                a = torch.from_numpy(batch["chosen_idx"][idx]).to(device=device, dtype=torch.long)
                s_nll, a_ok = compute_awr_nll_per_row(s_logits, a, cm)
                i_nll, _ = compute_awr_nll_per_row(i_logits, a, cm)
                # dlogp = logp_student - logp_init = (-s_nll) - (-i_nll) = i_nll - s_nll
                dlogp = (i_nll - s_nll).cpu().numpy()
                ok_np = a_ok.cpu().numpy()
                ss_b = batch["source_seed"][idx]
                ep_b = batch["episode_id"][idx]
                yo_b = (batch["official_outcome"][idx] > 0).astype(np.int8)
                tr_b = batch["turn"][idx]
                for k_i in range(len(idx)):
                    if not ok_np[k_i]:
                        continue
                    e_int = int(ep_b[k_i])
                    t_int = int(tr_b[k_i])
                    key = (int(ss_b[k_i]), e_int, int(yo_b[k_i]))
                    dl = float(dlogp[k_i])
                    ep_dlogp_sum[key] = ep_dlogp_sum.get(key, 0.0) + dl
                    ep_dlogp_cnt[key] = ep_dlogp_cnt.get(key, 0) + 1
                    if 60 <= t_int <= 260:
                        ep_mid_sum[key] = ep_mid_sum.get(key, 0.0) + dl
                        ep_mid_cnt[key] = ep_mid_cnt.get(key, 0) + 1
                    if t_int > ep_max_turn.get(e_int, t_int) - 30:
                        ep_tail30_sum[key] = ep_tail30_sum.get(key, 0.0) + dl
                        ep_tail30_cnt[key] = ep_tail30_cnt.get(key, 0) + 1

    def _agg_mixed(d_sum: Dict[Tuple[int, int, int], float], d_cnt: Dict[Tuple[int, int, int], int]) -> Dict[str, Any]:
        by_ss: Dict[int, Dict[int, List[float]]] = {}
        for (ss_i, _ep_i, y_i), s_val in d_sum.items():
            c_val = d_cnt[(ss_i, _ep_i, y_i)]
            if c_val <= 0:
                continue
            by_ss.setdefault(ss_i, {0: [], 1: []})[y_i].append(s_val / c_val)
        diffs: List[float] = []
        for ss_i, d_wl in by_ss.items():
            if d_wl[1] and d_wl[0]:
                diffs.append(float(np.mean(d_wl[1]) - np.mean(d_wl[0])))
        if not diffs:
            return {"n_mixed_openings": 0, "mean_D": None, "frac_pos": None}
        arr = np.asarray(diffs, dtype=np.float64)
        return {
            "n_mixed_openings": len(diffs),
            "mean_D": round(float(arr.mean()), 6),
            "std_D": round(float(arr.std(ddof=1)), 6) if len(diffs) > 1 else 0.0,
            "frac_pos": round(float(np.mean(arr > 0.0)), 4),
        }

    sub_kl_vs_init = {
        str(s_i): round(sub_kl_init_sum[s_i] / max(1, sub_kl_init_cnt[s_i]), 6)
        for s_i in sorted(sub_kl_init_cnt)
        if sub_kl_init_cnt[s_i] > 0
    }
    return {
        "n_rows": total_n,
        "mean_kl_vs_ens": round(total_kl / max(1, total_n), 6),
        "mean_kl_vs_init": round(total_kl_init / max(1, total_n), 6),
        "sub_kl_vs_init": sub_kl_vs_init,
        "top1_vs_ens": round(total_agree / max(1, total_n), 5),
        "holdout_causal_all": _agg_mixed(ep_dlogp_sum, ep_dlogp_cnt),
        "holdout_causal_t60_260": _agg_mixed(ep_mid_sum, ep_mid_cnt),
        "holdout_causal_tail30": _agg_mixed(ep_tail30_sum, ep_tail30_cnt),
    }


def train_critic_awr_distill(
    *,
    teacher_paths: Sequence[Path],
    init_checkpoint: Path,
    critic_checkpoint: Path,
    critic_base_checkpoint: Path,
    shards_dir: Path,
    out_dir: Path,
    scope: str = "bridge_head",
    holdout_shards: int = 3,
    epochs: int = 2,
    batch_size: int = 512,
    max_train_rows_per_shard: int = 60000,
    max_val_rows_per_shard: int = 12000,
    lr: float = 1.5e-4,
    trunk_lr: float = 1.5e-5,
    weight_decay: float = 1e-4,
    sub_weight_power: float = 0.5,
    horizon_turns: int = 15,
    risk_lambda: float = 0.75,
    cap50_lambda: float = 0.0,
    terminal_alpha: float = 0.35,
    awr_coef: float = 0.35,
    awr_beta: float = 1.5,
    awr_w_max: float = 4.0,
    adv_mode: str = "awr",
    kl_anchor: str = "teachers",
    kl_coef: float = 1.0,
    sub_kl_mult: Optional[str] = None,
    sub_pg_mult: Optional[str] = None,
    clip_eps: float = 0.15,
    use_terminal_bootstrap: bool = True,
    tail_mode: str = "zero_mask",
    min_tail_turns: int = 10,
    permute_outcomes_seed: Optional[int] = None,
    permute_adv_seed: Optional[int] = None,
    seed: int = 42,
    device_str: str = "auto",
) -> Dict[str, Any]:
    shard_files = sorted(Path(p) for p in glob.glob(str(shards_dir / "*.npz")))
    if len(shard_files) <= int(holdout_shards):
        raise ValueError(f"Need > {holdout_shards} shards in {shards_dir}, found {len(shard_files)}")
    train_shards = shard_files[: -int(holdout_shards)]
    val_shards = shard_files[-int(holdout_shards) :]
    split_info = de.verify_disjoint_shard_splits(train_shards, val_shards)

    device = torch.device(
        "cuda" if (device_str == "auto" and torch.cuda.is_available()) or device_str == "cuda" else "cpu"
    )
    use_bf16 = device.type == "cuda"
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    teachers = [load_cvfc_binary(str(p)).to(device=device).eval() for p in teacher_paths]
    for t in teachers:
        for p in t.parameters():
            p.requires_grad_(False)
    init_model = load_cvfc_binary(str(init_checkpoint)).to(device=device).eval()
    for p in init_model.parameters():
        p.requires_grad_(False)
    student = load_cvfc_binary(str(init_checkpoint)).to(device=device)
    bridge_params, trunk_params, n_train, n_total = de.configure_student_trainable_params(student, scope)

    critic = load_frozen_value_critic(critic_checkpoint, critic_base_checkpoint, device)

    param_groups: List[Dict[str, Any]] = []
    if bridge_params:
        param_groups.append({"params": bridge_params, "lr": float(lr)})
    if trunk_params:
        param_groups.append({"params": trunk_params, "lr": float(trunk_lr)})
    opt = torch.optim.AdamW(param_groups, weight_decay=float(weight_decay))

    print(
        f"[critic-awr] scope={scope} adv_mode={adv_mode} tail_mode={tail_mode} kl_anchor={kl_anchor} kl_coef={kl_coef} "
        f"sub_kl_mult={sub_kl_mult or 'uniform'} sub_pg_mult={sub_pg_mult or 'uniform'} "
        f"trainable={n_train:,}/{n_total:,} critic={critic_checkpoint.name} "
        f"awr_coef={awr_coef} clip_eps={clip_eps} h={horizon_turns} risk_lam={risk_lambda} cap50_lam={cap50_lambda} term_a={terminal_alpha} "
        f"train_shards={len(train_shards)} val_shards={len(val_shards)} openings={split_info}",
        flush=True,
    )

    # Pre-score shards once with frozen critic (fast: ~0.4s/shard on A100)
    cached_shards: List[Dict[str, np.ndarray]] = []
    adv_diag: List[Dict[str, Any]] = []
    for s_i, sp in enumerate(train_shards):
        b, st_diag = load_shard_with_critic_weights(
            sp,
            critic,
            device=device,
            max_rows=max_train_rows_per_shard,
            seed=int(seed) + s_i,
            horizon_turns=horizon_turns,
            risk_lambda=risk_lambda,
            cap50_lambda=cap50_lambda,
            terminal_alpha=terminal_alpha,
            awr_beta=awr_beta,
            awr_w_max=awr_w_max,
            adv_mode=adv_mode,
            use_terminal_bootstrap=use_terminal_bootstrap,
            tail_mode=tail_mode,
            min_tail_turns=min_tail_turns,
            permute_outcomes_seed=(int(permute_outcomes_seed) + s_i if permute_outcomes_seed is not None else None),
            permute_adv_seed=(int(permute_adv_seed) + s_i if permute_adv_seed is not None else None),
            use_bf16=use_bf16,
        )
        if b:
            cached_shards.append(b)
            adv_diag.append(st_diag)
    del critic
    if device.type == "cuda":
        torch.cuda.empty_cache()

    baseline_ev = evaluate_critic_awr_holdout(
        student, init_model, teachers, val_shards,
        device=device, batch_size=batch_size, max_val_rows_per_shard=max_val_rows_per_shard, use_bf16=use_bf16,
    )
    print(f"[critic-awr] BASELINE: {json.dumps(baseline_ev)}", flush=True)

    est_steps_per_ep = sum(max(1, (int(b["sub_id"].shape[0]) + batch_size - 1) // batch_size) for b in cached_shards)
    total_steps = max(1, est_steps_per_ep * int(epochs))
    warmup_steps = max(10, int(0.05 * total_steps))
    sub_kl_mult_t = torch.from_numpy(parse_sub_mult_spec(sub_kl_mult, n_subs=16)).to(device=device, dtype=torch.float32)
    sub_pg_mult_t = torch.from_numpy(parse_sub_mult_spec(sub_pg_mult, n_subs=16)).to(device=device, dtype=torch.float32)
    rng = np.random.default_rng(int(seed))
    global_step = 0
    history: List[Dict[str, Any]] = []
    t0 = time.time()

    for ep in range(1, int(epochs) + 1):
        student.train()
        order = rng.permutation(len(cached_shards))
        ep_kl = ep_awr = ep_loss = 0.0
        ep_steps = ep_rows = 0
        for s_pos in order.tolist():
            batch = cached_shards[s_pos]
            n_rows = int(batch["sub_id"].shape[0])
            sub_w_table = torch.from_numpy(
                de.compute_subsystem_weights(batch["sub_id"], power=sub_weight_power)
            ).to(device=device)
            perm_idx = rng.permutation(n_rows)
            for st in range(0, n_rows, batch_size):
                idx = perm_idx[st : min(n_rows, st + batch_size)]
                if len(idx) < 4:
                    continue
                global_step += 1
                lr_scale = _cosine_lr_scale(global_step, total_steps, warmup_steps)
                for pg, base_lr in zip(opt.param_groups, ([lr] if bridge_params else []) + ([trunk_lr] if trunk_params else [])):
                    pg["lr"] = float(base_lr) * lr_scale

                need_init_logits = (kl_anchor == "init") or (adv_mode == "contrastive_ppo")
                with torch.no_grad():
                    i_logits = (
                        de._forward_logits_batch(init_model, batch, idx, device=device, use_bf16=use_bf16)[0]
                        if need_init_logits
                        else None
                    )
                    t_logits = (
                        [de._forward_logits_batch(t, batch, idx, device=device, use_bf16=use_bf16)[0] for t in teachers]
                        if kl_anchor == "teachers"
                        else None
                    )
                s_logits, cm = de._forward_logits_batch(student, batch, idx, device=device, use_bf16=use_bf16)
                if kl_anchor == "init":
                    assert i_logits is not None
                    p_anchor = F.softmax(i_logits.float().masked_fill(~cm, -1e9), dim=-1)
                elif kl_anchor == "teachers":
                    assert t_logits is not None
                    p_anchor = de.compute_ensemble_prob_targets(t_logits, cm)
                else:
                    raise ValueError(f"Unsupported kl_anchor: {kl_anchor!r}")
                kl_row = de.compute_forward_kl_per_row(s_logits, p_anchor, cm)
                a_t = torch.from_numpy(batch["chosen_idx"][idx]).to(device=device, dtype=torch.long)
                w_awr = torch.from_numpy(batch["awr_weight"][idx]).to(device=device, dtype=torch.float32)
                sid = torch.from_numpy(batch["sub_id"][idx]).to(device=device, dtype=torch.long).clamp(0, 15)
                sw = sub_w_table[sid]
                if adv_mode == "contrastive_ppo":
                    assert i_logits is not None
                    # Bug #298 guard: center ONLY over active (non-zero-masked) rows so masked tail rows remain exact 0.0
                    active_w = w_awr != 0.0
                    if bool(active_w.any().item()):
                        w_centered = torch.where(active_w, w_awr - w_awr[active_w].mean(), torch.zeros_like(w_awr))
                    else:
                        w_centered = torch.zeros_like(w_awr)
                    pg_row, _ = compute_contrastive_ppo_loss_per_row(
                        s_logits, i_logits, a_t, cm, w_centered, clip_eps=clip_eps
                    )
                    awr_term = float(awr_coef) * sub_pg_mult_t[sid] * pg_row
                else:
                    nll_row, _ = compute_awr_nll_per_row(s_logits, a_t, cm)
                    awr_term = float(awr_coef) * sub_pg_mult_t[sid] * w_awr * nll_row
                loss = ((float(kl_coef) * sub_kl_mult_t[sid] * kl_row + awr_term) * sw).sum() / sw.sum().clamp(min=1e-6)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for g in opt.param_groups for p in g["params"]], max_norm=1.0
                )
                opt.step()

                ep_steps += 1
                ep_rows += int(len(idx))
                ep_loss += float(loss.item())
                ep_kl += float(kl_row.mean().item())
                ep_awr += float(awr_term.mean().item())

        val_ev = evaluate_critic_awr_holdout(
            student, init_model, teachers, val_shards,
            device=device, batch_size=batch_size, max_val_rows_per_shard=max_val_rows_per_shard, use_bf16=use_bf16,
        )
        ep_row = {
            "epoch": ep,
            "steps": ep_steps,
            "rows": ep_rows,
            "elapsed_s": round(time.time() - t0, 1),
            "train_loss": round(ep_loss / max(1, ep_steps), 5),
            "train_kl": round(ep_kl / max(1, ep_steps), 5),
            "train_awr": round(ep_awr / max(1, ep_steps), 5),
            "val": val_ev,
        }
        history.append(ep_row)
        print(
            f"[critic-awr:{scope}] ep={ep}/{epochs} train_kl={ep_row['train_kl']:.5f} "
            f"train_awr={ep_row['train_awr']:.5f} val_kl={val_ev['mean_kl_vs_ens']:.5f} "
            f"val_top1={val_ev['top1_vs_ens']:.4f} D_all={val_ev['holdout_causal_all']} "
            f"D_mid={val_ev['holdout_causal_t60_260']} ({ep_row['elapsed_s']}s)",
            flush=True,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_cvfc = out_dir / f"student_critic_awr_{scope}.cvfc"
    with torch.no_grad():
        sq_delta = 0.0
        for (n_s, p_s), (_, p_i) in zip(student.named_parameters(), init_model.named_parameters()):
            if n_s.startswith("training_heads."):
                continue
            d = (p_s.detach().float() - p_i.detach().float())
            sq_delta += float((d * d).sum().item())
        delta_l2_vs_init = round(math.sqrt(sq_delta), 6)
    export_cvfc_binary(student.eval().cpu(), str(out_cvfc))
    final_val = history[-1]["val"] if history else baseline_ev
    report = {
        "scope": scope,
        "trainable_params": n_train,
        "total_params": n_total,
        "delta_l2_vs_init": delta_l2_vs_init,
        "teachers": [str(p) for p in teacher_paths],
        "init_checkpoint": str(init_checkpoint),
        "critic_checkpoint": str(critic_checkpoint),
        "out_cvfc": str(out_cvfc),
        "split_info": split_info,
        "hyperparams": {
            "adv_mode": adv_mode,
            "tail_mode": tail_mode,
            "min_tail_turns": int(min_tail_turns),
            "kl_anchor": kl_anchor,
            "kl_coef": kl_coef,
            "sub_kl_mult": sub_kl_mult,
            "sub_pg_mult": sub_pg_mult,
            "clip_eps": clip_eps,
            "horizon_turns": horizon_turns,
            "risk_lambda": risk_lambda,
            "terminal_alpha": terminal_alpha,
            "awr_coef": awr_coef,
            "awr_beta": awr_beta,
            "awr_w_max": awr_w_max,
            "use_terminal_bootstrap": bool(use_terminal_bootstrap),
            "permute_outcomes_seed": permute_outcomes_seed,
            "permute_adv_seed": permute_adv_seed,
            "lr": lr,
            "trunk_lr": trunk_lr,
            "epochs": epochs,
        },
        "train_adv_stats_sample": adv_diag[:3],
        "baseline_val": baseline_ev,
        "final_val": final_val,
        "history": history,
    }
    (out_dir / "critic_awr_eval.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Critic-Bootstrapped Multi-Step AWR + Soft-KL Policy Distillation")
    ap.add_argument("--teachers", required=True)
    ap.add_argument("--init-checkpoint", required=True)
    ap.add_argument("--critic-checkpoint", required=True)
    ap.add_argument("--critic-base-checkpoint", required=True)
    ap.add_argument("--shards-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--scope", default="bridge_head", choices=("bridge_head", "bridge_head_u1", "full_trunk"))
    ap.add_argument("--holdout-shards", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--max-train-rows-per-shard", type=int, default=60000)
    ap.add_argument("--max-val-rows-per-shard", type=int, default=12000)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--trunk-lr", type=float, default=1.5e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--sub-weight-power", type=float, default=0.5)
    ap.add_argument("--horizon-turns", type=int, default=15)
    ap.add_argument("--risk-lambda", type=float, default=0.75)
    ap.add_argument("--cap50-lambda", type=float, default=0.0)
    ap.add_argument("--terminal-alpha", type=float, default=0.35)
    ap.add_argument("--awr-coef", type=float, default=0.35)
    ap.add_argument("--awr-beta", type=float, default=1.5)
    ap.add_argument("--awr-w-max", type=float, default=4.0)
    ap.add_argument("--adv-mode", default="awr", choices=("awr", "contrastive_ppo"), help="Advantage mode: positive-only AWR or zero-mean clipped-ratio contrastive PPO")
    ap.add_argument("--kl-anchor", default="teachers", choices=("teachers", "init"), help="Forward-KL trust-region anchor: teachers ensemble or init_checkpoint")
    ap.add_argument("--kl-coef", type=float, default=1.0, help="Forward-KL trust-region coefficient")
    ap.add_argument("--sub-kl-mult", default=None, help="Optional per-subsystem KL multipliers (e.g. '12:12.0,14:4.0,7:3.0,10:3.0') to stop high-variance head drift")
    ap.add_argument("--sub-pg-mult", default=None, help="Optional per-subsystem policy-gradient multipliers (e.g. '12:0.25,1:1.5')")
    ap.add_argument("--clip-eps", type=float, default=0.15, help="Probability-ratio clip epsilon for contrastive_ppo mode")
    ap.add_argument("--no-terminal-bootstrap", action="store_true", help="Disable terminal y_win bootstrap on final <h turns (100%% pure-critic TD when terminal_alpha=0)")
    ap.add_argument("--tail-mode", default="zero_mask", choices=("zero_mask", "clamp_end"), help="Bug #298 tail handling when --no-terminal-bootstrap is set: zero_mask excludes <h tail from centering with exact 0.0 weight; clamp_end uses remaining-horizon critic TD V(end)-V(t) for >=min_tail_turns")
    ap.add_argument("--min-tail-turns", type=int, default=10, help="Minimum remaining turns for tail_mode=clamp_end critic TD (rate-scaled up to 3x)")
    ap.add_argument("--permute-outcomes-seed", type=int, default=None, help="Permute episode-level official_outcome within source_seed for airtight null controls")
    ap.add_argument("--permute-adv-seed", type=int, default=None, help="Permute computed critic (raw_adv, w_awr) across snapshots for distribution-matched, zero-leak null controls (Bug #249)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    args = ap.parse_args(argv)

    teacher_paths = [Path(p).resolve() for p in args.teachers.split(":") if p.strip()]
    train_critic_awr_distill(
        teacher_paths=teacher_paths,
        init_checkpoint=Path(args.init_checkpoint).resolve(),
        critic_checkpoint=Path(args.critic_checkpoint).resolve(),
        critic_base_checkpoint=Path(args.critic_base_checkpoint).resolve(),
        shards_dir=Path(args.shards_dir).resolve(),
        out_dir=Path(args.out_dir),
        scope=str(args.scope),
        holdout_shards=int(args.holdout_shards),
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        max_train_rows_per_shard=int(args.max_train_rows_per_shard),
        max_val_rows_per_shard=int(args.max_val_rows_per_shard),
        lr=float(args.lr),
        trunk_lr=float(args.trunk_lr),
        weight_decay=float(args.weight_decay),
        sub_weight_power=float(args.sub_weight_power),
        horizon_turns=int(args.horizon_turns),
        risk_lambda=float(args.risk_lambda),
        cap50_lambda=float(args.cap50_lambda),
        terminal_alpha=float(args.terminal_alpha),
        awr_coef=float(args.awr_coef),
        awr_beta=float(args.awr_beta),
        awr_w_max=float(args.awr_w_max),
        adv_mode=str(args.adv_mode),
        kl_anchor=str(args.kl_anchor),
        kl_coef=float(args.kl_coef),
        sub_kl_mult=args.sub_kl_mult,
        sub_pg_mult=args.sub_pg_mult,
        clip_eps=float(args.clip_eps),
        use_terminal_bootstrap=not bool(args.no_terminal_bootstrap),
        tail_mode=str(args.tail_mode),
        min_tail_turns=int(args.min_tail_turns),
        permute_outcomes_seed=args.permute_outcomes_seed,
        permute_adv_seed=args.permute_adv_seed,
        seed=int(args.seed),
        device_str=str(args.device),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
