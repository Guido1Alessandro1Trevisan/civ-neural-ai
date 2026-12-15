#!/usr/bin/env python3
"""Reseed-Verified Contrastive & KL-Anchored Expert Iteration Distillation (`scripts/fc_reseed_exit_distill.py`).

Trains a search-free `PureCivFormer` (`.cvfc` v1) student directly from matched receding-horizon
reseed-verified ExIt `.npz` datasets produced by `scripts/fc_p0_teacher_ceiling.py --record-ei-reseed`:
  - `train_ei_reseed_pos.npz`: segments where search beat greedy AND retained margin under `--reseed`
  - `train_ei_reseed_neg_greedy.npz`: same-save greedy segments beaten by `pos` under `--reseed`
  - `train_ei_ctrl_k1.npz`: matched selection-free `k1` greedy trajectories on the same openings

Supported modes (`--mode`):
  1. `contrastive_real`:
       Exact group-zero-mean clipped-ratio contrastive objective on `(reseed_pos [+w], reseed_neg_greedy [-w])`
       with init-only forward-KL trust region (`KL(P_init || P_student)`) on contrastive + `k1` anchor states.
  2. `contrastive_shuffled`:
       Exact `$0.25` shuffled-reward causal null control: identical data, schedule, and init-KL anchor,
       but randomly flips `(pos, neg)` sign independently per `cf_group_id` (`--shuffle-seed`).
  3. `pos_sft_real`:
       Positive-only `cf_score`-weighted clipped-ratio / NLL update on `reseed_pos` + init-KL anchor.
  4. `ctrl_k1`:
       Matched selection-free `k1` control (exact same row cap, optimizer steps, scope, and init-KL anchor)
       isolating reseed-verified search selection from plain self-imitation.

Design invariants:
  - Strict opening-level (`source_seed`) stratified train/holdout split (`0` shared `source_seed` or `cf_group_id`).
  - Exact group-balanced zero-mean contrastive weights (`sum_pos w = sum_neg w` per `cf_group_id`) so
    positive-weight drift cannot collapse `real` and `shuffled` onto the same direction.
  - Inverse-sqrt subsystem balancing (`compute_subsystem_weights`) so `SUB_UNIT_ORDER` never drowns macro heads.
  - Varlen `L=64/96/128/192` safe via `fc_distill_ensemble._forward_logits_batch`.
  - Evaluates held-out opening-cluster bootstrap 95% CI on segment contrastive margin
    `mean_g [mean_{pos in g} (logp - logp_init) - mean_{neg in g} (logp - logp_init)]`,
    segment ranking accuracy, `val_max_sub_kl`, and `SUB_UNIT_ORDER` retention.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from civ_ai.civ5.models.pure_civformer import (  # noqa: E402
    PureCivFormer,
    export_cvfc_binary,
    load_cvfc_binary,
)
import fc_distill_ensemble as de  # noqa: E402


REQUIRED_EXIT_KEYS: Tuple[str, ...] = (
    "world_feat",
    "world_type",
    "world_mask",
    "world_hex_qr",
    "world_rel_packed",
    "world_len",
    "mem_prev",
    "map_w",
    "act_feat",
    "act_qr",
    "sub_id",
    "cand_feat",
    "cand_verb",
    "cand_ptr",
    "cand_rel_qr",
    "cand_mask",
    "chosen_idx",
    "source_seed",
    "cf_group_id",
    "cf_score",
    "diff_id",
)

OPTIONAL_EXIT_KEYS: Tuple[str, ...] = (
    "official_outcome",
)


def stratified_opening_split(
    source_seeds: np.ndarray,
    diff_ids: np.ndarray,
    *,
    val_frac: float = 0.20,
    split_seed: int = 20261214,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically split unique `source_seed` openings into disjoint train/val sets stratified by `diff_id`."""
    ss = np.asarray(source_seeds, dtype=np.int64)
    dd = np.asarray(diff_ids, dtype=np.int64)
    seed_to_diff: Dict[int, int] = {}
    for s, d in zip(ss.tolist(), dd.tolist()):
        if s not in seed_to_diff:
            seed_to_diff[s] = d
    by_diff: Dict[int, List[int]] = {}
    for s, d in sorted(seed_to_diff.items()):
        by_diff.setdefault(d, []).append(s)

    rng = np.random.default_rng(int(split_seed))
    train_seeds: List[int] = []
    val_seeds: List[int] = []
    for d in sorted(by_diff.keys()):
        arr = np.asarray(by_diff[d], dtype=np.int64)
        perm = rng.permutation(arr)
        n_val = max(1, int(round(len(arr) * float(val_frac)))) if len(arr) >= 2 else 0
        val_seeds.extend(perm[:n_val].tolist())
        train_seeds.extend(perm[n_val:].tolist())
    train_arr = np.asarray(sorted(train_seeds), dtype=np.int64)
    val_arr = np.asarray(sorted(val_seeds), dtype=np.int64)
    overlap = set(train_arr.tolist()) & set(val_arr.tolist())
    if overlap:
        raise RuntimeError(f"Opening split overlap detected: {sorted(overlap)[:5]}")
    return train_arr, val_arr


def load_exit_npz(path: Path) -> Dict[str, np.ndarray]:
    """Load non-singleton (`cand_mask.sum(-1) >= 2`) valid rows from an ExIt `.npz` file."""
    with np.load(str(path), allow_pickle=False) as z:
        missing = [k for k in REQUIRED_EXIT_KEYS if k not in z.files]
        if missing:
            raise ValueError(f"{path} missing required keys: {missing}")
        cm = np.asarray(z["cand_mask"], dtype=bool)
        chosen = np.asarray(z["chosen_idx"], dtype=np.int64)
        n_rows, k_max = cm.shape
        valid_choice = (chosen >= 0) & (chosen < k_max)
        row_arange = np.arange(n_rows, dtype=np.int64)
        chosen_legal = np.zeros(n_rows, dtype=bool)
        chosen_legal[valid_choice] = cm[row_arange[valid_choice], chosen[valid_choice]]
        keep = (cm.sum(axis=-1) >= 2) & chosen_legal
        idx = np.flatnonzero(keep)
        out: Dict[str, np.ndarray] = {}
        for k in REQUIRED_EXIT_KEYS:
            out[k] = np.asarray(z[k][idx])
        for k in OPTIONAL_EXIT_KEYS:
            if k in z.files:
                out[k] = np.asarray(z[k][idx])
        return out


def slice_batch(data: Mapping[str, np.ndarray], idx: np.ndarray) -> Dict[str, np.ndarray]:
    return {k: v[idx] for k, v in data.items()}


def concat_batches(parts: Sequence[Mapping[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    non_empty = [p for p in parts if p and len(p["sub_id"]) > 0]
    if not non_empty:
        return {}
    keys = [k for k in non_empty[0].keys() if all(k in p for p in non_empty)]
    return {k: np.concatenate([p[k] for p in non_empty], axis=0) for k in keys}


def compute_group_balanced_contrastive_weights(
    cf_group_ids: np.ndarray,
    cf_scores: np.ndarray,
    is_pos: np.ndarray,
    *,
    shuffle_seed: Optional[int] = None,
    subsystem_weights: Optional[np.ndarray] = None,
    score_scale: float = 25.0,
    min_mag: float = 0.25,
    max_mag: float = 2.0,
    official_outcome: Optional[np.ndarray] = None,
    outcome_gate: bool = False,
    loss_weight_scale: float = 0.25,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute exact group-balanced zero-mean signed weights for matched `(pos, neg)` `cf_group_id` pairs.

    For each `cf_group_id` containing both `pos` and `neg` rows:
      - Group magnitude `m_g = clip(log1p(abs_score_g) / log1p(score_scale), min_mag, max_mag)`
      - If `outcome_gate=True` and `official_outcome` is provided, groups from losing games
        (`official_outcome <= 0`) have their magnitude scaled by `loss_weight_scale` while
        preserving exact per-group zero-mean balance (`sum_{i in g} w_i == 0.0`).
      - Each side distributes its signed mass `±m_g * n_avg` in proportion to its subsystem weights
        so `sum_{i in g} w_i == 0.0` EXACTLY (zero unconditional positive drift!).
      - If `shuffle_seed is not None`, independently flips each group's sign with probability 0.5
        (exact causal null check).
    """
    if float(loss_weight_scale) < 0.0:
        raise ValueError(f"loss_weight_scale must be >= 0.0, got {loss_weight_scale}")
    gids = np.asarray(cf_group_ids, dtype=np.int64)
    scores = np.asarray(cf_scores, dtype=np.float64)
    pos_mask = np.asarray(is_pos, dtype=bool)
    outcomes: Optional[np.ndarray] = None
    if official_outcome is not None:
        outcomes = np.asarray(official_outcome, dtype=np.int64)
        if len(outcomes) != len(gids):
            raise ValueError(
                f"official_outcome length ({len(outcomes)}) must match cf_group_ids ({len(gids)})"
            )
    # Redistribute each side's mass among its decisions. Applying the factors
    # after balancing would favor whichever branch contained rarer subsystems.
    factors = (np.ones(len(gids)) if subsystem_weights is None
               else np.asarray(subsystem_weights, dtype=np.float64))
    if factors.shape != gids.shape or not np.all(np.isfinite(factors) & (factors > 0)):
        raise ValueError("Expected one finite positive subsystem weight per decision")
    weights = np.zeros(len(gids), dtype=np.float64)

    uniq_g = np.unique(gids)
    rng = np.random.default_rng(int(shuffle_seed)) if shuffle_seed is not None else None
    n_paired_groups = 0
    n_flipped = 0
    n_win_groups = 0
    n_loss_gated_groups = 0
    gate_active = bool(outcome_gate and outcomes is not None)
    for g in uniq_g.tolist():
        g_idx = np.flatnonzero(gids == g)
        p_idx = g_idx[pos_mask[g_idx]]
        n_idx = g_idx[~pos_mask[g_idx]]
        if len(p_idx) == 0 or len(n_idx) == 0:
            continue
        n_paired_groups += 1
        abs_s = float(np.median(np.abs(scores[p_idx])))
        mag = float(np.clip(math.log1p(max(0.0, abs_s)) / math.log1p(float(score_scale)), min_mag, max_mag))
        if gate_active and outcomes is not None:
            g_outcome = int(np.max(outcomes[p_idx]))
            if g_outcome <= 0:
                mag *= float(loss_weight_scale)
                n_loss_gated_groups += 1
            else:
                n_win_groups += 1
        sign = 1.0
        if rng is not None and bool(rng.integers(0, 2) == 1):
            sign = -1.0
            n_flipped += 1
        n_half = 0.5 * float(len(p_idx) + len(n_idx))
        for idx, direction in ((p_idx, sign), (n_idx, -sign)):
            weights[idx] = direction * mag * n_half * factors[idx] / factors[idx].sum()

    # Normalize non-zero mean absolute weight to 1.0 while preserving exact zero sum
    nz = np.abs(weights) > 0.0
    if np.any(nz):
        mean_abs = float(np.mean(np.abs(weights[nz])))
        if mean_abs > 1e-8:
            weights[nz] = weights[nz] / mean_abs

    weights = weights.astype(np.float32)
    _, inverse = np.unique(gids, return_inverse=True)
    mass = np.bincount(inverse, np.abs(weights))
    imbalance = np.abs(np.bincount(inverse, weights)) / np.maximum(mass, 1e-12)
    stats = {
        "max_relative_group_imbalance": float(imbalance.max(initial=0)),
        "n_groups_total": int(len(uniq_g)),
        "n_paired_groups": int(n_paired_groups),
        "n_flipped_groups": int(n_flipped),
        "outcome_gate": gate_active,
        "loss_weight_scale": float(loss_weight_scale),
        "n_win_groups": int(n_win_groups),
        "n_loss_gated_groups": int(n_loss_gated_groups),
        "weight_sum": float(np.sum(weights, dtype=np.float64)),
        "weight_mean_abs": float(np.mean(np.abs(weights[nz]))) if np.any(nz) else 0.0,
    }
    return weights, stats


def compute_clipped_contrastive_loss_per_row(
    student_logits: torch.Tensor,
    init_logits: torch.Tensor,
    chosen_idx: torch.Tensor,
    cand_mask: torch.Tensor,
    adv: torch.Tensor,
    *,
    clip_eps: float = 0.25,
) -> torch.Tensor:
    """Clipped probability-ratio policy loss for signed advantages `adv` (`+` reinforce, `-` suppress)."""
    masked_s = student_logits.float().masked_fill(~cand_mask, -1e9)
    masked_i = init_logits.float().masked_fill(~cand_mask, -1e9)
    logp_s = F.log_softmax(masked_s, dim=-1).gather(1, chosen_idx.unsqueeze(1)).squeeze(1)
    logp_i = F.log_softmax(masked_i, dim=-1).gather(1, chosen_idx.unsqueeze(1)).squeeze(1).detach()
    log_ratio = torch.clamp(logp_s - logp_i, min=-4.0, max=4.0)
    ratio = torch.exp(log_ratio)
    clipped = torch.clamp(ratio, 1.0 - float(clip_eps), 1.0 + float(clip_eps))
    # Standard PPO surrogate: maximize min(adv * ratio, adv * clipped) => minimize -min(...)
    surr1 = adv * ratio
    surr2 = adv * clipped
    return -torch.minimum(surr1, surr2)


@torch.no_grad()
def evaluate_exit_holdout(
    student: PureCivFormer,
    init_model: PureCivFormer,
    val_pos: Mapping[str, np.ndarray],
    val_neg: Mapping[str, np.ndarray],
    val_k1: Mapping[str, np.ndarray],
    *,
    device: torch.device,
    batch_size: int = 512,
    use_bf16: bool = True,
    n_bootstrap: int = 2000,
    boot_seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate student vs init_model on strictly disjoint held-out openings."""
    student.eval()
    init_model.eval()

    def _score_dataset(ds: Mapping[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(ds["sub_id"])
        dlogp = np.zeros(n, dtype=np.float64)
        kl = np.zeros(n, dtype=np.float64)
        agree = np.zeros(n, dtype=np.float64)
        sub = np.asarray(ds["sub_id"], dtype=np.int64)
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            idx = np.arange(start, end, dtype=np.int64)
            s_logits, cm = de._forward_logits_batch(student, ds, idx, device=device, use_bf16=use_bf16)
            i_logits, _ = de._forward_logits_batch(init_model, ds, idx, device=device, use_bf16=use_bf16)
            chosen = torch.from_numpy(ds["chosen_idx"][idx]).to(device=device, dtype=torch.long)
            ms = s_logits.float().masked_fill(~cm, -1e9)
            mi = i_logits.float().masked_fill(~cm, -1e9)
            lps = F.log_softmax(ms, dim=-1)
            lpi = F.log_softmax(mi, dim=-1)
            pi = torch.exp(lpi) * cm.float()
            row_kl = torch.sum(pi * (lpi - lps), dim=-1)
            row_dlogp = lps.gather(1, chosen.unsqueeze(1)).squeeze(1) - lpi.gather(1, chosen.unsqueeze(1)).squeeze(1)
            row_agree = (torch.argmax(ms, dim=-1) == torch.argmax(mi, dim=-1)).float()
            dlogp[start:end] = row_dlogp.cpu().numpy()
            kl[start:end] = row_kl.cpu().numpy()
            agree[start:end] = row_agree.cpu().numpy()
        return dlogp, kl, agree, sub

    pos_dlogp, pos_kl, pos_agree, _ = _score_dataset(val_pos)
    neg_dlogp, neg_kl, neg_agree, _ = _score_dataset(val_neg)
    k1_dlogp, k1_kl, k1_agree, k1_sub = _score_dataset(val_k1)

    # Group-level contrastive margin per cf_group_id and per opening source_seed
    pos_g = np.asarray(val_pos["cf_group_id"], dtype=np.int64)
    neg_g = np.asarray(val_neg["cf_group_id"], dtype=np.int64)
    pos_ss = np.asarray(val_pos["source_seed"], dtype=np.int64)
    common_g = sorted(set(pos_g.tolist()) & set(neg_g.tolist()))

    group_margins: List[float] = []
    group_opening: List[int] = []
    opening_margins_map: Dict[int, List[float]] = {}
    for g in common_g:
        pm = pos_g == g
        nm = neg_g == g
        m_val = float(np.mean(pos_dlogp[pm]) - np.mean(neg_dlogp[nm]))
        op = int(pos_ss[pm][0])
        group_margins.append(m_val)
        group_opening.append(op)
        opening_margins_map.setdefault(op, []).append(m_val)

    gm_arr = np.asarray(group_margins, dtype=np.float64)
    op_keys = sorted(opening_margins_map.keys())
    op_means = np.asarray([float(np.mean(opening_margins_map[k])) for k in op_keys], dtype=np.float64)

    # Opening-cluster bootstrap 95% CI on mean opening contrastive margin
    rng = np.random.default_rng(int(boot_seed))
    boot_lo, boot_hi, p_boot_gt0 = 0.0, 0.0, 1.0
    if len(op_means) >= 2:
        draws = rng.integers(0, len(op_means), size=(int(n_bootstrap), len(op_means)))
        bmeans = np.mean(op_means[draws], axis=1)
        boot_lo = float(np.percentile(bmeans, 2.5))
        boot_hi = float(np.percentile(bmeans, 97.5))
        p_boot_gt0 = float(np.mean(bmeans <= 0.0))

    # Per-subsystem KL and agreement on selection-free k1 holdout
    sub_kl: Dict[str, float] = {}
    sub_agree: Dict[str, float] = {}
    max_sub_kl = 0.0
    for s in sorted(np.unique(k1_sub).tolist()):
        m = k1_sub == s
        sk = float(np.mean(k1_kl[m]))
        sa = float(np.mean(k1_agree[m]))
        sub_kl[str(s)] = round(sk, 6)
        sub_agree[str(s)] = round(sa, 6)
        if int(np.sum(m)) >= 20:
            max_sub_kl = max(max_sub_kl, sk)

    u_mask = k1_sub == 5
    unit_order_agree = float(np.mean(k1_agree[u_mask])) if np.any(u_mask) else 1.0

    return {
        "n_val_openings": int(len(op_keys)),
        "n_val_groups": int(len(gm_arr)),
        "val_pos_rows": int(len(pos_dlogp)),
        "val_neg_rows": int(len(neg_dlogp)),
        "val_k1_rows": int(len(k1_dlogp)),
        "val_pos_mean_dlogp": round(float(np.mean(pos_dlogp)), 6) if len(pos_dlogp) else 0.0,
        "val_neg_mean_dlogp": round(float(np.mean(neg_dlogp)), 6) if len(neg_dlogp) else 0.0,
        "val_group_margin_mean": round(float(np.mean(gm_arr)), 6) if len(gm_arr) else 0.0,
        "val_opening_margin_mean": round(float(np.mean(op_means)), 6) if len(op_means) else 0.0,
        "val_opening_margin_ci95": [round(boot_lo, 6), round(boot_hi, 6)],
        "val_opening_margin_p_le0": round(p_boot_gt0, 6),
        "val_group_rank_acc": round(float(np.mean(gm_arr > 0.0) + 0.5 * np.mean(gm_arr == 0.0)), 6) if len(gm_arr) else 0.5,
        "val_opening_rank_acc": round(float(np.mean(op_means > 0.0) + 0.5 * np.mean(op_means == 0.0)), 6) if len(op_means) else 0.5,
        "val_k1_mean_kl": round(float(np.mean(k1_kl)), 6) if len(k1_kl) else 0.0,
        "val_k1_max_sub_kl": round(max_sub_kl, 6),
        "val_k1_top1_agree": round(float(np.mean(k1_agree)), 6) if len(k1_agree) else 1.0,
        "val_unit_order_agree": round(unit_order_agree, 6),
        "val_per_sub_kl": sub_kl,
        "val_per_sub_agree": sub_agree,
        "per_opening_margins": {str(k): round(float(np.mean(opening_margins_map[k])), 6) for k in op_keys},
    }


def train_reseed_exit(
    *,
    init_checkpoint: Path,
    pos_npz: Path,
    neg_npz: Path,
    k1_npz: Path,
    out_dir: Path,
    mode: str,
    scope: str = "bridge_head_u1",
    val_frac: float = 0.20,
    split_seed: int = 20261214,
    shuffle_seed: int = 1337,
    steps: int = 1200,
    batch_size: int = 256,
    anchor_batch_size: int = 256,
    lr: float = 1.2e-4,
    trunk_lr: float = 2.5e-5,
    weight_decay: float = 1e-4,
    kl_coef: float = 3.0,
    anchor_kl_coef: float = 3.0,
    clip_eps: float = 0.25,
    sub_weight_power: float = 0.5,
    outcome_gate: bool = False,
    loss_weight_scale: float = 0.25,
    seed: int = 42,
    device_str: str = "auto",
) -> Dict[str, Any]:
    if mode not in ("contrastive_real", "contrastive_shuffled", "pos_sft_real", "ctrl_k1"):
        raise ValueError(f"Unsupported mode: {mode!r}")

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    device = torch.device(
        "cuda" if (device_str == "auto" and torch.cuda.is_available()) else (device_str if device_str != "auto" else "cpu")
    )
    use_bf16 = device.type == "cuda"

    t0 = time.time()
    raw_pos = load_exit_npz(pos_npz)
    raw_neg = load_exit_npz(neg_npz)
    raw_k1 = load_exit_npz(k1_npz)

    train_seeds, val_seeds = stratified_opening_split(
        raw_pos["source_seed"],
        raw_pos["diff_id"],
        val_frac=val_frac,
        split_seed=split_seed,
    )
    val_seed_set = set(val_seeds.tolist())
    train_seed_set = set(train_seeds.tolist())

    def _split_by_openings(ds: Mapping[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        ss = ds["source_seed"]
        is_val = np.isin(ss, val_seeds)
        is_tr = np.isin(ss, train_seeds)
        # Also exclude val openings from k1 even if k1 has extra openings not in pos
        tr_idx = np.flatnonzero(is_tr)
        va_idx = np.flatnonzero(is_val)
        return slice_batch(ds, tr_idx), slice_batch(ds, va_idx)

    tr_pos, va_pos = _split_by_openings(raw_pos)
    tr_neg, va_neg = _split_by_openings(raw_neg)
    tr_k1, va_k1 = _split_by_openings(raw_k1)

    # Zero-overlap invariant check
    assert not (set(tr_pos["source_seed"].tolist()) & set(va_pos["source_seed"].tolist()))
    assert not (set(tr_pos["cf_group_id"].tolist()) & set(va_pos["cf_group_id"].tolist()))
    assert not (set(tr_k1["source_seed"].tolist()) & val_seed_set)

    # Build primary training dataset + per-row signed advantage weights
    weight_stats: Dict[str, Any] = {}
    if mode in ("contrastive_real", "contrastive_shuffled"):
        tr_main = concat_batches([tr_pos, tr_neg])
        is_pos = np.concatenate(
            [np.ones(len(tr_pos["sub_id"]), dtype=bool), np.zeros(len(tr_neg["sub_id"]), dtype=bool)],
            axis=0,
        )
        sub_table = de.compute_subsystem_weights(tr_main["sub_id"], power=float(sub_weight_power))
        adv_w, weight_stats = compute_group_balanced_contrastive_weights(
            tr_main["cf_group_id"],
            tr_main["cf_score"],
            is_pos,
            subsystem_weights=sub_table[tr_main["sub_id"]],
            shuffle_seed=(int(shuffle_seed) if mode == "contrastive_shuffled" else None),
            official_outcome=tr_main.get("official_outcome"),
            outcome_gate=bool(outcome_gate),
            loss_weight_scale=float(loss_weight_scale),
        )
        keep_nz = np.flatnonzero(np.abs(adv_w) > 0.0)
        tr_main = slice_batch(tr_main, keep_nz)
        adv_w = adv_w[keep_nz]
    elif mode == "pos_sft_real":
        tr_main = tr_pos
        raw_mag = np.clip(
            np.log1p(np.maximum(0.0, tr_main["cf_score"].astype(np.float64))) / math.log1p(25.0),
            0.25,
            2.0,
        )
        if outcome_gate and "official_outcome" in tr_main:
            oo = np.asarray(tr_main["official_outcome"], dtype=np.int64)
            raw_mag = np.where(oo <= 0, raw_mag * float(loss_weight_scale), raw_mag)
        adv_w = (raw_mag / max(1e-8, float(np.mean(raw_mag)))).astype(np.float32)
        weight_stats = {
            "n_rows": int(len(adv_w)),
            "weight_mean": float(np.mean(adv_w)),
            "outcome_gate": bool(outcome_gate and "official_outcome" in tr_main),
            "loss_weight_scale": float(loss_weight_scale),
        }
    else:  # ctrl_k1
        # Match row scale of pos_sft_real via stratified/uniform cap if k1 is larger
        rng_k1 = np.random.default_rng(int(seed) + 17)
        cap_n = min(len(tr_k1["sub_id"]), max(len(tr_pos["sub_id"]), 1))
        pick = np.sort(rng_k1.choice(len(tr_k1["sub_id"]), size=cap_n, replace=False))
        tr_main = slice_batch(tr_k1, pick)
        adv_w = np.ones(len(tr_main["sub_id"]), dtype=np.float32)
        weight_stats = {"n_rows": int(len(adv_w)), "weight_mean": 1.0}

    if not mode.startswith("contrastive_"):
        sub_table = de.compute_subsystem_weights(tr_main["sub_id"], power=float(sub_weight_power))
    sub_table_t = torch.from_numpy(sub_table).to(device=device, dtype=torch.float32)

    init_model = load_cvfc_binary(str(init_checkpoint)).to(device)
    init_model.eval()
    for p in init_model.parameters():
        p.requires_grad_(False)

    student = copy.deepcopy(init_model).to(device)
    bridge_params, trunk_params, n_train, n_total = de.configure_student_trainable_params(student, scope)
    param_groups: List[Dict[str, Any]] = []
    if bridge_params:
        param_groups.append({"params": bridge_params, "lr": float(lr), "weight_decay": float(weight_decay)})
    if trunk_params:
        param_groups.append({"params": trunk_params, "lr": float(trunk_lr), "weight_decay": float(weight_decay)})
    opt = torch.optim.AdamW(param_groups)

    init_vec = torch.cat([p.detach().float().reshape(-1) for p in bridge_params + trunk_params]).cpu()

    # Baseline holdout eval (init == student => margin=0, kl=0, agree=1)
    baseline_val = evaluate_exit_holdout(
        student,
        init_model,
        va_pos,
        va_neg,
        va_k1,
        device=device,
        batch_size=max(256, int(batch_size)),
        use_bf16=use_bf16,
    )

    rng = np.random.default_rng(int(seed))
    n_main = len(tr_main["sub_id"])
    n_anc = len(tr_k1["sub_id"])
    warmup_steps = max(20, int(0.08 * steps))

    # PureCivFormer uses LayerNorm (no BatchNorm); keeping eval() disables dropout noise
    # so KL(P_init || P_student) == 0.0 and ratio == 1.0 EXACTLY at theta == theta_init.
    student.eval()
    loss_hist: List[float] = []
    pg_hist: List[float] = []
    kl_hist: List[float] = []

    for step in range(1, int(steps) + 1):
        # Cosine LR with linear warmup
        if step <= warmup_steps:
            lr_scale = float(step) / float(max(1, warmup_steps))
        else:
            prog = float(step - warmup_steps) / float(max(1, steps - warmup_steps))
            lr_scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        for gi, pg in enumerate(opt.param_groups):
            base_lr = float(lr) if (gi == 0 and bridge_params) else float(trunk_lr)
            pg["lr"] = base_lr * lr_scale

        idx = rng.integers(0, n_main, size=min(int(batch_size), n_main))
        s_logits, cm = de._forward_logits_batch(student, tr_main, idx, device=device, use_bf16=use_bf16)
        with torch.no_grad():
            i_logits, _ = de._forward_logits_batch(init_model, tr_main, idx, device=device, use_bf16=use_bf16)
            i_probs = F.softmax(i_logits.float().masked_fill(~cm, -1e9), dim=-1) * cm.float()

        chosen_t = torch.from_numpy(tr_main["chosen_idx"][idx]).to(device=device, dtype=torch.long)
        adv_t = torch.from_numpy(adv_w[idx]).to(device=device, dtype=torch.float32)
        sw_t = sub_table_t[torch.from_numpy(tr_main["sub_id"][idx]).to(device=device, dtype=torch.long)]
        sw_t = sw_t / torch.clamp(sw_t.mean(), min=1e-6)

        row_pg = compute_clipped_contrastive_loss_per_row(
            s_logits, i_logits, chosen_t, cm, adv_t, clip_eps=float(clip_eps)
        )
        row_kl = de.compute_forward_kl_per_row(s_logits, i_probs, cm)
        # Contrastive advantages already include the subsystem factors.
        # Keep KL weighting independent of the signed objective.
        loss_pg = row_pg.mean() if mode.startswith("contrastive_") else (row_pg * sw_t).mean()
        loss_kl_main = (row_kl * sw_t).mean()

        # Selection-free k1 init-KL anchor batch (keeps peaceful/global policy tight to init)
        loss_kl_anc = torch.tensor(0.0, device=device)
        if float(anchor_kl_coef) > 0.0 and n_anc > 0:
            a_idx = rng.integers(0, n_anc, size=min(int(anchor_batch_size), n_anc))
            as_logits, acm = de._forward_logits_batch(student, tr_k1, a_idx, device=device, use_bf16=use_bf16)
            with torch.no_grad():
                ai_logits, _ = de._forward_logits_batch(init_model, tr_k1, a_idx, device=device, use_bf16=use_bf16)
                ai_probs = F.softmax(ai_logits.float().masked_fill(~acm, -1e9), dim=-1) * acm.float()
            a_sw = sub_table_t[torch.from_numpy(tr_k1["sub_id"][a_idx]).to(device=device, dtype=torch.long)]
            a_sw = a_sw / torch.clamp(a_sw.mean(), min=1e-6)
            loss_kl_anc = (de.compute_forward_kl_per_row(as_logits, ai_probs, acm) * a_sw).mean()

        loss = loss_pg + float(kl_coef) * loss_kl_main + float(anchor_kl_coef) * loss_kl_anc
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bridge_params + trunk_params, max_norm=1.0)
        opt.step()

        loss_hist.append(float(loss.detach().item()))
        pg_hist.append(float(loss_pg.detach().item()))
        kl_hist.append(float((loss_kl_main + loss_kl_anc).detach().item()))
        if step % max(1, steps // 6) == 0 or step == steps:
            print(
                f"[exit:{mode}] step={step}/{steps} loss={loss_hist[-1]:.5f} "
                f"pg={pg_hist[-1]:.5f} kl_sum={kl_hist[-1]:.5f}",
                flush=True,
            )

    final_vec = torch.cat([p.detach().float().reshape(-1) for p in bridge_params + trunk_params]).cpu()
    delta_l2 = float(torch.linalg.vector_norm(final_vec - init_vec).item())

    final_val = evaluate_exit_holdout(
        student,
        init_model,
        va_pos,
        va_neg,
        va_k1,
        device=device,
        batch_size=max(256, int(batch_size)),
        use_bf16=use_bf16,
    )

    cvfc_path = out_dir / f"student_exit_{mode}_{scope}.cvfc"
    export_cvfc_binary(student.eval().cpu(), str(cvfc_path))

    report = {
        "mode": mode,
        "scope": scope,
        "init_checkpoint": str(init_checkpoint),
        "cvfc_path": str(cvfc_path),
        "n_trainable": int(n_train),
        "n_total": int(n_total),
        # Each sampled decision reads a stored state. Even a trainable GRU
        # receives gradients only through the current decision's residual.
        "memory_telemetry": {
            "bptt_len": 1,
            "state_source": "stored_mem_prev",
            "mem_gru_trainable": any(p.requires_grad for p in student.mem_gru.parameters()),
        },
        "train_openings": sorted(int(x) for x in train_seed_set),
        "val_openings": sorted(int(x) for x in val_seed_set),
        "n_train_rows": int(n_main),
        "n_anchor_rows": int(n_anc),
        "weight_stats": weight_stats,
        "hyperparams": {
            "steps": int(steps),
            "batch_size": int(batch_size),
            "anchor_batch_size": int(anchor_batch_size),
            "lr": float(lr),
            "trunk_lr": float(trunk_lr),
            "weight_decay": float(weight_decay),
            "kl_coef": float(kl_coef),
            "anchor_kl_coef": float(anchor_kl_coef),
            "clip_eps": float(clip_eps),
            "sub_weight_power": float(sub_weight_power),
            "outcome_gate": bool(outcome_gate),
            "loss_weight_scale": float(loss_weight_scale),
            "seed": int(seed),
            "shuffle_seed": int(shuffle_seed),
            "split_seed": int(split_seed),
            "val_frac": float(val_frac),
        },
        "delta_l2_vs_init": round(delta_l2, 6),
        "final_train_loss": round(loss_hist[-1], 6) if loss_hist else 0.0,
        "final_train_pg": round(pg_hist[-1], 6) if pg_hist else 0.0,
        "step1_train_kl_sum": round(kl_hist[0], 6) if kl_hist else 0.0,
        "final_train_kl_sum": round(kl_hist[-1], 6) if kl_hist else 0.0,
        "baseline_val": baseline_val,
        "final_val": final_val,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "exit_distill_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Reseed-Verified Contrastive & KL-Anchored ExIt Distillation")
    ap.add_argument("--init-checkpoint", type=Path, required=True)
    ap.add_argument("--pos-npz", type=Path, required=True)
    ap.add_argument("--neg-npz", type=Path, required=True)
    ap.add_argument("--k1-npz", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--mode",
        choices=["contrastive_real", "contrastive_shuffled", "pos_sft_real", "ctrl_k1"],
        required=True,
    )
    ap.add_argument("--scope", choices=["bridge_head", "bridge_head_u1", "full_trunk"], default="bridge_head_u1")
    ap.add_argument("--val-frac", type=float, default=0.20)
    ap.add_argument("--split-seed", type=int, default=20261214)
    ap.add_argument("--shuffle-seed", type=int, default=1337)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--anchor-batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--trunk-lr", type=float, default=2.5e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--kl-coef", type=float, default=3.0)
    ap.add_argument("--anchor-kl-coef", type=float, default=3.0)
    ap.add_argument("--clip-eps", type=float, default=0.25)
    ap.add_argument("--sub-weight-power", type=float, default=0.5)
    ap.add_argument(
        "--outcome-gate",
        action="store_true",
        help="Downweight contrastive groups from losing games (official_outcome <= 0) by --loss-weight-scale while preserving per-group zero-sum",
    )
    ap.add_argument(
        "--loss-weight-scale",
        type=float,
        default=0.25,
        help="Magnitude scale applied to losing-game groups (official_outcome <= 0) when --outcome-gate is active (default 0.25)",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    rep = train_reseed_exit(
        init_checkpoint=args.init_checkpoint,
        pos_npz=args.pos_npz,
        neg_npz=args.neg_npz,
        k1_npz=args.k1_npz,
        out_dir=args.out_dir,
        mode=args.mode,
        scope=args.scope,
        val_frac=args.val_frac,
        split_seed=args.split_seed,
        shuffle_seed=args.shuffle_seed,
        steps=args.steps,
        batch_size=args.batch_size,
        anchor_batch_size=args.anchor_batch_size,
        lr=args.lr,
        trunk_lr=args.trunk_lr,
        weight_decay=args.weight_decay,
        kl_coef=args.kl_coef,
        anchor_kl_coef=args.anchor_kl_coef,
        clip_eps=args.clip_eps,
        sub_weight_power=args.sub_weight_power,
        outcome_gate=args.outcome_gate,
        loss_weight_scale=args.loss_weight_scale,
        seed=args.seed,
        device_str=args.device,
    )
    print(json.dumps(rep["final_val"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
