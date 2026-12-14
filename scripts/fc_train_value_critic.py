#!/usr/bin/env python3
"""Calibrated Pairwise Win-Value + 20T Cap-Risk Critic Trainer (`scripts/fc_train_value_critic.py`).

Directly targets `CRITIC_RANKING_CEILING` and unlocks Benchmark #1 FoW-safe belief-consistent
ISMCTS (Cowling et al. 2012) by training a calibrated state-value evaluator on verified
zero-leak `.npz` trajectory shards (zero additional CPU rollout cost when reusing shards):

  1. Deduplicates each shard to 1 start-of-turn canonical world snapshot per `(episode_id, turn)`
     (eliminating 20x tactical-row weighting bias and fitting 18 shards in ~3 GB RAM).
  2. Enforces strict zero-overlap opening-grouped train/val partitioning (`source_seed` and
     `cf_group_id` completely disjoint).
  3. Trains BOTH `critic_real` and a within-opening permuted null `critic_perm` optimizing:
       - Turn-matched within-opening pairwise Bradley-Terry ranking loss (`win > loss` inside
         the same `cf_group_id` at matched turn bucket `turn // 5`),
       - Pure-victory BCE calibration loss (`official_outcome`),
       - 20-turn capital-loss risk BCE loss (`cap_risk_20t_label` masked by `cap_risk_20t_valid`).
  4. Evaluates strictly on disjoint holdout openings across phase buckets (`T30-59`, `T60-99`,
     `T100-149`, `T150-199`, `T200+`) and exact turns (`T50`, `T100`, `T150`, `T200`), reporting
     within-opening pairwise ranking accuracy, pooled pure-victory AUROC/Brier, 20T cap-risk AUROC,
     and a hard Go/No-Go search gate before any ISMCTS rollout budget is spent.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from civ_ai.civ5.models.pure_civformer import PureCivFormer, WORLD_SLOT_EMP, load_cvfc_binary  # noqa: E402
from civ_ai.civ5.training.fc_gpu_rl_trainer import _autocast_ctx  # noqa: E402


def _unpack_rel_2bit_varlen(rel_packed: torch.Tensor, l_world: int) -> torch.Tensor:
    """Bug #234 fix: Unpack `[B, (L*L+3)//4]` uint8 2-bit relation codes -> `[B, L, L]` for any varlen `L`."""
    B = int(rel_packed.shape[0])
    L = int(l_world)
    need_bytes = (L * L + 3) // 4
    if int(rel_packed.shape[1]) < need_bytes:
        raise ValueError(f"rel_packed width {rel_packed.shape[1]} < needed {need_bytes} for L={L}")
    p = rel_packed[:, :need_bytes].to(dtype=torch.uint8)
    b0 = p & 0x03
    b1 = (p >> 2) & 0x03
    b2 = (p >> 4) & 0x03
    b3 = (p >> 6) & 0x03
    flat = torch.stack((b0, b1, b2, b3), dim=-1).reshape(B, -1)
    return flat[:, : L * L].reshape(B, L, L)


def _opening_ids(data: Mapping[str, np.ndarray]) -> np.ndarray:
    """Bug #234 fix: Return true opening ID (`source_seed`), falling back to `cf_group_id` only if absent.

    On real `.npz` shards, `cf_group_id` encodes decision-level `(source_seed, turn_bucket, sub_id)`
    (~7,200 unique IDs per 12-opening shard), whereas `source_seed` is the exact opening ID.
    """
    if "source_seed" in data:
        return np.asarray(data["source_seed"], dtype=np.int64)
    return np.asarray(data["cf_group_id"], dtype=np.int64)


SNAPSHOT_KEYS: Tuple[str, ...] = (
    "world_feat",
    "world_type",
    "world_mask",
    "world_hex_qr",
    "world_rel_packed",
    "world_len",
    "mem_prev",
    "plan_probs",
    "map_w",
    "turn",
    "diff_id",
    "episode_id",
    "cf_group_id",
    "source_seed",
    "official_outcome",
    "cap_risk_20t_label",
    "cap_risk_20t_valid",
)


def _pad_world_arrays_to_lmax(data: Dict[str, np.ndarray], l_max: int) -> Dict[str, np.ndarray]:
    """Pad variable-length world arrays to a common `l_max` across shards."""
    l_cur = int(data["world_feat"].shape[1])
    if l_cur == l_max:
        return data
    if l_cur > l_max:
        raise ValueError(f"shard world_len {l_cur} exceeds l_max {l_max}")
    n = int(data["world_feat"].shape[0])
    pad = l_max - l_cur
    out = dict(data)
    out["world_feat"] = np.pad(data["world_feat"], ((0, 0), (0, pad), (0, 0)), mode="constant")
    out["world_type"] = np.pad(data["world_type"], ((0, 0), (0, pad)), mode="constant")
    out["world_mask"] = np.pad(data["world_mask"], ((0, 0), (0, pad)), mode="constant")
    out["world_hex_qr"] = np.pad(data["world_hex_qr"], ((0, 0), (0, pad), (0, 0)), mode="constant")
    if "world_rel_packed" in data:
        # Unpack -> pad 2D [N, L, L] -> repack 2-bit bytes cleanly for any varlen l_cur -> l_max
        rel_full = np.zeros((n, l_max, l_max), dtype=np.uint8)
        packed = torch.from_numpy(np.asarray(data["world_rel_packed"], dtype=np.uint8))
        unpacked = _unpack_rel_2bit_varlen(packed, l_cur).numpy()
        rel_full[:, :l_cur, :l_cur] = unpacked
        flat = rel_full.reshape(n, l_max * l_max)
        n_bytes = (l_max * l_max + 3) // 4
        if flat.shape[1] < n_bytes * 4:
            flat = np.pad(flat, ((0, 0), (0, n_bytes * 4 - flat.shape[1])), mode="constant")
        reshaped = flat.reshape(n, n_bytes, 4)
        repacked = (
            (reshaped[:, :, 0] & 0x3)
            | ((reshaped[:, :, 1] & 0x3) << 2)
            | ((reshaped[:, :, 2] & 0x3) << 4)
            | ((reshaped[:, :, 3] & 0x3) << 6)
        ).astype(np.uint8)
        out["world_rel_packed"] = repacked
    return out


def derive_cap_risk_50t_labels(
    data: Mapping[str, np.ndarray],
    *,
    horizon: int = 50,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reconstruct exact `-50T` capital-loss horizon labels (`cap_risk_50t_{label,valid}`) from
    recorded `cap_risk_20t_{label,valid}`, `episode_id`, and `turn` with zero new CPU rollouts.

    For any episode with a recorded capital loss (`cap_risk_20t_valid & cap_risk_20t_label > 0.5`),
    the exact capital-loss turn is `t_cap = max(turn[pos20]) + 1`. Valid pre-loss turns (`turn < t_cap`)
    receive `1.0` iff `0 < t_cap - turn <= horizon` else `0.0`; post-loss / invalid turns receive
    `valid=False, label=-1.0`. Episodes with zero capital losses retain `cap_risk_20t_valid` with
    `label=0.0` on valid rows and `-1.0` on invalid rows.
    """
    ep_ids = np.asarray(data["episode_id"], dtype=np.int64)
    turns = np.asarray(data["turn"], dtype=np.int32)
    c20 = np.asarray(data["cap_risk_20t_label"], dtype=np.float32)
    v20 = np.asarray(data["cap_risk_20t_valid"], dtype=bool)
    n = len(ep_ids)
    c50 = np.full(n, -1.0, dtype=np.float32)
    v50 = np.zeros(n, dtype=bool)
    if n == 0:
        return c50, v50

    order = np.argsort(ep_ids, kind="mergesort")
    sorted_ep = ep_ids[order]
    _, starts, counts = np.unique(sorted_ep, return_index=True, return_counts=True)
    h_int = int(horizon)
    for st, cnt in zip(starts.tolist(), counts.tolist()):
        rows = order[st : st + cnt]
        r_v20 = v20[rows]
        r_c20 = c20[rows]
        r_t = turns[rows]
        pos_m = r_v20 & (r_c20 > 0.5)
        if bool(np.any(pos_m)):
            t_cap = int(r_t[pos_m].max()) + 1
            vm = r_v20 & (r_t < t_cap)
            v50[rows] = vm
            lbl = np.where((t_cap - r_t) <= h_int, 1.0, 0.0).astype(np.float32)
            c50[rows] = np.where(vm, lbl, -1.0).astype(np.float32)
        else:
            v50[rows] = r_v20
            c50[rows] = np.where(r_v20, 0.0, -1.0).astype(np.float32)
    return c50, v50


def extract_turn_snapshots_from_shards(
    shard_paths: Sequence[Path],
    *,
    min_turn: int = 10,
    max_turn: int = 330,
) -> Dict[str, np.ndarray]:
    """Deduplicate `.npz` decision shards to 1 canonical start-of-turn frame per `(episode_id, turn)`."""
    if not shard_paths:
        raise ValueError("shard_paths must be non-empty")
    chunks: List[Dict[str, np.ndarray]] = []
    l_max = 0
    for sp in shard_paths:
        with np.load(str(sp), allow_pickle=False) as z:
            ep = np.asarray(z["episode_id"], dtype=np.int64)
            turn = np.asarray(z["turn"], dtype=np.int32)
            n = len(ep)
            if n == 0:
                continue
            # Vectorized first occurrence of each (episode_id, turn) preserving file order
            key = ep * 10000 + turn
            keep = np.zeros(n, dtype=bool)
            seen: Dict[int, None] = {}
            # Fast boundary check: consecutive rows usually share (ep, turn)
            change = np.ones(n, dtype=bool)
            if n > 1:
                change[1:] = key[1:] != key[:-1]
            cand_idx = np.flatnonzero(change)
            for idx in cand_idx:
                t_val = int(turn[idx])
                if t_val < min_turn or t_val > max_turn:
                    continue
                k_val = int(key[idx])
                if k_val not in seen:
                    seen[k_val] = None
                    keep[idx] = True
            idx_keep = np.flatnonzero(keep)
            if len(idx_keep) == 0:
                continue
            chunk = {}
            for k in SNAPSHOT_KEYS:
                if k in z.files:
                    chunk[k] = np.asarray(z[k][idx_keep])
            l_max = max(l_max, int(chunk["world_feat"].shape[1]))
            chunks.append(chunk)

    if not chunks:
        raise RuntimeError("No turn snapshots extracted from shards")
    padded = [_pad_world_arrays_to_lmax(c, l_max) for c in chunks]
    merged: Dict[str, np.ndarray] = {}
    for k in padded[0].keys():
        merged[k] = np.concatenate([c[k] for c in padded], axis=0)
    if "cap_risk_20t_label" in merged and "cap_risk_20t_valid" in merged and "turn" in merged:
        c50, v50 = derive_cap_risk_50t_labels(merged, horizon=50)
        merged["cap_risk_50t_label"] = c50
        merged["cap_risk_50t_valid"] = v50
    return merged


def assert_disjoint_openings(
    train_data: Mapping[str, np.ndarray],
    val_data: Mapping[str, np.ndarray],
) -> None:
    """Fail closed if any `source_seed` or `cf_group_id` appears in both train and val."""
    tr_seeds = set(np.asarray(train_data["source_seed"], dtype=np.int64).tolist())
    va_seeds = set(np.asarray(val_data["source_seed"], dtype=np.int64).tolist())
    overlap_seeds = tr_seeds & va_seeds
    if overlap_seeds:
        raise ValueError(f"Train/val source_seed leakage detected: {len(overlap_seeds)} overlapping seeds")
    tr_groups = set(np.asarray(train_data["cf_group_id"], dtype=np.int64).tolist())
    va_groups = set(np.asarray(val_data["cf_group_id"], dtype=np.int64).tolist())
    overlap_groups = tr_groups & va_groups
    if overlap_groups:
        raise ValueError(f"Train/val cf_group_id leakage detected: {len(overlap_groups)} overlapping groups")


def permute_episode_outcomes_within_group(
    data: Mapping[str, np.ndarray],
    *,
    seed: int = 20261213,
    scope: str = "within_difficulty",
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Permute episode-level `(official_outcome, cap_risk_20t_label, cap_risk_20t_valid)`.

    Bug #258 fix: defaults to `scope="within_difficulty"` (cross-opening permutation within each
    `diff_id`) so non-mixed openings (all-win or all-loss across replicas, 55.3% of the 54-shard
    corpus) do NOT retain 100% unchanged real win/cap-risk labels (`+0.458` real-win correlation
    and `0.9025` `cap_risk_20t` AUROC leak observed under `within_opening`). Preserves exact
    episode-level marginal win rate per difficulty (or per opening if `scope="within_opening"`),
    allows fixed points to avoid forced-derangement `-1/(K-1)` anti-correlation, and keeps
    `cap_risk_20t_valid` aligned with `cap_risk_20t_label` so `-1.0` sentinels never leak.
    """
    if scope not in ("within_difficulty", "within_opening"):
        raise ValueError(f"Unsupported perm scope={scope!r}; expected 'within_difficulty' or 'within_opening'")
    seed_seq = np.random.SeedSequence(int(seed))
    rng_win, rng_cap20, rng_cap50 = [np.random.default_rng(s) for s in seed_seq.spawn(3)]
    ep_ids = np.asarray(data["episode_id"], dtype=np.int64)
    groups = _opening_ids(data)
    diffs = np.asarray(data["diff_id"], dtype=np.int64)
    outcomes = np.asarray(data["official_outcome"], dtype=np.int8)

    # Map each episode to its (opening_id, diff_id), binary win label, and episode row length
    ep_to_rows: Dict[int, np.ndarray] = {}
    ep_to_gd: Dict[int, Tuple[int, int]] = {}
    ep_to_win: Dict[int, int] = {}
    ep_to_len: Dict[int, int] = {}
    order = np.argsort(ep_ids, kind="mergesort")
    sorted_ep = ep_ids[order]
    uniq_ep, starts, counts = np.unique(sorted_ep, return_index=True, return_counts=True)
    for u, st, cnt in zip(uniq_ep.tolist(), starts.tolist(), counts.tolist()):
        rows = order[st : st + cnt]
        ep_to_rows[u] = rows
        ep_to_gd[u] = (int(groups[rows[0]]), int(diffs[rows[0]]))
        ep_to_win[u] = int(outcomes[rows[0]] > 0)
        ep_to_len[u] = int(cnt)

    gd_to_eps: Dict[Tuple[int, int], List[int]] = {}
    perm_buckets: Dict[Any, List[int]] = {}
    for u, gd in ep_to_gd.items():
        gd_to_eps.setdefault(gd, []).append(u)
        bkey: Any = gd[1] if scope == "within_difficulty" else gd
        perm_buckets.setdefault(bkey, []).append(u)

    mixed_groups = 0
    for gd in sorted(gd_to_eps.keys()):
        wins = [ep_to_win[e] for e in gd_to_eps[gd]]
        if len(set(wins)) > 1:
            mixed_groups += 1

    new_outcomes = outcomes.copy()
    orig_cap_label = np.asarray(data["cap_risk_20t_label"], dtype=np.float32)
    orig_cap_valid = np.asarray(data["cap_risk_20t_valid"], dtype=bool)
    new_cap_label = orig_cap_label.copy()
    new_cap_valid = orig_cap_valid.copy()
    has_cap50 = ("cap_risk_50t_label" in data) and ("cap_risk_50t_valid" in data)
    orig_cap50_label = np.asarray(data["cap_risk_50t_label"], dtype=np.float32) if has_cap50 else None
    orig_cap50_valid = np.asarray(data["cap_risk_50t_valid"], dtype=bool) if has_cap50 else None
    new_cap50_label = orig_cap50_label.copy() if orig_cap50_label is not None else None
    new_cap50_valid = orig_cap50_valid.copy() if orig_cap50_valid is not None else None
    real_ep_w: List[float] = []
    perm_ep_w: List[float] = []
    ep_lens: List[float] = []

    def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
        if a.size < 3 or np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    for bkey in sorted(perm_buckets.keys()):
        eps = sorted(perm_buckets[bkey])
        if scope == "within_difficulty" and len(eps) >= 8:
            # Bug #263 fix: single unconstrained permutation of N~700-1440 episodes has SD(corr)~0.026;
            # a +2.7sigma draw (corr(len, perm)=+0.070 in arb1099) aligns Epoch-1 gradients along the
            # dominant 1D survival/strength axis of PureCivFormer's trunk (perm val_w100=0.7908 vs 0.2765).
            # Select the most orthogonal draw across up to 64 independent permutations minimizing
            # max(|corr(y_real, y_perm)|, |corr(ep_len, y_perm)|, |row_weighted_corr|).
            r_vec = np.array([float(ep_to_win[e]) for e in eps], dtype=np.float64)
            l_vec = np.array([float(ep_to_len[e]) for e in eps], dtype=np.float64)
            best_perm = None
            best_obj = 1e9
            for _ in range(64):
                cand = rng_win.permutation(len(eps))
                p_vec = r_vec[cand]
                c_win = abs(_safe_corr(r_vec, p_vec))
                c_len = abs(_safe_corr(l_vec, p_vec))
                # Row-weighted correlation via exact episode-length weights
                w_sum = float(l_vec.sum())
                mu_r = float((l_vec * r_vec).sum() / max(1.0, w_sum))
                mu_p = float((l_vec * p_vec).sum() / max(1.0, w_sum))
                dr = r_vec - mu_r
                dp = p_vec - mu_p
                vr = float((l_vec * dr * dr).sum())
                vp = float((l_vec * dp * dp).sum())
                c_row = abs(float((l_vec * dr * dp).sum()) / np.sqrt(vr * vp)) if (vr > 1e-12 and vp > 1e-12) else 0.0
                obj = max(c_win, c_len, c_row)
                if obj < best_obj:
                    best_obj = obj
                    best_perm = cand
                    if best_obj <= 0.003:
                        break
            perm_idx = best_perm if best_perm is not None else rng_win.permutation(len(eps))
        else:
            perm_idx = rng_win.permutation(len(eps))
        bucket_rows_list: List[np.ndarray] = []
        for dst_i, src_i in enumerate(perm_idx.tolist()):
            dst_ep = eps[dst_i]
            src_ep = eps[src_i]
            src_w = ep_to_win[src_ep]
            dst_rows = ep_to_rows[dst_ep]
            bucket_rows_list.append(dst_rows)
            new_outcomes[dst_rows] = 1 if src_w > 0 else 0
            # Under legacy within_opening scope, swap episode cap_risk traces aligned with valid flags.
            if scope == "within_opening" and src_ep != dst_ep:
                src_rows = ep_to_rows[src_ep]
                src_cap = orig_cap_label[src_rows]
                src_val = orig_cap_valid[src_rows]
                map_i = np.clip(np.linspace(0, len(src_cap) - 1, len(dst_rows)).round().astype(np.int64), 0, len(src_cap) - 1)
                new_cap_label[dst_rows] = src_cap[map_i]
                new_cap_valid[dst_rows] = src_val[map_i]
                if has_cap50 and orig_cap50_label is not None and orig_cap50_valid is not None:
                    new_cap50_label[dst_rows] = orig_cap50_label[src_rows][map_i]
                    new_cap50_valid[dst_rows] = orig_cap50_valid[src_rows][map_i]
            real_ep_w.append(float(ep_to_win[dst_ep]))
            perm_ep_w.append(float(src_w))
            ep_lens.append(float(ep_to_len[dst_ep]))
        if scope == "within_difficulty" and bucket_rows_list:
            # Break terminal-turn linspace tail-alignment leak (+0.325 corr across losing episodes):
            # permute cap_risk labels across all valid rows in the difficulty bucket using independent
            # RNG streams while preserving exact per-difficulty positive rate and invalid (-1.0) rows.
            b_rows = np.concatenate(bucket_rows_list)
            v_rows = b_rows[orig_cap_valid[b_rows]]
            if v_rows.size > 1:
                new_cap_label[v_rows] = orig_cap_label[v_rows[rng_cap20.permutation(v_rows.size)]]
            if has_cap50 and orig_cap50_label is not None and orig_cap50_valid is not None:
                v50_rows = b_rows[orig_cap50_valid[b_rows]]
                if v50_rows.size > 1:
                    new_cap50_label[v50_rows] = orig_cap50_label[v50_rows[rng_cap50.permutation(v50_rows.size)]]

    r_arr = np.asarray(real_ep_w, dtype=np.float64)
    p_arr = np.asarray(perm_ep_w, dtype=np.float64)
    l_arr = np.asarray(ep_lens, dtype=np.float64)
    corr = _safe_corr(r_arr, p_arr)
    len_corr = _safe_corr(l_arr, p_arr)
    row_corr = _safe_corr((outcomes > 0).astype(np.float64), (new_outcomes > 0).astype(np.float64))
    vm_cap = orig_cap_valid & new_cap_valid
    cap_corr = _safe_corr(orig_cap_label[vm_cap], new_cap_label[vm_cap]) if vm_cap.sum() > 2 else 0.0
    out = dict(data)
    out["official_outcome"] = new_outcomes
    out["cap_risk_20t_label"] = new_cap_label
    out["cap_risk_20t_valid"] = new_cap_valid
    meta = {
        "perm_scope": scope,
        "n_episodes": len(ep_to_rows),
        "n_groups": len(gd_to_eps),
        "n_perm_buckets": len(perm_buckets),
        "n_mixed_groups": mixed_groups,
        "episode_win_corr_real_vs_perm": round(corr, 5),
        "episode_len_corr_real_vs_perm": round(len_corr, 5),
        "row_win_corr_real_vs_perm": round(row_corr, 5),
        "cap_risk_corr_real_vs_perm": round(cap_corr, 5),
    }
    if has_cap50 and orig_cap50_label is not None and orig_cap50_valid is not None:
        out["cap_risk_50t_label"] = new_cap50_label
        out["cap_risk_50t_valid"] = new_cap50_valid
        vm50 = orig_cap50_valid & new_cap50_valid
        cap50_corr = (
            float(np.corrcoef(orig_cap50_label[vm50], new_cap50_label[vm50])[0, 1])
            if (vm50.sum() > 2 and np.std(orig_cap50_label[vm50]) > 0 and np.std(new_cap50_label[vm50]) > 0)
            else 0.0
        )
        meta["cap_risk_50t_corr_real_vs_perm"] = round(cap50_corr, 5)
    return out, meta


class PureCivFormerValueCritic(nn.Module):
    """Calibrated Win-Value + 20T Cap-Risk Critic over `PureCivFormer.encode_world`."""

    def __init__(
        self,
        encoder: PureCivFormer,
        *,
        hidden_dim: int = 256,
        dropout: float = 0.10,
        unfreeze_top_blocks: int = 0,
        use_cap_risk_50t: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        # Freeze entire encoder by default; optionally unfreeze top k world blocks + PMA + mem_gru
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        n_blocks = len(self.encoder.world_blocks)
        k = max(0, min(int(unfreeze_top_blocks), n_blocks))
        if k > 0:
            for blk in self.encoder.world_blocks[n_blocks - k :]:
                for p in blk.parameters():
                    p.requires_grad_(True)
            for mod in (self.encoder.world_final_norm, self.encoder.world_pma, self.encoder.mem_gru):
                for p in mod.parameters():
                    p.requires_grad_(True)

        d_model = int(encoder.d_model)
        d_mem = int(encoder.d_mem)
        # [H_EMP (d_model) || pma_summary (d_model) || mem_next (d_mem) || plan_probs (10) || turn_norm (1) || diff_norm (1)]
        in_dim = 2 * d_model + d_mem + 12
        self.in_norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.win_head = nn.Linear(hidden_dim, 1)
        self.cap_risk_head = nn.Linear(hidden_dim, 1)
        self.cap_risk_50t_head = nn.Linear(hidden_dim, 1) if use_cap_risk_50t else None
        self._use_cap_risk_50t = bool(use_cap_risk_50t)
        self._unfreeze_top_blocks = k

    def _encode_hidden(
        self,
        world_feat: torch.Tensor,
        world_type: torch.Tensor,
        world_mask: torch.Tensor,
        world_hex_qr: torch.Tensor,
        world_rel: torch.Tensor,
        mem_prev: torch.Tensor,
        turn: torch.Tensor,
        diff_id: torch.Tensor,
        map_w: int = 0,
    ) -> torch.Tensor:
        if self._unfreeze_top_blocks == 0:
            with torch.no_grad():
                H_world, mem_next, plan_probs = self.encoder.encode_world(
                    world_feat,
                    world_type=world_type,
                    world_mask=world_mask,
                    world_hex_qr=world_hex_qr,
                    world_rel=world_rel,
                    mem_prev=mem_prev,
                    map_w=map_w,
                )
                pma = self.encoder._last_pma_summary
        else:
            H_world, mem_next, plan_probs = self.encoder.encode_world(
                world_feat,
                world_type=world_type,
                world_mask=world_mask,
                world_hex_qr=world_hex_qr,
                world_rel=world_rel,
                mem_prev=mem_prev,
                map_w=map_w,
            )
            pma = self.encoder._last_pma_summary

        h_emp = H_world[:, WORLD_SLOT_EMP, :].float()
        pma_f = pma.float()
        mem_f = mem_next.float()
        plan_f = plan_probs.float()
        turn_f = (turn.float() / 330.0).unsqueeze(-1)
        diff_f = (diff_id.float() / 7.0).unsqueeze(-1)
        feat = torch.cat([h_emp, pma_f, mem_f, plan_f, turn_f, diff_f], dim=-1)
        h = F.silu(self.norm1(self.fc1(self.in_norm(feat))))
        h = h + self.drop(F.silu(self.norm2(self.fc2(h))))
        return h

    def forward(
        self,
        world_feat: torch.Tensor,
        world_type: torch.Tensor,
        world_mask: torch.Tensor,
        world_hex_qr: torch.Tensor,
        world_rel: torch.Tensor,
        mem_prev: torch.Tensor,
        turn: torch.Tensor,
        diff_id: torch.Tensor,
        map_w: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self._encode_hidden(world_feat, world_type, world_mask, world_hex_qr, world_rel, mem_prev, turn, diff_id, map_w=map_w)
        win_logit = self.win_head(h).squeeze(-1)
        cap_logit = self.cap_risk_head(h).squeeze(-1)
        return win_logit, cap_logit

    def forward_all(
        self,
        world_feat: torch.Tensor,
        world_type: torch.Tensor,
        world_mask: torch.Tensor,
        world_hex_qr: torch.Tensor,
        world_rel: torch.Tensor,
        mem_prev: torch.Tensor,
        turn: torch.Tensor,
        diff_id: torch.Tensor,
        map_w: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        h = self._encode_hidden(world_feat, world_type, world_mask, world_hex_qr, world_rel, mem_prev, turn, diff_id, map_w=map_w)
        win_logit = self.win_head(h).squeeze(-1)
        cap20_logit = self.cap_risk_head(h).squeeze(-1)
        cap50_logit = self.cap_risk_50t_head(h).squeeze(-1) if self.cap_risk_50t_head is not None else None
        return win_logit, cap20_logit, cap50_logit


def compute_pairwise_and_bce_loss(
    win_logits: torch.Tensor,
    cap_logits: torch.Tensor,
    y_win: torch.Tensor,
    cap_label: torch.Tensor,
    cap_valid: torch.Tensor,
    cf_group_id: torch.Tensor,
    turn: torch.Tensor,
    *,
    pairwise_weight: float = 1.0,
    bce_weight: float = 1.0,
    cap_risk_weight: float = 0.5,
    cap50_logits: Optional[torch.Tensor] = None,
    cap50_label: Optional[torch.Tensor] = None,
    cap50_valid: Optional[torch.Tensor] = None,
    cap_risk_50t_weight: float = 0.0,
    turn_bucket_width: int = 5,
    turn_weight_mode: str = "late_heavy",
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Combined calibrated BCE + turn-matched within-opening pairwise Bradley-Terry loss (+ optional 50T cap risk)."""
    if turn_weight_mode not in ("late_heavy", "early_mid"):
        raise ValueError(f"Unsupported turn_weight_mode={turn_weight_mode!r}; expected 'late_heavy' or 'early_mid'")
    win_f = win_logits.float()
    y_f = y_win.float()
    if turn_weight_mode == "early_mid":
        tf = turn.float()
        # Focus gradient on causal turning-point window T50..T150 (1.35x) instead of late decided games T200+ (0.70x)
        t_w_row = torch.where(
            tf < 50.0,
            torch.full_like(tf, 1.0),
            torch.where(
                tf <= 150.0,
                torch.full_like(tf, 1.35),
                torch.clamp(1.35 - 0.65 * (tf - 150.0) / 180.0, min=0.70, max=1.35),
            ),
        )
        bce_rows = F.binary_cross_entropy_with_logits(win_f, y_f, reduction="none")
        bce_loss = (bce_rows * t_w_row).sum() / t_w_row.sum().clamp(min=1e-6)
    else:
        t_w_row = torch.clamp(turn.float() / 100.0, min=0.25, max=1.5)
        bce_loss = F.binary_cross_entropy_with_logits(win_f, y_f)

    # Cap-risk 20T BCE on valid rows (fail closed if -1.0 sentinel leaks into valid rows)
    cap_v = cap_valid.bool()
    if bool(cap_v.any()):
        cap_targets = cap_label.float()[cap_v]
        if bool(((cap_targets < 0.0) | (cap_targets > 1.0)).any()):
            raise ValueError("Invalid cap_risk_20t_label outside [0, 1] on cap_risk_20t_valid==True rows")
        cap_loss = F.binary_cross_entropy_with_logits(cap_logits.float()[cap_v], cap_targets)
    else:
        cap_loss = win_f.sum() * 0.0

    # Optional Cap-risk 50T BCE aligned with -50T turning-point horizon
    if cap_risk_50t_weight > 0.0 and cap50_logits is not None and cap50_label is not None and cap50_valid is not None:
        cap50_v = cap50_valid.bool()
        if bool(cap50_v.any()):
            cap50_targets = cap50_label.float()[cap50_v]
            if bool(((cap50_targets < 0.0) | (cap50_targets > 1.0)).any()):
                raise ValueError("Invalid cap_risk_50t_label outside [0, 1] on cap_risk_50t_valid==True rows")
            cap50_loss = F.binary_cross_entropy_with_logits(cap50_logits.float()[cap50_v], cap50_targets)
        else:
            cap50_loss = win_f.sum() * 0.0
    else:
        cap50_loss = win_f.sum() * 0.0

    # Within-opening turn-bucket-matched pairwise Bradley-Terry ranking loss:
    # Pair every (i, j) in batch sharing cf_group_id and turn//W where y_win[i] > y_win[j].
    t_bkt = torch.div(turn.long(), max(1, int(turn_bucket_width)), rounding_mode="floor")
    same_grp = cf_group_id.unsqueeze(1) == cf_group_id.unsqueeze(0)
    same_bkt = t_bkt.unsqueeze(1) == t_bkt.unsqueeze(0)
    pos_pair = same_grp & same_bkt & (y_f.unsqueeze(1) > y_f.unsqueeze(0) + 0.5)
    n_pairs = int(pos_pair.sum().item())
    if n_pairs > 0:
        diff_logits = win_f.unsqueeze(1) - win_f.unsqueeze(0)
        w_pair = 0.5 * (t_w_row.unsqueeze(1) + t_w_row.unsqueeze(0))
        pair_losses = F.softplus(-diff_logits[pos_pair]) * w_pair[pos_pair]
        pw_loss = pair_losses.sum() / w_pair[pos_pair].sum().clamp(min=1e-6)
    else:
        pw_loss = win_f.sum() * 0.0

    total = (
        float(bce_weight) * bce_loss
        + float(pairwise_weight) * pw_loss
        + float(cap_risk_weight) * cap_loss
        + float(cap_risk_50t_weight) * cap50_loss
    )
    stats = {
        "loss": float(total.item()),
        "bce_loss": float(bce_loss.item()),
        "pw_loss": float(pw_loss.item()),
        "cap_loss": float(cap_loss.item()),
        "cap50_loss": float(cap50_loss.item()),
        "n_pairs": float(n_pairs),
    }
    return total, stats


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> Optional[float]:
    """Exact tie-aware Mann-Whitney AUROC, or None if single class."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64) > 0.5
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    sum_pos_ranks = float(ranks[y].sum())
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def compute_within_opening_ranking_metrics(
    scores: np.ndarray,
    outcomes: np.ndarray,
    cf_group_id: np.ndarray,
    episode_id: np.ndarray,
    turn: np.ndarray,
    *,
    turn_min: int,
    turn_max: int,
) -> Dict[str, Any]:
    """Evaluate tie-aware within-opening pairwise win ranking accuracy on `[turn_min, turn_max]`.

    For each `cf_group_id`, averages each episode's predicted score over `[turn_min, turn_max]`
    (so every mixed opening has equal weight and is not dominated by long-running games),
    then checks whether winning replicas outrank losing replicas from the EXACT SAME opening.
    """
    mask = (turn >= turn_min) & (turn <= turn_max)
    if not np.any(mask):
        return {
            "n_rows": 0, "n_mixed_openings": 0, "n_pairs": 0,
            "within_opening_acc": None, "pooled_auroc": None, "brier": None,
        }
    s_m = np.asarray(scores[mask], dtype=np.float64)
    y_m = (np.asarray(outcomes[mask], dtype=np.int8) > 0).astype(np.float64)
    g_m = np.asarray(cf_group_id[mask], dtype=np.int64)
    e_m = np.asarray(episode_id[mask], dtype=np.int64)

    probs = 1.0 / (1.0 + np.exp(-np.clip(s_m, -30.0, 30.0)))
    pooled_auroc = compute_auroc(s_m, y_m)
    brier = float(np.mean((probs - y_m) ** 2))

    # Aggregate mean predicted score per (group, episode) inside the phase window
    grp_eps: Dict[int, Dict[int, List[float]]] = {}
    ep_win: Dict[int, int] = {}
    for g, e, sc, yv in zip(g_m.tolist(), e_m.tolist(), s_m.tolist(), y_m.tolist()):
        grp_eps.setdefault(g, {}).setdefault(e, []).append(sc)
        ep_win[e] = int(yv > 0.5)

    n_mixed = 0
    total_pairs = 0
    correct_pairs = 0.0
    opening_accs: List[float] = []
    for g, eps_map in grp_eps.items():
        winners = [float(np.mean(vs)) for e, vs in eps_map.items() if ep_win[e] == 1]
        losers = [float(np.mean(vs)) for e, vs in eps_map.items() if ep_win[e] == 0]
        if not winners or not losers:
            continue
        n_mixed += 1
        o_corr = 0.0
        o_tot = 0
        for ws in winners:
            for ls in losers:
                o_tot += 1
                if ws > ls + 1e-9:
                    o_corr += 1.0
                elif abs(ws - ls) <= 1e-9:
                    o_corr += 0.5
        total_pairs += o_tot
        correct_pairs += o_corr
        opening_accs.append(o_corr / o_tot)

    return {
        "n_rows": int(mask.sum()),
        "n_mixed_openings": n_mixed,
        "n_pairs": total_pairs,
        "within_opening_acc": round(float(np.mean(opening_accs)), 4) if opening_accs else None,
        "within_opening_pair_acc": round(float(correct_pairs / total_pairs), 4) if total_pairs > 0 else None,
        "pooled_auroc": round(float(pooled_auroc), 4) if pooled_auroc is not None else None,
        "brier": round(brier, 4),
    }


def _iter_group_batched_indices(
    cf_group_id: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
    *,
    shuffle: bool = True,
) -> Iterable[np.ndarray]:
    """Yield minibatch index arrays keeping all rows of each `cf_group_id` together so pairwise loss sees full openings."""
    order = np.argsort(cf_group_id, kind="mergesort")
    sorted_g = cf_group_id[order]
    _, starts, counts = np.unique(sorted_g, return_index=True, return_counts=True)
    groups = [order[st : st + cnt] for st, cnt in zip(starts.tolist(), counts.tolist())]
    if shuffle:
        perm = rng.permutation(len(groups))
        groups = [groups[int(i)] for i in perm]
    cur: List[np.ndarray] = []
    cur_len = 0
    for g in groups:
        if cur and cur_len + len(g) > batch_size:
            yield np.concatenate(cur, axis=0)
            cur = []
            cur_len = 0
        cur.append(g)
        cur_len += len(g)
    if cur:
        yield np.concatenate(cur, axis=0)


def _predict_all(
    model: PureCivFormerValueCritic,
    data: Mapping[str, np.ndarray],
    *,
    device: torch.device,
    batch_size: int = 256,
    use_bf16: bool = True,
    return_cap50: bool = False,
) -> Tuple[Any, ...]:
    model.eval()
    n = int(data["turn"].shape[0])
    l_max = int(data["world_feat"].shape[1])
    win_preds = np.zeros(n, dtype=np.float32)
    cap_preds = np.zeros(n, dtype=np.float32)
    cap50_preds = np.zeros(n, dtype=np.float32) if (return_cap50 and getattr(model, "_use_cap_risk_50t", False)) else None
    with torch.no_grad():
        for st in range(0, n, batch_size):
            ed = min(n, st + batch_size)
            idx = slice(st, ed)
            l_eff = int(np.max(data["world_len"][idx])) if "world_len" in data else l_max
            l_eff = max(1, min(l_max, l_eff))
            wf = torch.from_numpy(data["world_feat"][idx, :l_eff]).to(device=device, dtype=torch.float32)
            wt = torch.from_numpy(data["world_type"][idx, :l_eff]).to(device=device, dtype=torch.long)
            wm = torch.from_numpy(data["world_mask"][idx, :l_eff]).to(device=device, dtype=torch.bool)
            wqr = torch.from_numpy(data["world_hex_qr"][idx, :l_eff]).to(device=device, dtype=torch.long)
            wrel = _unpack_rel_2bit_varlen(
                torch.from_numpy(np.asarray(data["world_rel_packed"][idx], dtype=np.uint8)).to(device=device),
                l_max,
            )[:, :l_eff, :l_eff]
            mp = torch.from_numpy(data["mem_prev"][idx]).to(device=device, dtype=torch.float32)
            tr = torch.from_numpy(data["turn"][idx]).to(device=device, dtype=torch.long)
            df = torch.from_numpy(data["diff_id"][idx]).to(device=device, dtype=torch.long)
            mw = int(data["map_w"][st]) if "map_w" in data else 0
            with _autocast_ctx(device, use_bf16):
                if cap50_preds is not None:
                    wl, cl, c50l = model.forward_all(wf, wt, wm, wqr, wrel, mp, tr, df, map_w=mw)
                else:
                    wl, cl = model(wf, wt, wm, wqr, wrel, mp, tr, df, map_w=mw)
                    c50l = None
            win_preds[st:ed] = wl.float().cpu().numpy()
            cap_preds[st:ed] = cl.float().cpu().numpy()
            if cap50_preds is not None and c50l is not None:
                cap50_preds[st:ed] = c50l.float().cpu().numpy()
    if return_cap50:
        return win_preds, cap_preds, cap50_preds
    return win_preds, cap_preds


def evaluate_predictions(
    win_logits: np.ndarray,
    cap_logits: np.ndarray,
    data: Mapping[str, np.ndarray],
    cap50_logits: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    outcomes = np.asarray(data["official_outcome"], dtype=np.int8)
    groups = _opening_ids(data)
    eps = np.asarray(data["episode_id"], dtype=np.int64)
    turns = np.asarray(data["turn"], dtype=np.int32)

    phases = {
        "t30_59": (30, 59),
        "t60_99": (60, 99),
        "t100_149": (100, 149),
        "t150_199": (150, 199),
        "t100_199": (100, 199),
        "t200_330": (200, 330),
        "t50_snap": (48, 52),
        "t100_snap": (98, 102),
        "t150_snap": (148, 152),
        "t200_snap": (198, 202),
    }
    by_phase = {
        name: compute_within_opening_ranking_metrics(
            win_logits, outcomes, groups, eps, turns, turn_min=lo, turn_max=hi
        )
        for name, (lo, hi) in phases.items()
    }
    cap_v = np.asarray(data["cap_risk_20t_valid"], dtype=bool)
    cap_y = np.asarray(data["cap_risk_20t_label"], dtype=np.float32)
    cap_auroc = compute_auroc(cap_logits[cap_v], cap_y[cap_v]) if np.any(cap_v) else None
    cap_probs = 1.0 / (1.0 + np.exp(-np.clip(cap_logits[cap_v], -30.0, 30.0))) if np.any(cap_v) else np.zeros(0)
    cap_brier = float(np.mean((cap_probs - cap_y[cap_v]) ** 2)) if np.any(cap_v) else None
    out: Dict[str, Any] = {
        "by_phase": by_phase,
        "cap_risk_20t_n_valid": int(cap_v.sum()),
        "cap_risk_20t_pos_rate": round(float(cap_y[cap_v].mean()), 4) if np.any(cap_v) else None,
        "cap_risk_20t_auroc": round(float(cap_auroc), 4) if cap_auroc is not None else None,
        "cap_risk_20t_brier": round(cap_brier, 4) if cap_brier is not None else None,
    }
    if cap50_logits is not None and "cap_risk_50t_valid" in data and "cap_risk_50t_label" in data:
        c50_v = np.asarray(data["cap_risk_50t_valid"], dtype=bool)
        c50_y = np.asarray(data["cap_risk_50t_label"], dtype=np.float32)
        c50_auroc = compute_auroc(cap50_logits[c50_v], c50_y[c50_v]) if np.any(c50_v) else None
        c50_probs = 1.0 / (1.0 + np.exp(-np.clip(cap50_logits[c50_v], -30.0, 30.0))) if np.any(c50_v) else np.zeros(0)
        c50_brier = float(np.mean((c50_probs - c50_y[c50_v]) ** 2)) if np.any(c50_v) else None
        out["cap_risk_50t_n_valid"] = int(c50_v.sum())
        out["cap_risk_50t_pos_rate"] = round(float(c50_y[c50_v].mean()), 4) if np.any(c50_v) else None
        out["cap_risk_50t_auroc"] = round(float(c50_auroc), 4) if c50_auroc is not None else None
        out["cap_risk_50t_brier"] = round(c50_brier, 4) if c50_brier is not None else None
    return out


def evaluate_critic_go_gate(real_eval: Mapping[str, Any], perm_eval: Mapping[str, Any]) -> Dict[str, Any]:
    """Hard Go/No-Go gate required before spending CPU rollout budget on ISMCTS."""
    r100 = real_eval["by_phase"]["t100_199"]
    p100 = perm_eval["by_phase"]["t100_199"]
    n_mixed = int(r100.get("n_mixed_openings") or 0)
    r_within = r100.get("within_opening_acc")
    p_within = p100.get("within_opening_acc")
    r_auroc = r100.get("pooled_auroc")
    delta_within = (float(r_within) - float(p_within)) if (r_within is not None and p_within is not None) else None
    passed = bool(
        n_mixed >= 20
        and r_within is not None and float(r_within) >= 0.65
        and r_auroc is not None and float(r_auroc) >= 0.70
        and delta_within is not None and float(delta_within) >= 0.08
    )
    gate: Dict[str, Any] = {
        "pass_critic_search_gate": passed,
        "n_mixed_val_openings": n_mixed,
        "real_within_acc_t100_199": r_within,
        "perm_within_acc_t100_199": p_within,
        "delta_within_acc_t100_199": round(delta_within, 4) if delta_within is not None else None,
        "real_pooled_auroc_t100_199": r_auroc,
        "real_cap_risk_20t_auroc": real_eval.get("cap_risk_20t_auroc"),
        "perm_cap_risk_20t_auroc": perm_eval.get("cap_risk_20t_auroc"),
    }
    if real_eval.get("cap_risk_50t_auroc") is not None:
        gate["real_cap_risk_50t_auroc"] = real_eval.get("cap_risk_50t_auroc")
        gate["perm_cap_risk_50t_auroc"] = perm_eval.get("cap_risk_50t_auroc")
    return gate


def _critic_val_selection_score(ev: Mapping[str, Any]) -> float:
    """Composite validation selection score used for best-epoch checkpointing.

    Prioritizes mid-game within-opening ranking (`t100_199`), early-mid ranking (`t60_99`),
    and capital-risk AUROC (`cap_risk_20t_auroc`, plus `cap_risk_50t_auroc` when enabled),
    with a tiny `pooled_auroc` tie-breaker.
    Prevents late-epoch overfitting when unfreezing top transformer blocks (observed on pred_0177 u2 ep4-5).
    """
    by_p = ev.get("by_phase") or {}
    r100 = by_p.get("t100_199") or {}
    r60 = by_p.get("t60_99") or {}
    w100 = float(r100.get("within_opening_acc") or 0.0)
    w60 = float(r60.get("within_opening_acc") or 0.0)
    cap_auc = float(ev.get("cap_risk_20t_auroc") or 0.0)
    p_auc = float(r100.get("pooled_auroc") or 0.0)
    if ev.get("cap_risk_50t_auroc") is not None:
        cap50_auc = float(ev.get("cap_risk_50t_auroc") or 0.0)
        return 0.65 * w100 + 0.15 * w60 + 0.10 * cap_auc + 0.10 * cap50_auc + 1e-4 * p_auc
    return 0.70 * w100 + 0.15 * w60 + 0.15 * cap_auc + 1e-4 * p_auc


def train_one_arm(
    *,
    base_checkpoint: Path,
    train_data: Mapping[str, np.ndarray],
    val_data: Mapping[str, np.ndarray],
    out_pt: Path,
    device: torch.device,
    epochs: int = 4,
    batch_size: int = 512,
    lr: float = 3e-4,
    encoder_lr: float = 3e-5,
    weight_decay: float = 1e-2,
    unfreeze_top_blocks: int = 2,
    pairwise_weight: float = 1.0,
    bce_weight: float = 1.0,
    cap_risk_weight: float = 0.5,
    cap_risk_50t_weight: float = 0.0,
    turn_weight_mode: str = "late_heavy",
    seed: int = 42,
    use_bf16: bool = True,
    save_best_epoch: bool = True,
    select_epoch: Optional[int] = None,
) -> Dict[str, Any]:
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    encoder = load_cvfc_binary(str(base_checkpoint))
    use_cap50 = bool(float(cap_risk_50t_weight) > 0.0 and "cap_risk_50t_label" in train_data and "cap_risk_50t_valid" in train_data)
    critic = PureCivFormerValueCritic(
        encoder, unfreeze_top_blocks=unfreeze_top_blocks, use_cap_risk_50t=use_cap50
    ).to(device)

    enc_params = [p for n, p in critic.named_parameters() if p.requires_grad and n.startswith("encoder.")]
    head_params = [p for n, p in critic.named_parameters() if p.requires_grad and not n.startswith("encoder.")]
    param_groups = [{"params": head_params, "lr": float(lr)}]
    if enc_params:
        param_groups.append({"params": enc_params, "lr": float(encoder_lr)})
    opt = torch.optim.AdamW(param_groups, weight_decay=float(weight_decay))

    history: List[Dict[str, Any]] = []
    best_score: float = -1e9
    best_epoch: int = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_eval: Optional[Dict[str, Any]] = None
    t0 = time.time()
    train_openings = _opening_ids(train_data)
    l_max = int(train_data["world_feat"].shape[1])
    for ep in range(1, int(epochs) + 1):
        critic.train()
        sums = {"loss": 0.0, "bce_loss": 0.0, "pw_loss": 0.0, "cap_loss": 0.0, "cap50_loss": 0.0, "n_pairs": 0.0}
        steps = 0
        for idx in _iter_group_batched_indices(train_openings, batch_size=batch_size, rng=rng, shuffle=True):
            l_eff = int(np.max(train_data["world_len"][idx])) if "world_len" in train_data else l_max
            l_eff = max(1, min(l_max, l_eff))
            wf = torch.from_numpy(train_data["world_feat"][idx, :l_eff]).to(device=device, dtype=torch.float32)
            wt = torch.from_numpy(train_data["world_type"][idx, :l_eff]).to(device=device, dtype=torch.long)
            wm = torch.from_numpy(train_data["world_mask"][idx, :l_eff]).to(device=device, dtype=torch.bool)
            wqr = torch.from_numpy(train_data["world_hex_qr"][idx, :l_eff]).to(device=device, dtype=torch.long)
            wrel = _unpack_rel_2bit_varlen(
                torch.from_numpy(np.asarray(train_data["world_rel_packed"][idx], dtype=np.uint8)).to(device=device),
                l_max,
            )[:, :l_eff, :l_eff]
            mp = torch.from_numpy(train_data["mem_prev"][idx]).to(device=device, dtype=torch.float32)
            tr = torch.from_numpy(train_data["turn"][idx]).to(device=device, dtype=torch.long)
            df = torch.from_numpy(train_data["diff_id"][idx]).to(device=device, dtype=torch.long)
            yw = torch.from_numpy((train_data["official_outcome"][idx] > 0).astype(np.float32)).to(device=device)
            cl_y = torch.from_numpy(train_data["cap_risk_20t_label"][idx]).to(device=device, dtype=torch.float32)
            cv_y = torch.from_numpy(train_data["cap_risk_20t_valid"][idx]).to(device=device, dtype=torch.bool)
            c50_y = (
                torch.from_numpy(train_data["cap_risk_50t_label"][idx]).to(device=device, dtype=torch.float32)
                if use_cap50
                else None
            )
            c50_v = (
                torch.from_numpy(train_data["cap_risk_50t_valid"][idx]).to(device=device, dtype=torch.bool)
                if use_cap50
                else None
            )
            grp = torch.from_numpy(train_openings[idx]).to(device=device, dtype=torch.long)
            mw = int(train_data["map_w"][idx[0]]) if "map_w" in train_data else 0

            opt.zero_grad(set_to_none=True)
            with _autocast_ctx(device, use_bf16):
                if use_cap50:
                    wl, cl, c50l = critic.forward_all(wf, wt, wm, wqr, wrel, mp, tr, df, map_w=mw)
                else:
                    wl, cl = critic(wf, wt, wm, wqr, wrel, mp, tr, df, map_w=mw)
                    c50l = None
            loss, st = compute_pairwise_and_bce_loss(
                wl, cl, yw, cl_y, cv_y, grp, tr,
                pairwise_weight=pairwise_weight, bce_weight=bce_weight, cap_risk_weight=cap_risk_weight,
                cap50_logits=c50l, cap50_label=c50_y, cap50_valid=c50_v,
                cap_risk_50t_weight=cap_risk_50t_weight if use_cap50 else 0.0,
                turn_weight_mode=turn_weight_mode,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            opt.step()
            for k in sums:
                sums[k] += st[k]
            steps += 1
        win_v, cap_v, cap50_v = _predict_all(
            critic, val_data, device=device, batch_size=batch_size, use_bf16=use_bf16, return_cap50=True
        )
        ev = evaluate_predictions(win_v, cap_v, val_data, cap50_logits=cap50_v)
        val_sel_score = _critic_val_selection_score(ev)
        is_best = bool(best_state is None or val_sel_score > best_score + 1e-12)
        if save_best_epoch and is_best:
            best_score = float(val_sel_score)
            best_epoch = int(ep)
            best_state = {k: v.detach().cpu().clone() for k, v in critic.state_dict().items()}
            best_eval = ev
        elif (not save_best_epoch) and select_epoch is not None and int(ep) == int(select_epoch):
            best_score = float(val_sel_score)
            best_epoch = int(ep)
            best_state = {k: v.detach().cpu().clone() for k, v in critic.state_dict().items()}
            best_eval = ev
        selected_flag = bool(is_best if save_best_epoch else (int(ep) == int(select_epoch) if select_epoch is not None else ep == int(epochs)))
        ep_row = {
            "epoch": ep,
            "steps": steps,
            "elapsed_s": round(time.time() - t0, 2),
            "train": {k: round(v / max(1, steps), 5) for k, v in sums.items()},
            "val_t100_199": ev["by_phase"]["t100_199"],
            "val_cap_risk_auroc": ev["cap_risk_20t_auroc"],
            "val_cap_risk_50t_auroc": ev.get("cap_risk_50t_auroc"),
            "val_sel_score": round(float(val_sel_score), 6),
            "is_best_epoch": selected_flag,
        }
        history.append(ep_row)
        c50_str = f" cap50_auroc={ep_row['val_cap_risk_50t_auroc']}" if ep_row["val_cap_risk_50t_auroc"] is not None else ""
        print(
            f"[value-critic:{out_pt.stem}] ep={ep}/{epochs} loss={ep_row['train']['loss']:.4f} "
            f"val_within={ep_row['val_t100_199']['within_opening_acc']} "
            f"val_auroc={ep_row['val_t100_199']['pooled_auroc']} "
            f"cap20_auroc={ep_row['val_cap_risk_auroc']}{c50_str} sel={ep_row['val_sel_score']:.4f}"
            f"{' *BEST*' if ep_row['is_best_epoch'] else ''}",
            flush=True,
        )

    out_pt.parent.mkdir(parents=True, exist_ok=True)
    if best_state is not None and best_eval is not None and (save_best_epoch or select_epoch is not None):
        save_state = best_state
        final_eval = best_eval
        selected_epoch = best_epoch
    else:
        save_state = critic.state_dict()
        win_v, cap_v, cap50_v = _predict_all(
            critic, val_data, device=device, batch_size=batch_size, use_bf16=use_bf16, return_cap50=True
        )
        final_eval = evaluate_predictions(win_v, cap_v, val_data, cap50_logits=cap50_v)
        selected_epoch = int(epochs)
    torch.save(
        {
            "base_checkpoint": str(base_checkpoint),
            "unfreeze_top_blocks": int(unfreeze_top_blocks),
            "use_cap_risk_50t": bool(use_cap50),
            "best_epoch": int(selected_epoch),
            "save_best_epoch": bool(save_best_epoch),
            "state_dict": save_state,
        },
        str(out_pt),
    )
    return {
        "history": history,
        "final_eval": final_eval,
        "best_epoch": int(selected_epoch),
        "save_best_epoch": bool(save_best_epoch),
        "checkpoint_pt": str(out_pt),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Calibrated Pairwise Win-Value + 20T Cap-Risk Critic Trainer")
    ap.add_argument("--base-checkpoint", required=True)
    ap.add_argument("--shards-dir", required=True)
    ap.add_argument("--holdout-shards", type=int, default=3)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--encoder-lr", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--unfreeze-top-blocks", type=int, default=2)
    ap.add_argument("--pairwise-weight", type=float, default=1.0)
    ap.add_argument("--bce-weight", type=float, default=1.0)
    ap.add_argument("--cap-risk-weight", type=float, default=0.5)
    ap.add_argument("--cap-risk-50t-weight", type=float, default=0.0)
    ap.add_argument("--turn-weight-mode", default="late_heavy", choices=("late_heavy", "early_mid"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--perm-seed", type=int, default=20261213)
    ap.add_argument("--perm-scope", default="within_difficulty", choices=("within_difficulty", "within_opening"))
    ap.add_argument("--no-save-best-epoch", action="store_false", dest="save_best_epoch", default=True)
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    args = ap.parse_args(argv)

    shard_files = sorted(Path(p) for p in glob.glob(str(Path(args.shards_dir) / "*.npz")))
    if len(shard_files) <= int(args.holdout_shards):
        raise ValueError(f"Need > {args.holdout_shards} shards in {args.shards_dir}, found {len(shard_files)}")
    train_shards = shard_files[: -int(args.holdout_shards)]
    val_shards = shard_files[-int(args.holdout_shards) :]

    print(f"[value-critic] Extracting turn snapshots: {len(train_shards)} train shards, {len(val_shards)} holdout shards...", flush=True)
    train_data = extract_turn_snapshots_from_shards(train_shards)
    val_data = extract_turn_snapshots_from_shards(val_shards)
    assert_disjoint_openings(train_data, val_data)
    perm_train_data, perm_meta = permute_episode_outcomes_within_group(
        train_data, seed=int(args.perm_seed), scope=str(args.perm_scope)
    )
    print(
        f"[value-critic] Snapshots: train={len(train_data['turn'])} val={len(val_data['turn'])} "
        f"perm_meta={perm_meta}",
        flush=True,
    )

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    use_bf16 = device.type == "cuda"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    real_res = train_one_arm(
        base_checkpoint=Path(args.base_checkpoint),
        train_data=train_data,
        val_data=val_data,
        out_pt=out_dir / "critic_real.pt",
        device=device,
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        encoder_lr=float(args.encoder_lr),
        weight_decay=float(args.weight_decay),
        unfreeze_top_blocks=int(args.unfreeze_top_blocks),
        pairwise_weight=float(args.pairwise_weight),
        bce_weight=float(args.bce_weight),
        cap_risk_weight=float(args.cap_risk_weight),
        cap_risk_50t_weight=float(args.cap_risk_50t_weight),
        turn_weight_mode=str(args.turn_weight_mode),
        seed=int(args.seed),
        use_bf16=use_bf16,
        save_best_epoch=bool(args.save_best_epoch),
    )
    # Bug #263 fix: NEVER allow the null control (`critic_perm`) to cherry-pick its best epoch
    # on real validation outcomes; always evaluate it at the exact matched epoch selected by `real_res`.
    perm_res = train_one_arm(
        base_checkpoint=Path(args.base_checkpoint),
        train_data=perm_train_data,
        val_data=val_data,
        out_pt=out_dir / "critic_perm.pt",
        device=device,
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        encoder_lr=float(args.encoder_lr),
        weight_decay=float(args.weight_decay),
        unfreeze_top_blocks=int(args.unfreeze_top_blocks),
        pairwise_weight=float(args.pairwise_weight),
        bce_weight=float(args.bce_weight),
        cap_risk_weight=float(args.cap_risk_weight),
        cap_risk_50t_weight=float(args.cap_risk_50t_weight),
        turn_weight_mode=str(args.turn_weight_mode),
        seed=int(args.seed),
        use_bf16=use_bf16,
        save_best_epoch=False,
        select_epoch=int(real_res["best_epoch"]),
    )
    gate = evaluate_critic_go_gate(real_res["final_eval"], perm_res["final_eval"])
    report = {
        "base_checkpoint": str(args.base_checkpoint),
        "shards_dir": str(args.shards_dir),
        "n_train_shards": len(train_shards),
        "n_val_shards": len(val_shards),
        "n_train_snapshots": int(len(train_data["turn"])),
        "n_val_snapshots": int(len(val_data["turn"])),
        "unfreeze_top_blocks": int(args.unfreeze_top_blocks),
        "turn_weight_mode": str(args.turn_weight_mode),
        "weight_decay": float(args.weight_decay),
        "perm_meta": perm_meta,
        "gate": gate,
        "real": real_res,
        "perm": perm_res,
    }
    (out_dir / "critic_eval.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[value-critic] GATE: {json.dumps(gate)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
