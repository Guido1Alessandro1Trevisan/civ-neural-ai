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
import gc
import json
import math
import resource
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from numpy.lib import format as npfmt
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
    "episode_id",
    "turn",
    "decision_id",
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


def _valid_exit_keep_mask(z: Any) -> np.ndarray:
    cm = np.asarray(z["cand_mask"], dtype=bool)
    chosen = np.asarray(z["chosen_idx"], dtype=np.int64)
    n_rows, k_max = cm.shape
    valid_choice = (chosen >= 0) & (chosen < k_max)
    row_arange = np.arange(n_rows, dtype=np.int64)
    chosen_legal = np.zeros(n_rows, dtype=bool)
    chosen_legal[valid_choice] = cm[row_arange[valid_choice], chosen[valid_choice]]
    return (cm.sum(axis=-1) >= 2) & chosen_legal


def _rss_gb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


_VARLEN_WORLD_PAD_KEYS: Tuple[str, ...] = ("world_feat", "world_type", "world_mask", "world_hex_qr")
_VARLEN_CAND_PAD_KEYS: Tuple[str, ...] = ("cand_feat", "cand_verb", "cand_ptr", "cand_rel_qr", "cand_mask")


def pad_rel_packed_2bit_batch(rel_packed: np.ndarray, l_src: int, l_dst: int) -> np.ndarray:
    """Vectorized repack of `(N, ceil(l_src^2/4))` 2-bit relation matrix to `(N, ceil(l_dst^2/4))` (pad code=3)."""
    p = np.asarray(rel_packed, dtype=np.uint8)
    if l_src == l_dst or p.shape[0] == 0:
        return p
    if l_src <= 0 or l_dst < l_src:
        raise ValueError(f"Invalid varlen relation pad: l_src={l_src}, l_dst={l_dst}")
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
        flat_dst = np.concatenate([flat_dst, np.full((n, pad_rem), 3, dtype=np.uint8)], axis=1)
    flat_dst = flat_dst.reshape(n, n_dst_bytes, 4)
    return (
        (flat_dst[:, :, 0] & 0x03)
        | ((flat_dst[:, :, 1] & 0x03) << 2)
        | ((flat_dst[:, :, 2] & 0x03) << 4)
        | ((flat_dst[:, :, 3] & 0x03) << 6)
    ).astype(np.uint8)


def _read_npz_headers(path: Path) -> Dict[str, Tuple[Tuple[int, ...], np.dtype]]:
    headers: Dict[str, Tuple[Tuple[int, ...], np.dtype]] = {}
    with zipfile.ZipFile(str(path), "r") as zf:
        for name in zf.namelist():
            if not name.endswith(".npy"):
                continue
            with zf.open(name, "r") as fp:
                ver = npfmt.read_magic(fp)
                if ver == (1, 0):
                    shape, _, dtype = npfmt.read_array_header_1_0(fp)
                else:
                    shape, _, dtype = npfmt.read_array_header_2_0(fp)
            headers[name[:-4]] = (tuple(int(x) for x in shape), np.dtype(dtype))
    return headers


def merge_varlen_exit_npz_files(
    src_paths: Sequence[Path],
    out_path: Path,
    *,
    delete_sources: bool = False,
) -> Dict[str, Any]:
    """Stream-merge ExIt `.npz` banks key-by-key into a compressed `.npz` with exact varlen `L`/`K` padding.

    Pads `world_feat`/`world_type`/`world_mask`/`world_hex_qr` (fill `-1` for `world_hex_qr`/`cand_ptr`,
    `0` otherwise) and repacks 2-bit `world_rel_packed` from `L_src` -> `max_L` (fill `0xFF` / code 3),
    holding only a single key in RAM at a time.
    """
    paths = [Path(p) for p in src_paths]
    if not paths:
        raise ValueError("merge_varlen_exit_npz_files requires at least one source path")
    all_hdrs = [_read_npz_headers(p) for p in paths]
    keys = list(all_hdrs[0].keys())
    key_set = set(keys)
    for p, hdr in zip(paths[1:], all_hdrs[1:]):
        if set(hdr.keys()) != key_set:
            raise ValueError(f"Key mismatch in {p}: {set(hdr.keys()) ^ key_set}")

    src_rows = [int(h["chosen_idx"][0][0]) for h in all_hdrs]
    n_total = int(sum(src_rows))
    src_ls = [int(h["world_feat"][0][1]) if "world_feat" in h and len(h["world_feat"][0]) >= 2 else 0 for h in all_hdrs]
    target_l = max(src_ls) if src_ls else 0
    src_ks = [int(h["cand_mask"][0][1]) if "cand_mask" in h and len(h["cand_mask"][0]) >= 2 else 0 for h in all_hdrs]
    target_k = max(src_ks) if src_ks else 0

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    n_win = -1
    with zipfile.ZipFile(str(tmp_path), "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for k in keys:
            out_dtype = np.result_type(*[h[k][1] for h in all_hdrs])
            out_shape = list(all_hdrs[0][k][0])
            out_shape[0] = n_total
            if k in _VARLEN_WORLD_PAD_KEYS and target_l > 0 and len(out_shape) >= 2:
                out_shape[1] = target_l
            elif k in _VARLEN_CAND_PAD_KEYS and target_k > 0 and len(out_shape) >= 2:
                out_shape[1] = target_k
            elif k == "world_rel_packed" and target_l > 0 and len(out_shape) == 2:
                out_shape[1] = (target_l * target_l + 3) // 4

            if k in ("cand_ptr", "world_hex_qr"):
                out_arr = np.full(tuple(out_shape), -1, dtype=out_dtype)
            elif k == "world_rel_packed":
                out_arr = np.full(tuple(out_shape), 0xFF, dtype=out_dtype)
            else:
                out_arr = np.zeros(tuple(out_shape), dtype=out_dtype)

            row_off = 0
            for p, n_s, l_s in zip(paths, src_rows, src_ls):
                if n_s <= 0:
                    continue
                with np.load(str(p), allow_pickle=False) as z:
                    arr = np.asarray(z[k])
                row_end = row_off + n_s
                if k == "world_rel_packed" and target_l > 0 and arr.ndim == 2 and 0 < l_s < target_l:
                    out_arr[row_off:row_end] = pad_rel_packed_2bit_batch(arr, l_s, target_l)
                elif arr.ndim >= 2 and arr.shape[1] < out_arr.shape[1]:
                    out_arr[row_off:row_end, : arr.shape[1]] = arr
                else:
                    out_arr[row_off:row_end] = arr
                del arr
                row_off = row_end

            if k == "official_outcome":
                n_win = int(np.sum(out_arr > 0))
            with zf.open(f"{k}.npy", "w", force_zip64=True) as entry:
                npfmt.write_array(entry, out_arr, allow_pickle=False)
            del out_arr
            gc.collect()

    tmp_path.replace(out_path)
    if delete_sources:
        for p in paths:
            p.unlink(missing_ok=True)
    return {
        "rows": n_total,
        "win_rows": n_win,
        "target_l": target_l,
        "target_k": target_k,
        "size_mb": round(out_path.stat().st_size / (1024.0 * 1024.0), 2),
    }


def load_exit_npz(path: Path) -> Dict[str, np.ndarray]:
    """Load non-singleton (`cand_mask.sum(-1) >= 2`) valid rows from an ExIt `.npz` file."""
    with np.load(str(path), allow_pickle=False) as z:
        missing = [k for k in REQUIRED_EXIT_KEYS if k not in z.files]
        if missing:
            raise ValueError(f"{path} missing required keys: {missing}")
        keep = _valid_exit_keep_mask(z)
        all_keep = bool(np.all(keep))
        idx = np.flatnonzero(keep) if not all_keep else None
        out: Dict[str, np.ndarray] = {}
        keys = list(REQUIRED_EXIT_KEYS) + [k for k in OPTIONAL_EXIT_KEYS if k in z.files]
        for k in keys:
            arr = np.asarray(z[k])
            out[k] = arr if idx is None else arr[idx]
            del arr
        return out


def peek_exit_opening_keys(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Read only `source_seed` and `diff_id` for valid non-singleton rows (low-RAM split setup)."""
    with np.load(str(path), allow_pickle=False) as z:
        missing = [k for k in REQUIRED_EXIT_KEYS if k not in z.files]
        if missing:
            raise ValueError(f"{path} missing required keys: {missing}")
        keep = _valid_exit_keep_mask(z)
        ss = np.asarray(z["source_seed"])[keep]
        dd = np.asarray(z["diff_id"])[keep]
        return ss, dd


def load_and_split_exit_npz(
    path: Path,
    train_seeds: np.ndarray,
    val_seeds: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Stream-load valid rows from an ExIt `.npz` directly into `(train, val)` dicts key-by-key.

    Avoids holding a full `raw_*` copy alongside `(tr_*, va_*)` copies (~2x peak RAM reduction).
    """
    with np.load(str(path), allow_pickle=False) as z:
        missing = [k for k in REQUIRED_EXIT_KEYS if k not in z.files]
        if missing:
            raise ValueError(f"{path} missing required keys: {missing}")
        keep = _valid_exit_keep_mask(z)
        ss = np.asarray(z["source_seed"])
        tr_idx = np.flatnonzero(keep & np.isin(ss, train_seeds))
        va_idx = np.flatnonzero(keep & np.isin(ss, val_seeds))
        del ss, keep
        tr_out: Dict[str, np.ndarray] = {}
        va_out: Dict[str, np.ndarray] = {}
        keys = list(REQUIRED_EXIT_KEYS) + [k for k in OPTIONAL_EXIT_KEYS if k in z.files]
        for k in keys:
            arr = np.asarray(z[k])
            tr_out[k] = arr[tr_idx]
            va_out[k] = arr[va_idx]
            del arr
    gc.collect()
    return tr_out, va_out


def slice_batch(data: Mapping[str, np.ndarray], idx: np.ndarray) -> Dict[str, np.ndarray]:
    return {k: v[idx] for k, v in data.items()}


def pop_slice_batch(data: Dict[str, np.ndarray], idx: np.ndarray) -> Dict[str, np.ndarray]:
    """Destructively slice `data` key-by-key to avoid 2x peak RAM duplication on large banks."""
    if not data:
        return {}
    n_cur = len(data["sub_id"])
    if len(idx) == n_cur and (n_cur == 0 or np.array_equal(idx, np.arange(n_cur, dtype=idx.dtype))):
        return data
    out: Dict[str, np.ndarray] = {}
    for k in list(data.keys()):
        arr = data.pop(k)
        out[k] = arr[idx]
        del arr
    gc.collect()
    return out


def concat_batches(parts: Sequence[Mapping[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    non_empty = [p for p in parts if p and len(p["sub_id"]) > 0]
    if not non_empty:
        return {}
    keys = [k for k in non_empty[0].keys() if all(k in p for p in non_empty)]
    return {k: np.concatenate([p[k] for p in non_empty], axis=0) for k in keys}


def pop_concat_batches(parts: Sequence[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """Destructively concatenate batch dicts key-by-key so peak RAM adds only 1 array at a time."""
    non_empty = [p for p in parts if p and len(p["sub_id"]) > 0]
    if not non_empty:
        return {}
    keys = [k for k in list(non_empty[0].keys()) if all(k in p for p in non_empty)]
    out: Dict[str, np.ndarray] = {}
    for k in keys:
        arrs = [p.pop(k) for p in non_empty]
        out[k] = np.concatenate(arrs, axis=0)
        del arrs
    for p in non_empty:
        p.clear()
    gc.collect()
    return out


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


def _build_episode_turn_slots(
    data: Mapping[str, np.ndarray],
) -> List[Dict[str, Any]]:
    """Group sequential decision rows into exact C++ Bug-#21 turn slots per episode.

    In `CivFullControlNet.h::EncodeWorld`, turn `T`'s first scored decision (`commit_row`)
    consumes `M_{T-1}` and commits `M_T = GRU(world(commit_row), M_{T-1})` for subsequent
    re-encoded decisions of turn `T` (`post_rows`). Rows in turn `T` whose recorded
    `mem_prev` matches `commit_row` (`pre_rows`, including `commit_row`) consume `M_{T-1}`.
    """
    n = len(data["sub_id"])
    if n == 0:
        return []
    if "episode_id" in data:
        ep_ids = np.asarray(data["episode_id"], dtype=np.int64)
    else:
        ep_ids = np.asarray(data["cf_group_id"], dtype=np.int64)
    turns = np.asarray(data["turn"], dtype=np.int64) if "turn" in data else np.arange(n, dtype=np.int64)
    dec_ids = np.asarray(data["decision_id"], dtype=np.int64) if "decision_id" in data else np.arange(n, dtype=np.int64)
    mem_prev = np.asarray(data["mem_prev"], dtype=np.float32)
    gids = np.asarray(data["cf_group_id"], dtype=np.int64)

    # Sort once by (episode_id, turn, decision_id) preserving original row indices
    order = np.lexsort((dec_ids, turns, ep_ids))
    ep_s = ep_ids[order]
    turn_s = turns[order]

    episodes: List[Dict[str, Any]] = []
    # Find episode boundaries
    ep_starts = np.concatenate([[0], np.flatnonzero(ep_s[1:] != ep_s[:-1]) + 1, [n]])
    for i in range(len(ep_starts) - 1):
        s0, s1 = int(ep_starts[i]), int(ep_starts[i + 1])
        ep_rows = order[s0:s1]
        ep_turns = turn_s[s0:s1]
        t_starts = np.concatenate([[0], np.flatnonzero(ep_turns[1:] != ep_turns[:-1]) + 1, [len(ep_rows)]])
        slots: List[Dict[str, Any]] = []
        for j in range(len(t_starts) - 1):
            ts0, ts1 = int(t_starts[j]), int(t_starts[j + 1])
            t_rows = ep_rows[ts0:ts1]
            commit_row = int(t_rows[0])
            base_m = mem_prev[commit_row]
            if len(t_rows) == 1:
                pre_rows = t_rows
                post_rows = np.empty(0, dtype=np.int64)
            else:
                diffs = np.max(np.abs(mem_prev[t_rows] - base_m[None, :]), axis=-1)
                is_pre = diffs <= 1e-4
                is_pre[0] = True
                pre_rows = t_rows[is_pre]
                post_rows = t_rows[~is_pre]
            slots.append(
                {
                    "turn": int(ep_turns[ts0]),
                    "commit_row": commit_row,
                    "pre_rows": pre_rows,
                    "post_rows": post_rows,
                }
            )
        episodes.append(
            {
                "episode_id": int(ep_s[s0]),
                "cf_group_id": int(gids[ep_rows[0]]),
                "slots": slots,
            }
        )
    return episodes


def build_turn_bptt_windows(
    data: Mapping[str, np.ndarray],
    *,
    bptt_len: int = 8,
    stride: Optional[int] = None,
    is_pos: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Slice episode turn slots into contiguous `<= bptt_len`-turn R2D2 BPTT windows."""
    k = max(1, int(bptt_len))
    st = max(1, k // 2) if stride is None else max(1, int(stride))
    episodes = _build_episode_turn_slots(data)
    windows: List[Dict[str, Any]] = []
    for ep in episodes:
        slots = ep["slots"]
        n_t = len(slots)
        if n_t == 0:
            continue
        pos_flag = bool(is_pos[slots[0]["commit_row"]]) if is_pos is not None else True
        if n_t <= k:
            windows.append(
                {
                    "episode_id": ep["episode_id"],
                    "cf_group_id": ep["cf_group_id"],
                    "is_pos": pos_flag,
                    "slots": slots,
                }
            )
            continue
        starts = list(range(0, n_t - k + 1, st))
        if starts[-1] != n_t - k:
            starts.append(n_t - k)
        for s in starts:
            windows.append(
                {
                    "episode_id": ep["episode_id"],
                    "cf_group_id": ep["cf_group_id"],
                    "is_pos": pos_flag,
                    "slots": slots[s : s + k],
                }
            )
    return windows


def _group_paired_bptt_windows(
    windows: Sequence[Dict[str, Any]],
) -> List[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]:
    """Group `(pos_windows, neg_windows)` by `cf_group_id` for zero-skew paired BPTT sampling."""
    by_g: Dict[int, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = {}
    for w in windows:
        g = int(w["cf_group_id"])
        p_list, n_list = by_g.setdefault(g, ([], []))
        if w["is_pos"]:
            p_list.append(w)
        else:
            n_list.append(w)
    return [(p, n) for g, (p, n) in sorted(by_g.items()) if p and n]


def bptt_sampling_weights(
    pairs: Sequence[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]],
    advantages: np.ndarray,
    dec_per_turn: int,
) -> np.ndarray:
    """Undo window overlap and decision subsampling conditional on drawing a group.

    Each side draws one uniform window. Each turn draws a uniform subset of
    decisions, including the commit row in the lottery. A row can be reached
    through several overlapping windows, so add their probabilities first.
    """
    inclusion = np.zeros(len(advantages), dtype=np.float64)
    for pair in pairs:
        for side in pair:
            for window in side:
                for slot in window["slots"]:
                    pre, post = slot["pre_rows"], slot["post_rows"]
                    n = len(pre) + len(post)
                    prob = min(n, dec_per_turn) / (n * len(side))
                    inclusion[pre] += prob
                    inclusion[post] += prob
    if not np.all((inclusion > 0) & (inclusion <= 1 + 1e-9)):
        raise ValueError("Invalid BPTT row inclusion probability or unpaired trajectory")
    return (advantages / inclusion).astype(np.float32)


def _sample_turn_rows(slot, limit, rng):
    """Uniform sample. All rows through the commit use the incoming memory."""
    pre, post = slot["pre_rows"], slot["post_rows"]
    n = len(pre) + len(post)
    indices = range(n) if n <= limit else rng.choice(n, size=limit, replace=False)
    return [(int(pre[j]), False) if j < len(pre) else (int(post[j - len(pre)]), True)
            for j in indices]


def compute_bptt_window_losses(
    student: PureCivFormer,
    init_model: PureCivFormer,
    data: Mapping[str, np.ndarray],
    adv_w: np.ndarray,
    sub_table_t: torch.Tensor,
    batch_windows: Sequence[Dict[str, Any]],
    *,
    mode: str,
    rng: np.random.Generator,
    dec_per_turn: int = 2,
    n_groups: int = 0,
    clip_eps: float = 0.25,
    device: torch.device,
    use_bf16: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Unroll live turn-level `[MEM]` across `K` turns with autograd and return `(loss_pg, loss_kl, n_rows)`.

    Initializes `mem_s = mem_i = stored mem_prev[commit_row_0]` (R2D2 stored-state burn-in) so
    `KL(P_init || P_student) == 0.0` at `theta == theta_init`, then propagates `mem_next` live
    across all turns in the window WITHOUT detaching inside the BPTT horizon.
    """
    b_win = len(batch_windows)
    if b_win == 0:
        z = torch.tensor(0.0, device=device)
        return z, z, 0
    max_t = max(len(w["slots"]) for w in batch_windows)
    paired = mode.startswith("contrastive_")
    if paired and (n_groups <= 0 or b_win % 2):
        raise ValueError("Expected paired BPTT samples with inclusion-corrected advantages")
    extra_k = max(0, int(dec_per_turn) - 1)

    c0_idx = np.asarray([w["slots"][0]["commit_row"] for w in batch_windows], dtype=np.int64)
    mem_s = torch.from_numpy(data["mem_prev"][c0_idx]).to(device=device, dtype=torch.float32)
    mem_i = mem_s.detach().clone()

    pg_terms: List[torch.Tensor] = []
    kl_terms: List[torch.Tensor] = []
    sw_terms: List[torch.Tensor] = []
    n_scored = 0

    for t in range(max_t):
        active_pos = [wi for wi, w in enumerate(batch_windows) if t < len(w["slots"])]
        if not active_pos:
            break
        active_t = torch.as_tensor(active_pos, device=device, dtype=torch.long)
        c_idx = np.asarray([batch_windows[wi]["slots"][t]["commit_row"] for wi in active_pos], dtype=np.int64)

        cur_mem_s = mem_s.index_select(0, active_t)
        cur_mem_i = mem_i.index_select(0, active_t)

        # 1. Turn-commit decision: consumes M_{t-1} and produces live M_t with autograd!
        s_logits, cm, next_mem_s = de._forward_logits_and_mem_batch(
            student, data, c_idx, device=device, use_bf16=use_bf16, mem_prev_override=cur_mem_s
        )
        with torch.no_grad():
            i_logits, _, next_mem_i = de._forward_logits_and_mem_batch(
                init_model, data, c_idx, device=device, use_bf16=use_bf16, mem_prev_override=cur_mem_i
            )
            i_probs = F.softmax(i_logits.float().masked_fill(~cm, -1e9), dim=-1) * cm.float()

        # Always advance memory, even when a commit is not sampled for loss.
        commits = []
        ex_rows: List[int] = []
        ex_mem_s_list: List[torch.Tensor] = []
        ex_mem_i_list: List[torch.Tensor] = []
        for loc_i, wi in enumerate(active_pos):
            slot = batch_windows[wi]["slots"][t]
            if paired:
                selected = _sample_turn_rows(slot, dec_per_turn, rng)
            else:
                # Preserve the positive-only SFT sampler.
                selected = [(slot["commit_row"], False)]
                for rows, post in ((slot["post_rows"], True), (slot["pre_rows"][1:], False)):
                    take = min(len(rows), extra_k + 1 - len(selected))
                    if take:
                        picks = rows if take == len(rows) else rng.choice(rows, size=take, replace=False)
                        selected.extend((int(r), post) for r in picks)
            for r, post in selected:
                if r == slot["commit_row"]:
                    commits.append(loc_i)
                else:
                    ex_rows.append(r)
                    ex_mem_s_list.append((next_mem_s if post else cur_mem_s)[loc_i])
                    ex_mem_i_list.append((next_mem_i if post else cur_mem_i)[loc_i])

        if commits:
            idx = c_idx[commits]
            pick = torch.as_tensor(commits, device=device, dtype=torch.long)
            chosen_t = torch.as_tensor(data["chosen_idx"][idx], device=device, dtype=torch.long)
            adv_t = torch.as_tensor(adv_w[idx], device=device, dtype=torch.float32)
            sw_terms.append(sub_table_t[torch.as_tensor(data["sub_id"][idx], device=device, dtype=torch.long)])
            pg_terms.append(compute_clipped_contrastive_loss_per_row(
                s_logits[pick], i_logits[pick], chosen_t, cm[pick], adv_t, clip_eps=float(clip_eps)
            ))
            kl_terms.append(de.compute_forward_kl_per_row(s_logits[pick], i_probs[pick], cm[pick]))
            n_scored += len(idx)

        if ex_rows:
            ex_idx = np.asarray(ex_rows, dtype=np.int64)
            ex_ms = torch.stack(ex_mem_s_list, dim=0)
            ex_mi = torch.stack(ex_mem_i_list, dim=0)
            es_logits, ecm = de._forward_logits_batch(
                student, data, ex_idx, device=device, use_bf16=use_bf16, mem_prev_override=ex_ms
            )
            with torch.no_grad():
                ei_logits, _ = de._forward_logits_batch(
                    init_model, data, ex_idx, device=device, use_bf16=use_bf16, mem_prev_override=ex_mi
                )
                ei_probs = F.softmax(ei_logits.float().masked_fill(~ecm, -1e9), dim=-1) * ecm.float()
            e_chosen = torch.from_numpy(data["chosen_idx"][ex_idx]).to(device=device, dtype=torch.long)
            e_adv = torch.from_numpy(adv_w[ex_idx]).to(device=device, dtype=torch.float32)
            e_sw = sub_table_t[torch.from_numpy(data["sub_id"][ex_idx]).to(device=device, dtype=torch.long)]
            pg_terms.append(
                compute_clipped_contrastive_loss_per_row(
                    es_logits, ei_logits, e_chosen, ecm, e_adv, clip_eps=float(clip_eps)
                )
            )
            kl_terms.append(de.compute_forward_kl_per_row(es_logits, ei_probs, ecm))
            sw_terms.append(e_sw)
            n_scored += len(ex_idx)
        # 3. Advance recurrent memory state (preserve autograd graph without in-place mutation)
        if len(active_pos) == b_win:
            mem_s = next_mem_s
            mem_i = next_mem_i
        else:
            new_mem_s = mem_s.clone()
            new_mem_s[active_t] = next_mem_s
            mem_s = new_mem_s
            new_mem_i = mem_i.clone()
            new_mem_i[active_t] = next_mem_i
            mem_i = new_mem_i

    all_pg = torch.cat(pg_terms, dim=0)
    all_kl = torch.cat(kl_terms, dim=0)
    all_sw = torch.cat(sw_terms, dim=0)
    all_sw = all_sw / torch.clamp(all_sw.mean(), min=1e-6)
    # Uniform groups, one window per side. Dividing by the random number
    # of scored decisions instead would reintroduce length-dependent bias.
    if paired:
        loss_pg = all_pg.sum() * (n_groups / ((b_win // 2) * len(adv_w)))
    else:
        loss_pg = (all_pg * all_sw).mean()
    loss_kl = (all_kl * all_sw).mean()
    return loss_pg, loss_kl, int(n_scored)


@torch.no_grad()
def evaluate_exit_holdout_recurrent(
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
    """Evaluate student vs init_model on disjoint held-out openings using LIVE-UNROLLED `[MEM]` per episode."""
    student.eval()
    init_model.eval()

    def _score_dataset_recurrent(ds: Mapping[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(ds["sub_id"])
        dlogp = np.zeros(n, dtype=np.float64)
        kl = np.zeros(n, dtype=np.float64)
        agree = np.zeros(n, dtype=np.float64)
        sub = np.asarray(ds["sub_id"], dtype=np.int64)
        if n == 0:
            return dlogp, kl, agree, sub
        episodes = _build_episode_turn_slots(ds)
        n_ep = len(episodes)
        max_t = max((len(ep["slots"]) for ep in episodes), default=0)
        c0_idx = np.asarray([ep["slots"][0]["commit_row"] for ep in episodes], dtype=np.int64)
        mem_s = torch.from_numpy(ds["mem_prev"][c0_idx]).to(device=device, dtype=torch.float32)
        mem_i = mem_s.clone()

        def _record_scores(rows_idx: np.ndarray, ms_in: torch.Tensor, mi_in: torch.Tensor) -> None:
            for start in range(0, len(rows_idx), batch_size):
                end = min(len(rows_idx), start + batch_size)
                r_sub = rows_idx[start:end]
                s_l, cm = de._forward_logits_batch(
                    student, ds, r_sub, device=device, use_bf16=use_bf16, mem_prev_override=ms_in[start:end]
                )
                i_l, _ = de._forward_logits_batch(
                    init_model, ds, r_sub, device=device, use_bf16=use_bf16, mem_prev_override=mi_in[start:end]
                )
                chosen = torch.from_numpy(ds["chosen_idx"][r_sub]).to(device=device, dtype=torch.long)
                ms_f = s_l.float().masked_fill(~cm, -1e9)
                mi_f = i_l.float().masked_fill(~cm, -1e9)
                lps = F.log_softmax(ms_f, dim=-1)
                lpi = F.log_softmax(mi_f, dim=-1)
                pi = torch.exp(lpi) * cm.float()
                dlogp[r_sub] = (
                    lps.gather(1, chosen.unsqueeze(1)).squeeze(1) - lpi.gather(1, chosen.unsqueeze(1)).squeeze(1)
                ).cpu().numpy()
                kl[r_sub] = torch.sum(pi * (lpi - lps), dim=-1).cpu().numpy()
                agree[r_sub] = (torch.argmax(ms_f, dim=-1) == torch.argmax(mi_f, dim=-1)).float().cpu().numpy()

        for t in range(max_t):
            active = [ei for ei, ep in enumerate(episodes) if t < len(ep["slots"])]
            if not active:
                break
            act_t = torch.as_tensor(active, device=device, dtype=torch.long)
            c_idx = np.asarray([episodes[ei]["slots"][t]["commit_row"] for ei in active], dtype=np.int64)
            cur_ms = mem_s.index_select(0, act_t)
            cur_mi = mem_i.index_select(0, act_t)
            # Chunk commit calls if n_ep > batch_size
            next_ms_parts: List[torch.Tensor] = []
            next_mi_parts: List[torch.Tensor] = []
            for start in range(0, len(c_idx), batch_size):
                end = min(len(c_idx), start + batch_size)
                r_sub = c_idx[start:end]
                s_l, cm, nms = de._forward_logits_and_mem_batch(
                    student, ds, r_sub, device=device, use_bf16=use_bf16, mem_prev_override=cur_ms[start:end]
                )
                i_l, _, nmi = de._forward_logits_and_mem_batch(
                    init_model, ds, r_sub, device=device, use_bf16=use_bf16, mem_prev_override=cur_mi[start:end]
                )
                next_ms_parts.append(nms)
                next_mi_parts.append(nmi)
                chosen = torch.from_numpy(ds["chosen_idx"][r_sub]).to(device=device, dtype=torch.long)
                ms_f = s_l.float().masked_fill(~cm, -1e9)
                mi_f = i_l.float().masked_fill(~cm, -1e9)
                lps = F.log_softmax(ms_f, dim=-1)
                lpi = F.log_softmax(mi_f, dim=-1)
                pi = torch.exp(lpi) * cm.float()
                dlogp[r_sub] = (
                    lps.gather(1, chosen.unsqueeze(1)).squeeze(1) - lpi.gather(1, chosen.unsqueeze(1)).squeeze(1)
                ).cpu().numpy()
                kl[r_sub] = torch.sum(pi * (lpi - lps), dim=-1).cpu().numpy()
                agree[r_sub] = (torch.argmax(ms_f, dim=-1) == torch.argmax(mi_f, dim=-1)).float().cpu().numpy()

            next_ms = torch.cat(next_ms_parts, dim=0)
            next_mi = torch.cat(next_mi_parts, dim=0)

            # Score all remaining pre_rows and post_rows in turn t
            rem_rows: List[int] = []
            rem_ms: List[torch.Tensor] = []
            rem_mi: List[torch.Tensor] = []
            for loc_i, ei in enumerate(active):
                slot = episodes[ei]["slots"][t]
                for r in slot["pre_rows"][1:].tolist():
                    rem_rows.append(int(r))
                    rem_ms.append(cur_ms[loc_i])
                    rem_mi.append(cur_mi[loc_i])
                for r in slot["post_rows"].tolist():
                    rem_rows.append(int(r))
                    rem_ms.append(next_ms[loc_i])
                    rem_mi.append(next_mi[loc_i])
            if rem_rows:
                _record_scores(np.asarray(rem_rows, dtype=np.int64), torch.stack(rem_ms, dim=0), torch.stack(rem_mi, dim=0))

            mem_s[act_t] = next_ms
            mem_i[act_t] = next_mi

        return dlogp, kl, agree, sub

    pos_dlogp, pos_kl, pos_agree, _ = _score_dataset_recurrent(val_pos)
    neg_dlogp, neg_kl, neg_agree, _ = _score_dataset_recurrent(val_neg)
    k1_dlogp, k1_kl, k1_agree, k1_sub = _score_dataset_recurrent(val_k1)

    pos_g = np.asarray(val_pos["cf_group_id"], dtype=np.int64)
    neg_g = np.asarray(val_neg["cf_group_id"], dtype=np.int64)
    pos_ss = np.asarray(val_pos["source_seed"], dtype=np.int64)
    common_g = sorted(set(pos_g.tolist()) & set(neg_g.tolist()))

    group_margins: List[float] = []
    opening_margins_map: Dict[int, List[float]] = {}
    for g in common_g:
        pm = pos_g == g
        nm = neg_g == g
        m_val = float(np.mean(pos_dlogp[pm]) - np.mean(neg_dlogp[nm]))
        op = int(pos_ss[pm][0])
        group_margins.append(m_val)
        opening_margins_map.setdefault(op, []).append(m_val)

    gm_arr = np.asarray(group_margins, dtype=np.float64)
    op_keys = sorted(opening_margins_map.keys())
    op_means = np.asarray([float(np.mean(opening_margins_map[k])) for k in op_keys], dtype=np.float64)

    rng = np.random.default_rng(int(boot_seed))
    boot_lo, boot_hi, p_boot_gt0 = 0.0, 0.0, 1.0
    if len(op_means) >= 2:
        draws = rng.integers(0, len(op_means), size=(int(n_bootstrap), len(op_means)))
        bmeans = np.mean(op_means[draws], axis=1)
        boot_lo = float(np.percentile(bmeans, 2.5))
        boot_hi = float(np.percentile(bmeans, 97.5))
        p_boot_gt0 = float(np.mean(bmeans <= 0.0))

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
        "eval_mode": "live_recurrent_unroll",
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
    bptt_len: int = 1,
    bptt_dec_per_turn: int = 2,
    eval_recurrent: bool = False,
    seed: int = 42,
    device_str: str = "auto",
) -> Dict[str, Any]:
    if mode not in ("contrastive_real", "contrastive_shuffled", "pos_sft_real", "ctrl_k1"):
        raise ValueError(f"Unsupported mode: {mode!r}")
    eff_bptt_len = max(1, int(bptt_len))
    eff_dec_per_turn = max(1, int(bptt_dec_per_turn))

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    device = torch.device(
        "cuda" if (device_str == "auto" and torch.cuda.is_available()) else (device_str if device_str != "auto" else "cpu")
    )
    use_bf16 = device.type == "cuda"

    t0 = time.time()
    pos_ss, pos_dd = peek_exit_opening_keys(pos_npz)
    train_seeds, val_seeds = stratified_opening_split(
        pos_ss,
        pos_dd,
        val_frac=val_frac,
        split_seed=split_seed,
    )
    del pos_ss, pos_dd
    val_seed_set = set(val_seeds.tolist())
    train_seed_set = set(train_seeds.tolist())

    tr_pos, va_pos = load_and_split_exit_npz(pos_npz, train_seeds, val_seeds)
    tr_neg, va_neg = load_and_split_exit_npz(neg_npz, train_seeds, val_seeds)

    # Zero-overlap invariant check
    assert not (set(tr_pos["source_seed"].tolist()) & set(va_pos["source_seed"].tolist()))
    assert not (set(tr_pos["cf_group_id"].tolist()) & set(va_pos["cf_group_id"].tolist()))

    # Build primary training dataset + per-row signed advantage weights (destructively freeing intermediates)
    weight_stats: Dict[str, Any] = {}
    n_tr_pos = len(tr_pos["sub_id"])
    if mode in ("contrastive_real", "contrastive_shuffled"):
        n_tr_neg = len(tr_neg["sub_id"])
        tr_main = pop_concat_batches([tr_pos, tr_neg])
        del tr_pos, tr_neg
        is_pos = np.concatenate(
            [np.ones(n_tr_pos, dtype=bool), np.zeros(n_tr_neg, dtype=bool)],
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
        tr_main = pop_slice_batch(tr_main, keep_nz)
        adv_w = adv_w[keep_nz]
        tr_is_pos: Optional[np.ndarray] = is_pos[keep_nz]
        del is_pos, keep_nz
        gc.collect()
    elif mode == "pos_sft_real":
        tr_neg.clear()
        del tr_neg
        gc.collect()
        tr_main = tr_pos
        del tr_pos
        tr_is_pos = None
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
        tr_pos.clear()
        tr_neg.clear()
        del tr_pos, tr_neg
        gc.collect()
        tr_main = {}
        adv_w = np.empty(0, dtype=np.float32)
        tr_is_pos = None

    tr_k1, va_k1 = load_and_split_exit_npz(k1_npz, train_seeds, val_seeds)
    assert not (set(tr_k1["source_seed"].tolist()) & val_seed_set)

    if mode == "ctrl_k1":
        # Match row scale of pos_sft_real via stratified/uniform cap if k1 is larger
        rng_k1 = np.random.default_rng(int(seed) + 17)
        cap_n = min(len(tr_k1["sub_id"]), max(n_tr_pos, 1))
        pick = np.sort(rng_k1.choice(len(tr_k1["sub_id"]), size=cap_n, replace=False))
        tr_main = slice_batch(tr_k1, pick)
        adv_w = np.ones(len(tr_main["sub_id"]), dtype=np.float32)
        weight_stats = {"n_rows": int(len(adv_w)), "weight_mean": 1.0}

    print(
        f"[exit:{mode}] loaded tr_main={len(tr_main['sub_id']):,} tr_k1={len(tr_k1['sub_id']):,} "
        f"va_pos={len(va_pos['sub_id']):,} va_neg={len(va_neg['sub_id']):,} va_k1={len(va_k1['sub_id']):,} "
        f"peak_rss_gb={_rss_gb():.2f}",
        flush=True,
    )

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

    # Pre-build R2D2 turn-level BPTT windows when bptt_len > 1
    bptt_windows: List[Dict[str, Any]] = []
    bptt_paired_groups: List[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = []
    bptt_windows_per_step = 0
    if eff_bptt_len > 1:
        bptt_windows = build_turn_bptt_windows(
            tr_main,
            bptt_len=eff_bptt_len,
            stride=max(1, eff_bptt_len // 2),
            is_pos=tr_is_pos,
        )
        if mode.startswith("contrastive_"):
            bptt_paired_groups = _group_paired_bptt_windows(bptt_windows)
            if not bptt_paired_groups:
                raise RuntimeError("No paired pos/neg BPTT windows available for contrastive mode")
            adv_w = bptt_sampling_weights(bptt_paired_groups, adv_w, eff_dec_per_turn)
            # Target ~batch_size decisions per step: 2 windows per pair * bptt_len * dec_per_turn
            n_pairs_step = max(1, int(round(float(batch_size) / max(1.0, float(2 * eff_bptt_len * eff_dec_per_turn)))))
            bptt_windows_per_step = 2 * n_pairs_step
        else:
            if not bptt_windows:
                raise RuntimeError("No BPTT windows available")
            bptt_windows_per_step = max(1, int(round(float(batch_size) / max(1.0, float(eff_bptt_len * eff_dec_per_turn)))))

    # PureCivFormer uses LayerNorm (no BatchNorm); keeping eval() disables dropout noise
    # so KL(P_init || P_student) == 0.0 and ratio == 1.0 EXACTLY at theta == theta_init.
    student.eval()
    loss_hist: List[float] = []
    pg_hist: List[float] = []
    kl_hist: List[float] = []
    mem_gru_grad_norms: List[float] = []
    bptt_scored_rows_total = 0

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

        if eff_bptt_len > 1:
            if mode.startswith("contrastive_"):
                n_pairs_step = max(1, bptt_windows_per_step // 2)
                g_picks = rng.integers(0, len(bptt_paired_groups), size=n_pairs_step)
                step_windows: List[Dict[str, Any]] = []
                for gi_pick in g_picks.tolist():
                    p_list, n_list = bptt_paired_groups[gi_pick]
                    step_windows.append(p_list[int(rng.integers(0, len(p_list)))])
                    step_windows.append(n_list[int(rng.integers(0, len(n_list)))])
            else:
                w_picks = rng.integers(0, len(bptt_windows), size=bptt_windows_per_step)
                step_windows = [bptt_windows[int(wi)] for wi in w_picks.tolist()]
            loss_pg, loss_kl_main, n_sc = compute_bptt_window_losses(
                student,
                init_model,
                tr_main,
                adv_w,
                sub_table_t,
                step_windows,
                mode=mode,
                rng=rng,
                dec_per_turn=eff_dec_per_turn,
                n_groups=len(bptt_paired_groups),
                clip_eps=float(clip_eps),
                device=device,
                use_bf16=use_bf16,
            )
            bptt_scored_rows_total += n_sc
        else:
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
        mem_grads = [p.grad.detach().float().reshape(-1) for p in student.mem_gru.parameters() if p.grad is not None]
        if mem_grads:
            mem_gru_grad_norms.append(float(torch.linalg.vector_norm(torch.cat(mem_grads)).item()))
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
    final_val_recurrent: Optional[Dict[str, Any]] = None
    if bool(eval_recurrent) or eff_bptt_len > 1 or scope in ("bridge_mem_u1", "full_trunk"):
        if "episode_id" in va_pos and "turn" in va_pos:
            final_val_recurrent = evaluate_exit_holdout_recurrent(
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

    mean_mem_grad = float(np.mean(mem_gru_grad_norms)) if mem_gru_grad_norms else 0.0
    mem_gru_trainable = any(p.requires_grad for p in student.mem_gru.parameters())
    mem_telemetry: Dict[str, Any] = {
        "bptt_len": int(eff_bptt_len),
        "state_source": "live_turn_unroll_r2d2" if eff_bptt_len > 1 else "stored_mem_prev",
        "mem_gru_trainable": bool(mem_gru_trainable),
    }
    if eff_bptt_len > 1 or mem_gru_trainable:
        mem_telemetry.update(
            {
                "bptt_dec_per_turn": int(eff_dec_per_turn),
                "bptt_windows": int(len(bptt_windows)),
                "bptt_paired_groups": int(len(bptt_paired_groups)),
                "bptt_scored_rows_total": int(bptt_scored_rows_total),
                "mem_gru_grad_norm": round(mean_mem_grad, 6),
            }
        )
    report = {
        "mode": mode,
        "scope": scope,
        "init_checkpoint": str(init_checkpoint),
        "cvfc_path": str(cvfc_path),
        "n_trainable": int(n_train),
        "n_total": int(n_total),
        "memory_telemetry": mem_telemetry,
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
            "bptt_len": int(eff_bptt_len),
            "bptt_dec_per_turn": int(eff_dec_per_turn),
            "eval_recurrent": bool(eval_recurrent),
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
        "final_val_recurrent": final_val_recurrent,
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
    ap.add_argument(
        "--scope",
        choices=["bridge_head", "bridge_head_u1", "bridge_mem_u1", "full_trunk"],
        default="bridge_head_u1",
    )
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
    ap.add_argument(
        "--bptt-len",
        type=int,
        default=1,
        help="Turn-level R2D2 recurrent BPTT unroll horizon (1=independent rows, >=2=live turn-level [MEM] BPTT)",
    )
    ap.add_argument(
        "--bptt-dec-per-turn",
        type=int,
        default=2,
        help="Max scored decisions per turn inside each BPTT window (commit row + up to N-1 post/pre rows)",
    )
    ap.add_argument(
        "--eval-recurrent",
        action="store_true",
        help="Also run live-unrolled episode [MEM] evaluation on disjoint held-out openings",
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
        bptt_len=args.bptt_len,
        bptt_dec_per_turn=args.bptt_dec_per_turn,
        eval_recurrent=args.eval_recurrent,
        seed=args.seed,
        device_str=args.device,
    )
    print(json.dumps(rep["final_val"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
