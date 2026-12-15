#!/usr/bin/env python3
"""Full-Distribution Soft-KL Policy Distillation of a FoW-Certified Multi-Policy Ensemble
into a SINGLE Search-Free `PureCivFormer` (`.cvfc` v1) Student (`scripts/fc_distill_ensemble.py`).

Matches C++ `CIV5_FC_ENSEMBLE_MODE=prob` exactly:
    P_ens(a | s) = (1 / M) * sum_{m=1..M} softmax(logits_m(s))[a]   over valid `cand_mask`.

Minimizes subsystem-balanced forward KL:
    L = sum_a P_ens(a | s) * (log(P_ens(a | s) + eps) - log_softmax(logits_student(s))[a])

Design invariants:
  1. Strict `source_seed` & `cf_group_id` zero-overlap train/holdout separation (`assert_disjoint_openings`).
  2. Varlen `L=64/96/128/192` safe (`_unpack_rel_2bit_varlen` + per-batch `l_eff` trimming).
  3. Zero singleton waste: filters `cand_mask.sum(-1) >= 2` (exact non-trivial decisions).
  4. Inverse-sqrt subsystem weighting so `SUB_UNIT_ORDER` never drowns strategic macro/econ/diplo heads.
  5. Reports BEFORE (init teacher_0) vs AFTER (student) holdout KL and top-1 agreement overall,
     unweighted macro-average across active subsystems, and per subsystem (`0..14`).
  6. Exports strict `.cvfc` v1 binary (`export_cvfc_binary`) ready for local `v17` 6/6 + frontier FoW cert.
"""
from __future__ import annotations

import argparse
import contextlib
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
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from civ_ai.civ5.models.pure_civformer import (  # noqa: E402
    SUBSYSTEM_NAMES as MODEL_SUBSYSTEM_NAMES,
    PureCivFormer,
    export_cvfc_binary,
    load_cvfc_binary,
)
import fc_es_policy_opt as es_opt  # noqa: E402
import fc_train_value_critic as vc  # noqa: E402


DISTILL_KEYS: Tuple[str, ...] = (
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
    "source_seed",
    "cf_group_id",
)

SUBSYSTEM_NAMES = dict(enumerate(MODEL_SUBSYSTEM_NAMES))

STUDENT_ARCH_PRESETS: Dict[str, Dict[str, int]] = {
    "v18_wide": {
        "d_model": 192,
        "n_heads": 6,
        "world_layers": 4,
        "action_layers": 2,
        "d_ffn_world": 576,
        "d_ffn_action": 576,
        "d_world_in": 32,
    },
    "v18_deep": {
        "d_model": 128,
        "n_heads": 4,
        "world_layers": 5,
        "action_layers": 2,
        "d_ffn_world": 384,
        "d_ffn_action": 384,
        "d_world_in": 32,
    },
    "v18_base": {
        "d_model": 128,
        "n_heads": 4,
        "world_layers": 4,
        "action_layers": 2,
        "d_ffn_world": 384,
        "d_ffn_action": 384,
        "d_world_in": 32,
    },
}


def build_fresh_student_model(student_arch: str, *, seed: int = 42) -> PureCivFormer:
    """Instantiate a fresh-init PureCivFormer for Island #2 capacity scaling (`v18_wide` / `v18_deep` / `v18_base`)."""
    key = str(student_arch or "").strip().lower()
    if key not in STUDENT_ARCH_PRESETS:
        raise ValueError(f"Unknown student_arch={student_arch!r}; expected one of {sorted(STUDENT_ARCH_PRESETS)}")
    cfg = STUDENT_ARCH_PRESETS[key]
    torch.manual_seed(int(seed))
    return PureCivFormer(**cfg)


def _autocast_ctx(device: str | torch.device, enabled: bool):
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if enabled and dev.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def compute_ensemble_prob_targets(
    teacher_logits: Sequence[torch.Tensor],
    cand_mask: torch.Tensor,
    *,
    teacher_mode: str = "prob",
) -> torch.Tensor:
    """Exact C++ `CIV5_FC_ENSEMBLE_MODE` (`prob` or `logit`) target distribution over legal `cand_mask`."""
    if not teacher_logits:
        raise ValueError("Need at least one teacher logit tensor")
    mode = str(teacher_mode or "prob").strip().lower()
    if mode not in ("prob", "logit"):
        raise ValueError(f"Unsupported teacher_mode={teacher_mode!r}; expected 'prob' or 'logit'")
    mask = cand_mask.to(dtype=torch.bool)
    mask_f = mask.float()
    if mode == "logit":
        denom = mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        logit_sum: Optional[torch.Tensor] = None
        for logits in teacher_logits:
            z = logits.float() * mask_f
            mean_v = z.sum(dim=-1, keepdim=True) / denom
            centered = (z - mean_v) * mask_f
            logit_sum = centered if logit_sum is None else (logit_sum + centered)
        z_ens = (logit_sum / float(len(teacher_logits))).masked_fill(~mask, -1e9)
        p_ens = F.softmax(z_ens, dim=-1) * mask_f
        return p_ens / p_ens.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    probs_sum: Optional[torch.Tensor] = None
    for logits in teacher_logits:
        masked = logits.float().masked_fill(~mask, -1e9)
        p = F.softmax(masked, dim=-1) * mask_f
        p = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        probs_sum = p if probs_sum is None else (probs_sum + p)
    p_ens = probs_sum / float(len(teacher_logits))
    p_ens = p_ens * mask_f
    return p_ens / p_ens.sum(dim=-1, keepdim=True).clamp(min=1e-12)


def compute_forward_kl_per_row(
    student_logits: torch.Tensor,
    target_probs: torch.Tensor,
    cand_mask: torch.Tensor,
) -> torch.Tensor:
    """Exact per-row forward KL `KL(P_ens || P_student)` in FP32 over legal `cand_mask`."""
    mask = cand_mask.to(dtype=torch.bool)
    s_masked = student_logits.float().masked_fill(~mask, -1e9)
    log_q = F.log_softmax(s_masked, dim=-1)
    p = target_probs.float().clamp(min=0.0) * mask.float()
    p = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    log_p = torch.where(p > 1e-12, torch.log(p.clamp(min=1e-12)), torch.zeros_like(p))
    kl = torch.where(mask & (p > 1e-12), p * (log_p - log_q), torch.zeros_like(p)).sum(dim=-1)
    return kl.clamp(min=0.0)


def load_non_singleton_rows_from_shard(
    shard_path: Path,
    *,
    max_rows: int = 0,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Load non-singleton (`cand_mask.sum(-1) >= 2`) rows from a `.npz` shard (stratified subsample if capped)."""
    with np.load(str(shard_path), allow_pickle=False) as z:
        cand_mask = np.asarray(z["cand_mask"], dtype=bool)
        valid_idx = np.flatnonzero(cand_mask.sum(axis=-1) >= 2)
        if len(valid_idx) == 0:
            return {}
        if max_rows > 0 and len(valid_idx) > max_rows:
            # Stratified-ish sampling: keep ALL rare-subsystem rows first, subsample dominant subsystems
            sub_all = np.asarray(z["sub_id"], dtype=np.int64)[valid_idx]
            rng = np.random.default_rng(int(seed))
            uniq_subs, counts = np.unique(sub_all, return_counts=True)
            # Allocate at least `floor(max_rows / len(uniq_subs))` quota to rare subsystems, remainder proportional
            chosen_parts: List[np.ndarray] = []
            remaining_budget = int(max_rows)
            order = np.argsort(counts)  # smallest subsystems first
            n_left = len(order)
            for idx_u in order:
                s_id = int(uniq_subs[idx_u])
                s_rows = valid_idx[sub_all == s_id]
                fair_cap = max(1, remaining_budget // max(1, n_left))
                if len(s_rows) <= fair_cap:
                    chosen_parts.append(s_rows)
                    remaining_budget -= len(s_rows)
                else:
                    pick = rng.choice(s_rows, size=fair_cap, replace=False)
                    chosen_parts.append(pick)
                    remaining_budget -= fair_cap
                n_left -= 1
            valid_idx = np.sort(np.concatenate(chosen_parts, axis=0))
        out: Dict[str, np.ndarray] = {}
        for k in DISTILL_KEYS:
            if k in z.files:
                out[k] = np.asarray(z[k][valid_idx])
        return out


def compute_subsystem_weights(sub_ids: np.ndarray, *, power: float = 0.5, min_w: float = 0.25, max_w: float = 8.0) -> np.ndarray:
    """Inverse-power subsystem weights normalized to mean ~1.0 over active subsystems."""
    s = np.asarray(sub_ids, dtype=np.int64)
    uniq, counts = np.unique(s, return_counts=True)
    if len(uniq) == 0:
        return np.ones(16, dtype=np.float32)
    total = float(s.size)
    n_sub = float(len(uniq))
    table = np.ones(16, dtype=np.float32)
    for u, c in zip(uniq.tolist(), counts.tolist()):
        if 0 <= u < 16:
            raw = (total / max(1.0, n_sub * float(c))) ** float(power)
            table[u] = float(np.clip(raw, min_w, max_w))
    return table


def configure_student_trainable_params(
    student: PureCivFormer,
    scope: str,
) -> Tuple[List[nn.Parameter], List[nn.Parameter], int, int]:
    """Freeze/unfreeze student parameters according to `scope` ('bridge_head', 'bridge_head_u1', 'bridge_mem_u1', or 'full_trunk').

    Returns `(bridge_params, trunk_params, n_trainable, n_total)`.
    """
    bridge_set = set(es_opt.ES_BRIDGE_NAMES)
    inf_names = {n for n, _ in student.iter_inference_tensors()}
    n_world_blocks = len(getattr(student, "world_blocks", []))
    u1_prefixes = (f"world_blocks.{max(0, n_world_blocks - 1)}.", "world_norm.")
    mem_prefixes = ("mem_gru.", "world_pma.")
    bridge_params: List[nn.Parameter] = []
    trunk_params: List[nn.Parameter] = []
    n_train = 0
    n_total = 0
    for name, p in student.named_parameters():
        n_total += int(p.numel())
        if name not in inf_names:
            p.requires_grad_(False)
            continue
        if scope == "bridge_head":
            if name in bridge_set:
                p.requires_grad_(True)
                bridge_params.append(p)
                n_train += int(p.numel())
            else:
                p.requires_grad_(False)
        elif scope == "bridge_head_u1":
            if name in bridge_set:
                p.requires_grad_(True)
                bridge_params.append(p)
                n_train += int(p.numel())
            elif name.startswith(u1_prefixes):
                p.requires_grad_(True)
                trunk_params.append(p)
                n_train += int(p.numel())
            else:
                p.requires_grad_(False)
        elif scope == "bridge_mem_u1":
            if name in bridge_set:
                p.requires_grad_(True)
                bridge_params.append(p)
                n_train += int(p.numel())
            elif name.startswith(u1_prefixes) or name.startswith(mem_prefixes):
                p.requires_grad_(True)
                trunk_params.append(p)
                n_train += int(p.numel())
            else:
                p.requires_grad_(False)
        elif scope == "full_trunk":
            p.requires_grad_(True)
            n_train += int(p.numel())
            if name in bridge_set:
                bridge_params.append(p)
            else:
                trunk_params.append(p)
        else:
            raise ValueError(
                f"Unknown distill scope: {scope!r} (expected 'bridge_head', 'bridge_head_u1', 'bridge_mem_u1', or 'full_trunk')"
            )
    return bridge_params, trunk_params, n_train, n_total


def _adapt_world_feat_width(wf: torch.Tensor, model: PureCivFormer) -> torch.Tensor:
    """Match input world_feat trailing channel width (`24` vs `32`) to `model.d_world_in` safely."""
    model_dw = int(getattr(model, "d_world_in", wf.shape[-1]))
    cur_dw = int(wf.shape[-1])
    if cur_dw == model_dw:
        return wf
    if cur_dw > model_dw:
        return wf[..., :model_dw].contiguous()
    pad = torch.zeros((*wf.shape[:-1], model_dw - cur_dw), device=wf.device, dtype=wf.dtype)
    return torch.cat([wf, pad], dim=-1)


def _prepare_batch_tensors(
    batch: Mapping[str, np.ndarray],
    idx: np.ndarray,
    *,
    device: torch.device,
    mem_prev_override: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Slice numpy arrays, transfer to GPU, and unpack 2-bit relations ONCE per minibatch."""
    l_max = int(batch["world_feat"].shape[1])
    l_eff = int(np.max(batch["world_len"][idx])) if "world_len" in batch else l_max
    l_eff = max(1, min(l_max, l_eff))

    cm_np = batch["cand_mask"][idx]
    true_cols = np.flatnonzero(np.any(cm_np, axis=0))
    k_eff = max(2, int(true_cols[-1]) + 1) if len(true_cols) > 0 else int(cm_np.shape[1])

    wf = torch.from_numpy(batch["world_feat"][idx, :l_eff]).to(device=device, dtype=torch.float32)
    wt = torch.from_numpy(batch["world_type"][idx, :l_eff]).to(device=device, dtype=torch.long)
    wm = torch.from_numpy(batch["world_mask"][idx, :l_eff]).to(device=device, dtype=torch.bool)
    wqr = torch.from_numpy(batch["world_hex_qr"][idx, :l_eff]).to(device=device, dtype=torch.long)
    wrel = vc._unpack_rel_2bit_varlen(
        torch.from_numpy(np.asarray(batch["world_rel_packed"][idx], dtype=np.uint8)).to(device=device),
        l_max,
    )[:, :l_eff, :l_eff]
    if mem_prev_override is not None:
        mp = mem_prev_override.to(device=device, dtype=torch.float32)
    else:
        mp = torch.from_numpy(batch["mem_prev"][idx]).to(device=device, dtype=torch.float32)
    af = torch.from_numpy(batch["act_feat"][idx]).to(device=device, dtype=torch.float32)
    aqr = torch.from_numpy(batch["act_qr"][idx]).to(device=device, dtype=torch.long)
    sid = torch.from_numpy(batch["sub_id"][idx]).to(device=device, dtype=torch.long)
    cf = torch.from_numpy(batch["cand_feat"][idx, :k_eff]).to(device=device, dtype=torch.float32)
    cv = torch.from_numpy(batch["cand_verb"][idx, :k_eff]).to(device=device, dtype=torch.long)
    cp = torch.from_numpy(batch["cand_ptr"][idx, :k_eff]).to(device=device, dtype=torch.long)
    cr = torch.from_numpy(batch["cand_rel_qr"][idx, :k_eff]).to(device=device, dtype=torch.long)
    cm = torch.from_numpy(cm_np[:, :k_eff]).to(device=device, dtype=torch.bool)
    mw = int(batch["map_w"][idx[0]]) if "map_w" in batch else 0
    return {
        "wf": wf,
        "wt": wt,
        "wm": wm,
        "wqr": wqr,
        "wrel": wrel,
        "mp": mp,
        "af": af,
        "aqr": aqr,
        "sid": sid,
        "cf": cf,
        "cv": cv,
        "cp": cp,
        "cr": cr,
        "cm": cm,
        "mw": mw,
    }


def _forward_full_prepared(
    model: PureCivFormer,
    prep: Mapping[str, Any],
    *,
    use_bf16: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    wf = _adapt_world_feat_width(prep["wf"], model)
    device = wf.device
    with _autocast_ctx(device, use_bf16):
        H_world, mem_next, plan_probs = model.encode_world(
            wf,
            world_type=prep["wt"],
            world_mask=prep["wm"],
            world_hex_qr=prep["wqr"],
            world_rel=prep["wrel"],
            mem_prev=prep["mp"],
            map_w=prep["mw"],
        )
        logits = model.score_actions(
            H_world,
            prep["wm"],
            world_hex_qr=prep["wqr"],
            act_feat=prep["af"],
            act_qr=prep["aqr"],
            sub_id=prep["sid"],
            cand_feat=prep["cf"],
            cand_verb=prep["cv"],
            cand_ptr=prep["cp"],
            cand_rel_qr=prep["cr"],
            cand_mask=prep["cm"],
            map_w=prep["mw"],
        )
    return logits, prep["cm"], mem_next.float(), plan_probs.float()


def _forward_full_batch(
    model: PureCivFormer,
    batch: Mapping[str, np.ndarray],
    idx: np.ndarray,
    *,
    device: torch.device,
    use_bf16: bool,
    mem_prev_override: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    prep = _prepare_batch_tensors(batch, idx, device=device, mem_prev_override=mem_prev_override)
    return _forward_full_prepared(model, prep, use_bf16=use_bf16)


def _forward_logits_and_mem_batch(
    model: PureCivFormer,
    batch: Mapping[str, np.ndarray],
    idx: np.ndarray,
    *,
    device: torch.device,
    use_bf16: bool,
    mem_prev_override: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits, cm, mem_next, _ = _forward_full_batch(
        model,
        batch,
        idx,
        device=device,
        use_bf16=use_bf16,
        mem_prev_override=mem_prev_override,
    )
    return logits, cm, mem_next


def _forward_logits_batch(
    model: PureCivFormer,
    batch: Mapping[str, np.ndarray],
    idx: np.ndarray,
    *,
    device: torch.device,
    use_bf16: bool,
    mem_prev_override: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    logits, cm, _ = _forward_logits_and_mem_batch(
        model,
        batch,
        idx,
        device=device,
        use_bf16=use_bf16,
        mem_prev_override=mem_prev_override,
    )
    return logits, cm


def evaluate_student_against_ensemble(
    student: PureCivFormer,
    teachers: Sequence[PureCivFormer],
    val_shards: Sequence[Path],
    *,
    device: torch.device,
    batch_size: int = 512,
    max_val_rows_per_shard: int = 12000,
    use_bf16: bool = True,
    teacher_mode: str = "prob",
    eval_mem_plan: bool = False,
) -> Dict[str, Any]:
    """Evaluate student KL and top-1 agreement against `P_ens` on disjoint holdout shards."""
    student.eval()
    for t in teachers:
        t.eval()

    sub_kl_sum: Dict[int, float] = {}
    sub_agree_sum: Dict[int, int] = {}
    sub_count: Dict[int, int] = {}
    sub_teacher_disagree: Dict[int, int] = {}
    sub_agree_on_disagree: Dict[int, int] = {}
    total_kl = 0.0
    total_agree = 0
    total_n = 0
    total_disagree = 0
    total_agree_dis = 0
    total_mem_mse = 0.0
    total_mem_cos = 0.0
    total_plan_kl = 0.0
    total_aux_n = 0

    with torch.no_grad():
        for s_idx, sp in enumerate(val_shards):
            data = load_non_singleton_rows_from_shard(sp, max_rows=max_val_rows_per_shard, seed=1000 + s_idx)
            if not data:
                continue
            n = int(data["sub_id"].shape[0])
            for st in range(0, n, batch_size):
                idx = np.arange(st, min(n, st + batch_size), dtype=np.int64)
                if "world_feat" not in data:
                    s_logits, cm = _forward_logits_batch(student, data, idx, device=device, use_bf16=use_bf16)
                    t_logits_list = [
                        _forward_logits_batch(t, data, idx, device=device, use_bf16=use_bf16)[0]
                        for t in teachers
                    ]
                else:
                    prep = _prepare_batch_tensors(data, idx, device=device)
                    if eval_mem_plan:
                        s_logits, cm, s_mem, s_plan = _forward_full_prepared(
                            student, prep, use_bf16=use_bf16
                        )
                        t_full = [
                            _forward_full_prepared(t, prep, use_bf16=use_bf16)
                            for t in teachers
                        ]
                        t_logits_list = [x[0] for x in t_full]
                        t0_mem = t_full[0][2]
                        t0_plan = t_full[0][3].clamp(min=1e-8)
                        mem_mse_row = ((s_mem - t0_mem) ** 2).mean(dim=-1)
                        mem_cos_row = F.cosine_similarity(s_mem, t0_mem, dim=-1, eps=1e-8)
                        plan_kl_row = (t0_plan * (torch.log(t0_plan) - torch.log(s_plan.clamp(min=1e-8)))).sum(dim=-1).clamp(min=0.0)
                        total_mem_mse += float(mem_mse_row.sum().item())
                        total_mem_cos += float(mem_cos_row.sum().item())
                        total_plan_kl += float(plan_kl_row.sum().item())
                        total_aux_n += int(len(idx))
                    else:
                        s_logits, cm, _, _ = _forward_full_prepared(student, prep, use_bf16=use_bf16)
                        t_logits_list = [
                            _forward_full_prepared(t, prep, use_bf16=use_bf16)[0]
                            for t in teachers
                        ]
                p_ens = compute_ensemble_prob_targets(t_logits_list, cm, teacher_mode=teacher_mode)
                kl = compute_forward_kl_per_row(s_logits, p_ens, cm).cpu().numpy()

                s_top = s_logits.float().masked_fill(~cm, -1e9).argmax(dim=-1).cpu().numpy()
                e_top = p_ens.masked_fill(~cm, -1.0).argmax(dim=-1).cpu().numpy()
                agree = (s_top == e_top)

                # Track cases where teacher_0 != teacher_1 (the exact decisions where ens2 adds value!)
                t0_top = t_logits_list[0].float().masked_fill(~cm, -1e9).argmax(dim=-1).cpu().numpy()
                t1_top = t_logits_list[-1].float().masked_fill(~cm, -1e9).argmax(dim=-1).cpu().numpy()
                dis = (t0_top != t1_top)

                subs = data["sub_id"][idx].astype(np.int64)
                total_kl += float(kl.sum())
                total_agree += int(agree.sum())
                total_n += int(len(idx))
                total_disagree += int(dis.sum())
                total_agree_dis += int((agree & dis).sum())
                for s_val in np.unique(subs).tolist():
                    m = subs == s_val
                    sub_kl_sum[s_val] = sub_kl_sum.get(s_val, 0.0) + float(kl[m].sum())
                    sub_agree_sum[s_val] = sub_agree_sum.get(s_val, 0) + int(agree[m].sum())
                    sub_count[s_val] = sub_count.get(s_val, 0) + int(m.sum())
                    sub_teacher_disagree[s_val] = sub_teacher_disagree.get(s_val, 0) + int(dis[m].sum())
                    sub_agree_on_disagree[s_val] = sub_agree_on_disagree.get(s_val, 0) + int((agree[m] & dis[m]).sum())

    per_sub: Dict[str, Any] = {}
    macro_kls: List[float] = []
    macro_agrees: List[float] = []
    for s_val in sorted(sub_count.keys()):
        cnt = sub_count[s_val]
        mk = sub_kl_sum[s_val] / max(1, cnt)
        ma = sub_agree_sum[s_val] / max(1, cnt)
        d_cnt = sub_teacher_disagree[s_val]
        d_ag = sub_agree_on_disagree[s_val] / max(1, d_cnt) if d_cnt > 0 else None
        per_sub[SUBSYSTEM_NAMES.get(s_val, f"SUB_{s_val}")] = {
            "n": cnt,
            "mean_kl": round(mk, 5),
            "top1_agree": round(ma, 4),
            "teacher_disagree_n": d_cnt,
            "agree_on_teacher_disagree": round(d_ag, 4) if d_ag is not None else None,
        }
        if cnt >= 20:
            macro_kls.append(mk)
            macro_agrees.append(ma)
    if not macro_kls and sub_count:
        macro_kls = [sub_kl_sum[s] / max(1, sub_count[s]) for s in sorted(sub_count.keys())]
        macro_agrees = [sub_agree_sum[s] / max(1, sub_count[s]) for s in sorted(sub_count.keys())]

    out: Dict[str, Any] = {
        "n_rows": total_n,
        "mean_kl": round(total_kl / max(1, total_n), 5),
        "top1_agree": round(total_agree / max(1, total_n), 4),
        "macro_sub_mean_kl": round(float(np.mean(macro_kls)), 5) if macro_kls else None,
        "macro_sub_top1_agree": round(float(np.mean(macro_agrees)), 4) if macro_agrees else None,
        "teacher_disagree_rate": round(total_disagree / max(1, total_n), 4),
        "agree_on_teacher_disagree": round(total_agree_dis / max(1, total_disagree), 4) if total_disagree > 0 else None,
        "per_sub": per_sub,
    }
    if eval_mem_plan and total_aux_n > 0:
        out["mem_mse"] = round(total_mem_mse / total_aux_n, 6)
        out["mem_cos"] = round(total_mem_cos / total_aux_n, 5)
        out["plan_kl"] = round(total_plan_kl / total_aux_n, 6)
    return out


def verify_disjoint_shard_splits(train_shards: Sequence[Path], val_shards: Sequence[Path]) -> Dict[str, int]:
    """Fail closed if any `source_seed` or `cf_group_id` overlaps between train and holdout shards."""
    # A combined bank can reorder symlinks to keep openings together. Its
    # optional telemetry must follow the same permutation as the arrays.
    for shard in (*train_shards, *val_shards):
        meta = shard.with_suffix(".json")
        if meta.is_symlink() and meta.resolve() != shard.resolve().with_suffix(".json"):
            raise ValueError(f"Shard metadata mismatch: {shard.name}")
    tr_seeds, tr_grps = set(), set()
    va_seeds, va_grps = set(), set()
    for sp in train_shards:
        with np.load(str(sp), allow_pickle=False) as z:
            tr_seeds.update(np.unique(z["source_seed"]).tolist())
            tr_grps.update(np.unique(z["cf_group_id"]).tolist())
    for sp in val_shards:
        with np.load(str(sp), allow_pickle=False) as z:
            va_seeds.update(np.unique(z["source_seed"]).tolist())
            va_grps.update(np.unique(z["cf_group_id"]).tolist())
    if tr_seeds & va_seeds:
        raise ValueError(f"Train/val source_seed overlap: {len(tr_seeds & va_seeds)}")
    if tr_grps & va_grps:
        raise ValueError(f"Train/val cf_group_id overlap: {len(tr_grps & va_grps)}")
    return {"n_train_openings": len(tr_seeds), "n_val_openings": len(va_seeds)}


def train_distill_ensemble(
    *,
    teacher_paths: Sequence[Path],
    init_checkpoint: Optional[Path],
    shards_dir: Path,
    out_dir: Path,
    scope: str = "bridge_head",
    fresh_init_arch: Optional[str] = None,
    holdout_shards: int = 3,
    epochs: int = 2,
    batch_size: int = 512,
    max_train_rows_per_shard: int = 60000,
    max_val_rows_per_shard: int = 12000,
    lr: float = 3e-4,
    trunk_lr: float = 3e-5,
    weight_decay: float = 1e-4,
    sub_weight_power: float = 0.5,
    teacher_mode: str = "prob",
    mem_align_coef: float = 0.0,
    plan_align_coef: float = 0.0,
    seed: int = 42,
    device_str: str = "auto",
) -> Dict[str, Any]:
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    shard_files = sorted(Path(p) for p in glob.glob(str(shards_dir / "*.npz")))
    if len(shard_files) <= int(holdout_shards):
        raise ValueError(f"Need > {holdout_shards} shards in {shards_dir}, found {len(shard_files)}")
    train_shards = shard_files[: -int(holdout_shards)]
    val_shards = shard_files[-int(holdout_shards) :]
    split_info = verify_disjoint_shard_splits(train_shards, val_shards)

    device = torch.device(
        "cuda" if (device_str == "auto" and torch.cuda.is_available()) or device_str == "cuda" else "cpu"
    )
    use_bf16 = device.type == "cuda"

    teachers: List[PureCivFormer] = []
    for tp in teacher_paths:
        tm = load_cvfc_binary(str(tp)).to(device)
        tm.eval()
        for p in tm.parameters():
            p.requires_grad_(False)
        teachers.append(tm)

    is_fresh = bool(fresh_init_arch)
    eff_scope = "full_trunk" if is_fresh else str(scope)
    if is_fresh:
        student = build_fresh_student_model(str(fresh_init_arch), seed=int(seed)).to(device)
        eff_trunk_lr = float(lr) if float(trunk_lr) <= 3.01e-5 and float(lr) > float(trunk_lr) else float(trunk_lr)
    else:
        if init_checkpoint is None:
            raise ValueError("init_checkpoint is required unless fresh_init_arch is set")
        student = load_cvfc_binary(str(init_checkpoint)).to(device)
        eff_trunk_lr = float(trunk_lr)

    use_aux_align = bool(float(mem_align_coef) > 0.0 or float(plan_align_coef) > 0.0)
    bridge_params, trunk_params, n_train, n_total = configure_student_trainable_params(student, eff_scope)
    param_groups = []
    if bridge_params:
        param_groups.append({"params": bridge_params, "lr": float(lr)})
    if trunk_params:
        param_groups.append({"params": trunk_params, "lr": float(eff_trunk_lr)})
    opt = torch.optim.AdamW(param_groups, weight_decay=float(weight_decay))

    print(
        f"[distill] scope={eff_scope} fresh_arch={fresh_init_arch or 'none'} "
        f"arch=(d={student.d_model},h={student.n_heads},w={student.world_layers},a={student.action_layers},dw={student.d_world_in}) "
        f"teacher_mode={teacher_mode} mem_align={mem_align_coef} plan_align={plan_align_coef} "
        f"trainable={n_train:,}/{n_total:,} ({100.0*n_train/max(1,n_total):.1f}%) "
        f"teachers={len(teachers)} train_shards={len(train_shards)} val_shards={len(val_shards)} "
        f"openings={split_info}",
        flush=True,
    )

    baseline_eval = evaluate_student_against_ensemble(
        student, teachers, val_shards,
        device=device, batch_size=batch_size, max_val_rows_per_shard=max_val_rows_per_shard,
        use_bf16=use_bf16, teacher_mode=teacher_mode, eval_mem_plan=use_aux_align,
    )
    print(
        f"[distill] BASELINE (init): kl={baseline_eval['mean_kl']:.5f} macro_kl={baseline_eval['macro_sub_mean_kl']} "
        f"top1={baseline_eval['top1_agree']:.4f} macro_top1={baseline_eval['macro_sub_top1_agree']} "
        f"disagree_agree={baseline_eval['agree_on_teacher_disagree']} "
        f"mem_cos={baseline_eval.get('mem_cos')} plan_kl={baseline_eval.get('plan_kl')}",
        flush=True,
    )

    # Estimate total optimizer steps for linear warmup + cosine LR schedule
    total_steps_est = max(1, int(epochs) * len(train_shards) * max(1, math.ceil(max_train_rows_per_shard / max(1, batch_size))))
    warmup_steps = max(1, int(0.05 * total_steps_est))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps_est - warmup_steps))
        prog = min(1.0, max(0.0, prog))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    history: List[Dict[str, Any]] = []
    best_val_kl = float("inf")
    best_state_cpu: Optional[Dict[str, torch.Tensor]] = None
    best_epoch = 0
    t0 = time.time()
    global_steps = 0
    for ep in range(1, int(epochs) + 1):
        student.train()
        shard_order = rng.permutation(len(train_shards))
        ep_loss = 0.0
        ep_kl = 0.0
        ep_mem_mse = 0.0
        ep_plan_kl = 0.0
        ep_rows = 0
        ep_steps = 0
        for s_num, s_pos in enumerate(shard_order.tolist(), start=1):
            sp = train_shards[s_pos]
            data = load_non_singleton_rows_from_shard(
                sp, max_rows=max_train_rows_per_shard, seed=int(seed) + ep * 100 + s_pos
            )
            if not data:
                continue
            n = int(data["sub_id"].shape[0])
            w_table = compute_subsystem_weights(data["sub_id"], power=sub_weight_power)
            w_table_t = torch.from_numpy(w_table).to(device=device, dtype=torch.float32)
            perm = rng.permutation(n)
            for st in range(0, n, batch_size):
                idx = perm[st : min(n, st + batch_size)]
                if len(idx) == 0:
                    continue
                prep = _prepare_batch_tensors(data, idx, device=device)
                with torch.no_grad():
                    if use_aux_align:
                        t_full = [
                            _forward_full_prepared(t, prep, use_bf16=use_bf16)
                            for t in teachers
                        ]
                        t_logits_list = [x[0] for x in t_full]
                        t0_mem = t_full[0][2]
                        t0_plan = t_full[0][3].clamp(min=1e-8)
                    else:
                        t_logits_list = [
                            _forward_full_prepared(t, prep, use_bf16=use_bf16)[0]
                            for t in teachers
                        ]
                        t0_mem = None
                        t0_plan = None
                opt.zero_grad(set_to_none=True)
                s_logits, cm, s_mem, s_plan = _forward_full_prepared(
                    student, prep, use_bf16=use_bf16
                )
                p_ens = compute_ensemble_prob_targets(t_logits_list, cm, teacher_mode=teacher_mode)
                kl_row = compute_forward_kl_per_row(s_logits, p_ens, cm)
                subs = prep["sid"].clamp(0, 15)
                w_row = w_table_t[subs]
                loss = (kl_row * w_row).sum() / w_row.sum().clamp(min=1e-6)
                if float(mem_align_coef) > 0.0 and s_mem is not None and t0_mem is not None:
                    m_loss = F.mse_loss(s_mem, t0_mem)
                    loss = loss + float(mem_align_coef) * m_loss
                    ep_mem_mse += float(m_loss.item())
                if float(plan_align_coef) > 0.0 and s_plan is not None and t0_plan is not None:
                    p_loss = (t0_plan * (torch.log(t0_plan) - torch.log(s_plan.clamp(min=1e-8)))).sum(dim=-1).clamp(min=0.0).mean()
                    loss = loss + float(plan_align_coef) * p_loss
                    ep_plan_kl += float(p_loss.item())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()
                if global_steps < total_steps_est:
                    sched.step()
                global_steps += 1
                ep_steps += 1
                ep_rows += int(len(idx))
                ep_loss += float(loss.item())
                ep_kl += float(kl_row.mean().item())
            if s_num % 10 == 0 or s_num == len(train_shards):
                print(
                    f"[distill:{eff_scope}] ep={ep}/{epochs} shard={s_num}/{len(train_shards)} "
                    f"rows={ep_rows:,} train_kl={ep_kl/max(1,ep_steps):.5f} elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

        val_ev = evaluate_student_against_ensemble(
            student, teachers, val_shards,
            device=device, batch_size=batch_size, max_val_rows_per_shard=max_val_rows_per_shard,
            use_bf16=use_bf16, teacher_mode=teacher_mode, eval_mem_plan=use_aux_align,
        )
        if float(val_ev["mean_kl"]) < best_val_kl:
            best_val_kl = float(val_ev["mean_kl"])
            best_epoch = ep
            if is_fresh:
                best_state_cpu = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
            try:
                out_dir.mkdir(parents=True, exist_ok=True)
                _stem = f"student_fresh_{fresh_init_arch}" if is_fresh else f"student_distill_{eff_scope}"
                export_cvfc_binary(student.eval().cpu(), str(out_dir / f"{_stem}.cvfc"))
                student.to(device)
            except Exception as _exc:
                print(f"[distill] warn: mid-run checkpoint export failed: {_exc}", flush=True)
        kl_red = (
            100.0 * (1.0 - val_ev["mean_kl"] / max(1e-9, baseline_eval["mean_kl"]))
            if baseline_eval["mean_kl"] > 0 else 0.0
        )
        macro_kl_red = (
            100.0 * (1.0 - val_ev["macro_sub_mean_kl"] / max(1e-9, baseline_eval["macro_sub_mean_kl"]))
            if (baseline_eval["macro_sub_mean_kl"] and val_ev["macro_sub_mean_kl"] is not None) else 0.0
        )
        ep_row = {
            "epoch": ep,
            "steps": ep_steps,
            "rows": ep_rows,
            "elapsed_s": round(time.time() - t0, 1),
            "train_wkl": round(ep_loss / max(1, ep_steps), 5),
            "train_kl": round(ep_kl / max(1, ep_steps), 5),
            "train_mem_mse": round(ep_mem_mse / max(1, ep_steps), 6) if float(mem_align_coef) > 0.0 else None,
            "train_plan_kl": round(ep_plan_kl / max(1, ep_steps), 6) if float(plan_align_coef) > 0.0 else None,
            "val": val_ev,
            "kl_reduction_pct": round(kl_red, 2),
            "macro_kl_reduction_pct": round(macro_kl_red, 2),
        }
        history.append(ep_row)
        print(
            f"[distill:{eff_scope}] ep={ep}/{epochs} rows={ep_rows:,} train_kl={ep_row['train_kl']:.5f} "
            f"val_kl={val_ev['mean_kl']:.5f} (-{kl_red:.1f}%) macro_kl={val_ev['macro_sub_mean_kl']} (-{macro_kl_red:.1f}%) "
            f"top1={val_ev['top1_agree']:.4f} macro_top1={val_ev['macro_sub_top1_agree']} "
            f"mem_cos={val_ev.get('mem_cos')} ({ep_row['elapsed_s']}s)",
            flush=True,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    if is_fresh and best_state_cpu is not None:
        student.load_state_dict(best_state_cpu)
        final_val = history[best_epoch - 1]["val"]
    else:
        final_val = history[-1]["val"] if history else baseline_eval
    stem = f"student_fresh_{fresh_init_arch}" if is_fresh else f"student_distill_{eff_scope}"
    out_cvfc = out_dir / f"{stem}.cvfc"
    export_cvfc_binary(student.eval().cpu(), str(out_cvfc))
    kl_red_final = (
        100.0 * (1.0 - final_val["mean_kl"] / max(1e-9, baseline_eval["mean_kl"]))
        if baseline_eval["mean_kl"] > 0 else 0.0
    )
    macro_kl_red_final = (
        100.0 * (1.0 - final_val["macro_sub_mean_kl"] / max(1e-9, baseline_eval["macro_sub_mean_kl"]))
        if (baseline_eval["macro_sub_mean_kl"] and final_val["macro_sub_mean_kl"] is not None) else 0.0
    )
    gate = {
        "pass_distill_gate": bool(
            kl_red_final >= 50.0
            and macro_kl_red_final >= 50.0
            and float(final_val["top1_agree"]) >= 0.90
        ),
        "kl_reduction_pct": round(kl_red_final, 2),
        "macro_kl_reduction_pct": round(macro_kl_red_final, 2),
        "baseline_kl": baseline_eval["mean_kl"],
        "final_kl": final_val["mean_kl"],
        "baseline_top1": baseline_eval["top1_agree"],
        "final_top1": final_val["top1_agree"],
        "baseline_macro_top1": baseline_eval["macro_sub_top1_agree"],
        "final_macro_top1": final_val["macro_sub_top1_agree"],
        "baseline_disagree_agree": baseline_eval["agree_on_teacher_disagree"],
        "final_disagree_agree": final_val["agree_on_teacher_disagree"],
        "final_mem_cos": final_val.get("mem_cos"),
        "final_mem_mse": final_val.get("mem_mse"),
        "final_plan_kl": final_val.get("plan_kl"),
        "best_epoch": best_epoch,
    }
    report = {
        "scope": eff_scope,
        "fresh_init_arch": fresh_init_arch,
        "student_arch": {
            "d_model": int(student.d_model),
            "n_heads": int(student.n_heads),
            "world_layers": int(student.world_layers),
            "action_layers": int(student.action_layers),
            "d_ffn_world": int(student.d_ffn_world),
            "d_ffn_action": int(student.d_ffn_action),
            "d_world_in": int(student.d_world_in),
            "d_mem": int(student.d_mem),
        },
        "teacher_mode": str(teacher_mode),
        "mem_align_coef": float(mem_align_coef),
        "plan_align_coef": float(plan_align_coef),
        "trainable_params": n_train,
        "total_params": n_total,
        "teachers": [str(p) for p in teacher_paths],
        "init_checkpoint": str(init_checkpoint) if init_checkpoint is not None else None,
        "out_cvfc": str(out_cvfc),
        "split_info": split_info,
        "baseline_val": baseline_eval,
        "final_val": final_val,
        "gate": gate,
        "history": history,
    }
    (out_dir / "distill_eval.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[distill:{eff_scope}] GATE: {json.dumps(gate)}", flush=True)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Full-Distribution Soft-KL Policy Distillation of FoW-Certified Ensemble")
    ap.add_argument("--teachers", required=True, help="Colon-separated .cvfc teacher paths")
    ap.add_argument("--init-checkpoint", default="", help="Initial student .cvfc checkpoint (omit with --fresh-init-arch)")
    ap.add_argument("--fresh-init-arch", default="", choices=("", "v18_wide", "v18_deep", "v18_base"), help="Instantiate fresh-init capacity student instead of loading --init-checkpoint")
    ap.add_argument("--shards-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--scope", default="bridge_head", choices=("bridge_head", "bridge_head_u1", "bridge_mem_u1", "full_trunk"))
    ap.add_argument("--holdout-shards", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--max-train-rows-per-shard", type=int, default=60000)
    ap.add_argument("--max-val-rows-per-shard", type=int, default=12000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--trunk-lr", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--sub-weight-power", type=float, default=0.5)
    ap.add_argument("--teacher-mode", default="prob", choices=("prob", "logit"), help="Ensemble target mode matching C++ CIV5_FC_ENSEMBLE_MODE")
    ap.add_argument("--mem-align-coef", type=float, default=0.0, help="MSE alignment loss on mem_next vs teacher_0 (essential for fresh-init mem_gru)")
    ap.add_argument("--plan-align-coef", type=float, default=0.0, help="Forward KL alignment loss on plan_probs vs teacher_0 (essential for fresh-init plan head)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    args = ap.parse_args(argv)

    teacher_paths = [Path(p).resolve() for p in args.teachers.split(":") if p.strip()]
    init_ckpt = Path(args.init_checkpoint).resolve() if str(args.init_checkpoint).strip() else None
    fresh_arch = str(args.fresh_init_arch).strip() or None
    train_distill_ensemble(
        teacher_paths=teacher_paths,
        init_checkpoint=init_ckpt,
        fresh_init_arch=fresh_arch,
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
        teacher_mode=str(args.teacher_mode),
        mem_align_coef=float(args.mem_align_coef),
        plan_align_coef=float(args.plan_align_coef),
        seed=int(args.seed),
        device_str=str(args.device),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
