#!/usr/bin/env python3
"""Surgical Zero-Collision Counterfactual Distillation for PureCivFormer (.cvfc v1).

Addresses empirically quantified, high-signal decision leaks discovered via $0 Rung-0
forensic shard audits WITHOUT touching unrelated subsystems, early-game macro, or siege
defense:

  1. `ss_conv` (Post-Apollo Spaceship Part & Apollo Conversion):
     - Empirical Rung-0 diagnosis across 42 Immortal+Deity shards (1,344 games):
       `tight_awr_perm` refuses legally offered Spaceship Parts 48.66% of the time
       (910/1,870) in PEACEFUL HIGH-PRODUCTION cities (`threatFlag==0`, `ssRelProd>=0.65`),
       building World Wonders (48.9%) or non-SS buildings (47.5%) instead — affecting
       61.9% (172/278) of lost episodes that reached peaceful high-prod SS offers.
     - Target rows (`SUB_CITY_PRODUCTION`, `sub_id == 1`):
       Valid candidate `k` with `threatFlag <= 0.5`, `relProd >= 0.65`, and either:
         * Spaceship Part: `verb == 4 & feat[12] > 0.75 & feat[0] <= 1.0` (`estTurns <= 25`), or
         * Apollo Program: `verb == 6 & feat[12] > 0.75 & feat[0] <= 1.4` (`estTurns <= 35`).
       If multiple matching candidates exist, selects the fastest (`argmin feat[0]`).
     - All non-target rows (including besieged `threatFlag > 0.5`, low-prod expos
       `relProd < 0.65`, T0-T140 production, and all other 13 subsystems) are tightly
       Forward-KL-anchored to `init_checkpoint`.

  2. `early_growth` (Early-Game T10-T79 Happy Peaceful Citizen Un-Starvation):
     - Empirical Rung-0 diagnosis across Immortal+Deity shards:
       When happy, peaceful, pop < 12, NOT building a Settler, and NOT building a Wonder
       (`sub_id == 2`, `10 <= turn <= 79`, `cand_feat[1,0] > 0.80 & cand_feat[6,0] < 0.50 &
       cand_feat[2,0] < 0.80`), `tight_awr_perm` locks `FOCUS_PRODUCTION` (`idx 6`) 66.84%
       of the time and `FOCUS_FOOD` (`idx 1`) only 16.88%, directly driving -45% T50 pop
       and -54% T50 science deficits.
     - Target rows: shift happy peaceful non-settler/non-wonder T10-T79 cities to `FOCUS_FOOD`
       (`idx 1`), while strictly KL-anchoring `buildingSettler || underThreat` (`cand_feat[6,0] > 0.80`),
       `turn >= 80`, and all other 13 subsystems to `init_checkpoint`.

  3. `early_defense` targets siege production and purchases. `early_defense_purch`
     isolates gold purchases while retaining production anchors.

  4. `both`: Combines `ss_conv` + `early_growth` (use ONLY after single-variable ablations).

100% pure-neural search-free `.cvfc v1` output, strictly FoW-legal (uses only existing
on-policy FoW candidate features), zero C++ changes required.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from civ_ai.civ5.models.pure_civformer import (  # noqa: E402
    PureCivFormer,
    export_cvfc_binary,
    load_cvfc_binary,
)
import fc_distill_ensemble as de  # noqa: E402

SUB_CITY_PRODUCTION = 1
SUB_CITY_CITIZENS = 2
SUB_CITY_PURCHASE = 3

SURGICAL_KEYS: Tuple[str, ...] = de.DISTILL_KEYS + ("turn", "chosen_idx")


def identify_ss_conv_targets(
    sub_id: np.ndarray,
    cand_mask: np.ndarray,
    cand_verb: np.ndarray,
    cand_feat: np.ndarray,
    *,
    min_rel_prod: float = 0.65,
    max_ss_turns_norm: float = 1.0,
    max_apollo_turns_norm: float = 1.4,
    include_apollo: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Identify peaceful high-production SS-part (and optionally Apollo) target rows.

    Returns:
        is_target: bool[N] mask of rows requiring surgical conversion target.
        target_idx: int64[N] target candidate index (-1 where not is_target).
        target_kind: int8[N] (1=Spaceship Part, 2=Apollo Program, 0=none).
    """
    n = int(sub_id.shape[0])
    is_target = np.zeros(n, dtype=bool)
    target_idx = np.full(n, -1, dtype=np.int64)
    target_kind = np.zeros(n, dtype=np.int8)

    cm = np.asarray(cand_mask, dtype=bool)
    cv = np.asarray(cand_verb, dtype=np.int64)
    cf = np.asarray(cand_feat, dtype=np.float32)

    prod_rows = np.flatnonzero((sub_id == SUB_CITY_PRODUCTION) & (cm.sum(axis=-1) >= 2))
    if len(prod_rows) == 0:
        return is_target, target_idx, target_kind

    cm_p = cm[prod_rows]
    cv_p = cv[prod_rows]
    cf_p = cf[prod_rows]

    peace_hi = cm_p & (cf_p[..., 15] <= 0.5) & (cf_p[..., 4] >= float(min_rel_prod))
    ss_mask = peace_hi & (cv_p == 4) & (cf_p[..., 12] > 0.75) & (cf_p[..., 0] <= float(max_ss_turns_norm))
    if include_apollo:
        ap_mask = peace_hi & (cv_p == 6) & (cf_p[..., 12] > 0.75) & (cf_p[..., 0] <= float(max_apollo_turns_norm))
    else:
        ap_mask = np.zeros_like(ss_mask)

    any_ss = ss_mask.any(axis=-1)
    any_ap = (~any_ss) & ap_mask.any(axis=-1)

    for rel_i in np.flatnonzero(any_ss):
        cand_js = np.flatnonzero(ss_mask[rel_i])
        best_j = int(cand_js[int(np.argmin(cf_p[rel_i, cand_js, 0]))])
        g_i = int(prod_rows[rel_i])
        is_target[g_i] = True
        target_idx[g_i] = best_j
        target_kind[g_i] = 1

    for rel_i in np.flatnonzero(any_ap):
        cand_js = np.flatnonzero(ap_mask[rel_i])
        best_j = int(cand_js[int(np.argmin(cf_p[rel_i, cand_js, 0]))])
        g_i = int(prod_rows[rel_i])
        is_target[g_i] = True
        target_idx[g_i] = best_j
        target_kind[g_i] = 2

    return is_target, target_idx, target_kind


def identify_early_growth_targets(
    sub_id: np.ndarray,
    turn: np.ndarray,
    cand_mask: np.ndarray,
    cand_feat: np.ndarray,
    *,
    min_turn: int = 10,
    max_turn: int = 79,
) -> Tuple[np.ndarray, np.ndarray]:
    """Identify happy, peaceful, non-settler, non-wonder T10-T79 citizen focus rows -> FOCUS_FOOD (idx 1).

    In `CivFullControlEmpire.h`:
      - `idx 1 (CITY_AI_FOCUS_TYPE_FOOD)`: `feat[0] = 1.05` iff `!is_unhappy && pop < 12 && !buildingSettler && !underThreat`
      - `idx 2 (CITY_AI_FOCUS_TYPE_PROD_GROWTH)`: `feat[0] = 0.95` iff `buildingWonder || (pop >= 8 && !is_unhappy)`
      - `idx 6 (CITY_AI_FOCUS_TYPE_PRODUCTION)`: `feat[0] = 1.15` iff `buildingSettler || underThreat` (else `0.20`)
    """
    n = int(sub_id.shape[0])
    is_target = np.zeros(n, dtype=bool)
    target_idx = np.full(n, -1, dtype=np.int64)
    cm = np.asarray(cand_mask, dtype=bool)
    if cm.shape[1] <= 6:
        return is_target, target_idx
    cf = np.asarray(cand_feat, dtype=np.float32)

    m = (
        (sub_id == SUB_CITY_CITIZENS)
        & (turn >= int(min_turn))
        & (turn <= int(max_turn))
        & (cm.sum(axis=-1) >= 2)
        & cm[:, 1]
        & cm[:, 6]
        & (cf[:, 1, 0] > 0.80)
        & (cf[:, 6, 0] < 0.50)
        & (cf[:, 2, 0] < 0.80)
    )
    is_target[m] = True
    target_idx[m] = 1
    return is_target, target_idx


def identify_early_defense_targets(
    sub_id: np.ndarray,
    turn: np.ndarray,
    cand_mask: np.ndarray,
    cand_verb: np.ndarray,
    cand_feat: np.ndarray,
    chosen_idx: np.ndarray,
    *,
    prod_max_turn: int = 120,
    purch_max_turn: int = 140,
    purch_max_cost_ratio: float = 0.85,
    include_prod: bool = True,
    include_purch: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Identify unambiguously suicidal early-siege blunders (kind=4 prod, kind=5 purch).

    1. `SUB_CITY_PRODUCTION` (`sub_id == 1`, `1 <= turn <= prod_max_turn`, `threatFlag >= 0.95`):
       When a legal combat unit is offered (`verb == 4 & feat[9] > 0.5`) AND the logged choice
       was a World Wonder (`verb == 5 & feat[12] > 0.75`), Settler/Worker (`verb == 4 & feat[8] > 0.30`),
       or civilian Science/Food/Gold/Happiness building (`verb == 5 & feat[12] <= 0.75 & (feat[8]>0.1 |
       feat[10]>0.1 | feat[11]>0.1)`), redirect to the fastest legal ranged combat unit
       (`abs(feat[10]-0.5)<0.1`, `argmin feat[0]`), falling back to fastest legal combat unit.
       NEVER overrides already-chosen combat units or Walls/Barracks (`feat[8..12]==0`).
    2. `SUB_CITY_PURCHASE` (`sub_id == 3`, `1 <= turn <= purch_max_turn`):
       When under active siege (`feat[7] > 0.5`), an affordable gold combat defender
       (`abs(feat[8]-1.0)<0.1 & feat[4]<0.9 & feat[1]<=purch_max_cost_ratio`) is offered,
       target the highest-value (`argmax feat[0]`, tiebreak lowest `feat[1]`) besieged combat defender.
       NEVER touches peaceful purchases, Faith GP purchases, or `costRatio > purch_max_cost_ratio`.
    """
    n = int(sub_id.shape[0])
    is_target = np.zeros(n, dtype=bool)
    target_idx = np.full(n, -1, dtype=np.int64)
    target_kind = np.zeros(n, dtype=np.int8)

    cm = np.asarray(cand_mask, dtype=bool)
    cv = np.asarray(cand_verb, dtype=np.int64)
    cf = np.asarray(cand_feat, dtype=np.float32)
    ch = np.asarray(chosen_idx, dtype=np.int64)

    # 1. Besieged production suicidal blunders -> fastest ranged combat (or fastest combat)
    prod_rows = (
        np.flatnonzero(
            (sub_id == SUB_CITY_PRODUCTION)
            & (turn >= 1)
            & (turn <= int(prod_max_turn))
            & (cm.sum(axis=-1) >= 2)
        )
        if include_prod
        else np.empty(0, dtype=np.int64)
    )
    for g_i in prod_rows:
        valid = cm[g_i]
        if float(cf[g_i, valid, 15].max()) < 0.95:
            continue
        comb_mask = valid & (cv[g_i] == 4) & (cf[g_i, :, 9] > 0.5)
        if not np.any(comb_mask):
            continue
        ci = int(ch[g_i])
        if ci < 0 or ci >= cm.shape[1] or not valid[ci]:
            continue
        v_c = int(cv[g_i, ci])
        f_c = cf[g_i, ci]
        is_suicidal = (
            (v_c == 5 and float(f_c[12]) > 0.75)
            or (v_c == 4 and float(f_c[8]) > 0.30)
            or (v_c == 5 and float(f_c[12]) <= 0.75 and (float(f_c[8]) > 0.1 or float(f_c[10]) > 0.1 or float(f_c[11]) > 0.1))
        )
        if not is_suicidal:
            continue
        ranged_mask = comb_mask & (np.abs(cf[g_i, :, 10] - 0.5) < 0.1)
        pool = np.flatnonzero(ranged_mask) if np.any(ranged_mask) else np.flatnonzero(comb_mask)
        best_j = int(pool[int(np.argmin(cf[g_i, pool, 0]))])
        is_target[g_i] = True
        target_idx[g_i] = best_j
        target_kind[g_i] = 4

    # 2. Besieged affordable gold combat defender purchases
    purch_rows = (
        np.flatnonzero(
            (sub_id == SUB_CITY_PURCHASE)
            & (turn >= 1)
            & (turn <= int(purch_max_turn))
            & (cm.sum(axis=-1) >= 2)
        )
        if include_purch
        else np.empty(0, dtype=np.int64)
    )
    for g_i in purch_rows:
        valid = cm[g_i]
        def_mask = (
            valid
            & (cf[g_i, :, 7] > 0.5)
            & (np.abs(cf[g_i, :, 8] - 1.0) < 0.1)
            & (cf[g_i, :, 4] < 0.9)
            & (cf[g_i, :, 1] <= float(purch_max_cost_ratio))
        )
        if not np.any(def_mask):
            continue
        pool = np.flatnonzero(def_mask)
        # Highest val feat[0], tiebreak lowest costRatio feat[1]
        scores = cf[g_i, pool, 0] - 0.05 * cf[g_i, pool, 1]
        best_j = int(pool[int(np.argmax(scores))])
        is_target[g_i] = True
        target_idx[g_i] = best_j
        target_kind[g_i] = 5

    return is_target, target_idx, target_kind


def identify_surgical_targets(
    mode: str,
    batch: Dict[str, np.ndarray],
    *,
    min_rel_prod: float = 0.65,
    include_apollo: bool = True,
    early_min_turn: int = 10,
    early_max_turn: int = 79,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unified surgical target extractor returning `(is_target, target_idx, target_kind)`."""
    n = int(batch["sub_id"].shape[0])
    is_t = np.zeros(n, dtype=bool)
    t_idx = np.full(n, -1, dtype=np.int64)
    t_kind = np.zeros(n, dtype=np.int8)

    if mode in ("ss_conv", "both"):
        m_ss, idx_ss, kind_ss = identify_ss_conv_targets(
            batch["sub_id"],
            batch["cand_mask"],
            batch["cand_verb"],
            batch["cand_feat"],
            min_rel_prod=min_rel_prod,
            include_apollo=include_apollo,
        )
        is_t |= m_ss
        t_idx = np.where(m_ss, idx_ss, t_idx)
        t_kind = np.where(m_ss, kind_ss, t_kind)

    if mode in ("early_growth", "both"):
        m_eg, idx_eg = identify_early_growth_targets(
            batch["sub_id"],
            batch["turn"],
            batch["cand_mask"],
            batch["cand_feat"],
            min_turn=early_min_turn,
            max_turn=early_max_turn,
        )
        # Disjoint by sub_id (1 vs 2), still guard cleanly
        add_eg = m_eg & (~is_t)
        is_t |= add_eg
        t_idx = np.where(add_eg, idx_eg, t_idx)
        t_kind = np.where(add_eg, np.int8(3), t_kind)

    if mode in ("early_defense", "early_defense_purch"):
        m_ed, idx_ed, kind_ed = identify_early_defense_targets(
            batch["sub_id"],
            batch["turn"],
            batch["cand_mask"],
            batch["cand_verb"],
            batch["cand_feat"],
            batch["chosen_idx"],
            include_prod=(mode == "early_defense"),
            include_purch=True,
        )
        add_ed = m_ed & (~is_t)
        is_t |= add_ed
        t_idx = np.where(add_ed, idx_ed, t_idx)
        t_kind = np.where(add_ed, kind_ed, t_kind)

    if mode not in ("ss_conv", "early_growth", "both", "early_defense", "early_defense_purch"):
        raise ValueError(f"Unsupported surgical mode: {mode!r}")

    return is_t, t_idx, t_kind


def _slice_dict(d: Dict[str, np.ndarray], idxs: np.ndarray) -> Dict[str, np.ndarray]:
    return {k: v[idxs] for k, v in d.items()}


def _concat_dicts(parts: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    parts = [p for p in parts if p and int(p["sub_id"].shape[0]) > 0]
    if not parts:
        return {}
    keys = list(parts[0].keys())
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}


def compute_margin_hinge_loss(
    logits: torch.Tensor,
    cand_mask: torch.Tensor,
    target_idx: torch.Tensor,
    margin_cap: float,
) -> torch.Tensor:
    """Margin-capped hinge loss: exact zero loss/grad once z_target - max_{j!=target} z_j >= margin_cap."""
    masked = logits.float().masked_fill(~cand_mask, -1e9)
    z_tgt = masked.gather(-1, target_idx.unsqueeze(-1)).squeeze(-1)
    other_mask = cand_mask.clone()
    other_mask.scatter_(-1, target_idx.unsqueeze(-1), False)
    has_other = other_mask.any(dim=-1)
    z_other = logits.float().masked_fill(~other_mask, -1e9).max(dim=-1).values
    margin = z_tgt - z_other
    per_row = F.relu(float(margin_cap) - margin) * has_other.float()
    return per_row.mean()


def load_surgical_and_anchor_pools(
    shard_paths: Sequence[Path],
    *,
    mode: str,
    max_anchor_rows_per_shard: int = 8000,
    max_target_rows_total: int = 80000,
    min_rel_prod: float = 0.65,
    include_apollo: bool = True,
    boundary_anchor_frac: float = 0.35,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Extract ALL surgical target rows + boundary-enriched non-target anchor rows across shards."""
    rng = np.random.default_rng(int(seed))
    target_parts: List[Dict[str, np.ndarray]] = []
    anchor_parts: List[Dict[str, np.ndarray]] = []

    for sp in shard_paths:
        with np.load(str(sp), allow_pickle=False) as z:
            cm = np.asarray(z["cand_mask"], dtype=bool)
            non_sing = cm.sum(axis=-1) >= 2
            if not np.any(non_sing):
                continue
            full: Dict[str, np.ndarray] = {k: np.asarray(z[k]) for k in SURGICAL_KEYS if k in z.files}
            is_t, t_idx, t_kind = identify_surgical_targets(
                mode, full, min_rel_prod=min_rel_prod, include_apollo=include_apollo
            )
            t_rows = np.flatnonzero(is_t & non_sing)
            if len(t_rows) > 0:
                td = _slice_dict(full, t_rows)
                td["surgical_target_idx"] = t_idx[t_rows]
                td["surgical_target_kind"] = t_kind[t_rows]
                target_parts.append(td)

            # Anchor pool: non-target rows with extra boundary coverage on affected subsystems
            # (besieged production, early production, low-prod SS offers, settler/threat citizens, late citizens)
            a_all = np.flatnonzero((~is_t) & non_sing)
            if len(a_all) == 0:
                continue
            if max_anchor_rows_per_shard > 0 and len(a_all) > max_anchor_rows_per_shard:
                sub_a = full["sub_id"][a_all]
                # Reserve up to 35% of anchor budget for boundary rows in SUB_CITY_PRODUCTION & SUB_CITY_CITIZENS
                b_mask = np.zeros(len(a_all), dtype=bool)
                if mode in ("ss_conv", "both", "early_defense"):
                    b_mask |= (sub_a == SUB_CITY_PRODUCTION)
                if mode in ("early_growth", "both"):
                    b_mask |= (sub_a == SUB_CITY_CITIZENS)
                if mode in ("early_defense", "early_defense_purch"):
                    b_mask |= (sub_a == SUB_CITY_PURCHASE)
                b_rows = a_all[b_mask]
                o_rows = a_all[~b_mask]
                b_cap = min(len(b_rows), int(float(boundary_anchor_frac) * max_anchor_rows_per_shard))
                o_cap = min(len(o_rows), max_anchor_rows_per_shard - b_cap)
                chosen_a: List[np.ndarray] = []
                if b_cap > 0:
                    chosen_a.append(rng.choice(b_rows, size=b_cap, replace=False) if len(b_rows) > b_cap else b_rows)
                if o_cap > 0:
                    chosen_a.append(rng.choice(o_rows, size=o_cap, replace=False) if len(o_rows) > o_cap else o_rows)
                a_pick = np.sort(np.concatenate(chosen_a, axis=0))
            else:
                a_pick = a_all
            anchor_parts.append(_slice_dict(full, a_pick))

    targets = _concat_dicts(target_parts)
    if targets and max_target_rows_total > 0 and int(targets["sub_id"].shape[0]) > max_target_rows_total:
        keep = np.sort(rng.choice(int(targets["sub_id"].shape[0]), size=int(max_target_rows_total), replace=False))
        targets = _slice_dict(targets, keep)
    anchors = _concat_dicts(anchor_parts)
    return targets, anchors


@torch.no_grad()
def evaluate_surgical_holdout(
    student: PureCivFormer,
    init_model: PureCivFormer,
    val_targets: Dict[str, np.ndarray],
    val_anchors: Dict[str, np.ndarray],
    *,
    mode: str,
    device: torch.device,
    batch_size: int = 512,
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """Compute held-out surgical target conversion AND zero-collision retention metrics."""
    student.eval()
    init_model.eval()
    out: Dict[str, Any] = {"mode": mode}

    # 1. Target accuracy & breakdown
    n_t = int(val_targets["sub_id"].shape[0]) if val_targets else 0
    out["n_val_targets"] = n_t
    if n_t > 0:
        t_correct = 0
        ss_n = ss_ok = ap_n = ap_ok = eg_n = eg_ok = eg_starve = 0
        ed_prod_n = ed_prod_ok = ed_purch_n = ed_purch_ok = 0
        t_probs: List[float] = []
        for st in range(0, n_t, batch_size):
            idx = np.arange(st, min(n_t, st + batch_size))
            s_logits, cm = de._forward_logits_batch(student, val_targets, idx, device=device, use_bf16=use_bf16)
            s_masked = s_logits.float().masked_fill(~cm, -1e9)
            pred = s_masked.argmax(dim=-1).cpu().numpy()
            probs = F.softmax(s_masked, dim=-1)
            tgt = val_targets["surgical_target_idx"][idx]
            kind = val_targets["surgical_target_kind"][idx]
            tgt_t = torch.from_numpy(tgt).to(device=device, dtype=torch.long)
            p_tgt = probs.gather(-1, tgt_t.unsqueeze(-1)).squeeze(-1).cpu().numpy()
            t_probs.extend(p_tgt.tolist())
            hit = pred == tgt
            t_correct += int(hit.sum())
            m_ss = kind == 1
            m_ap = kind == 2
            m_eg = kind == 3
            m_edp = kind == 4
            m_edb = kind == 5
            ss_n += int(m_ss.sum())
            ss_ok += int((hit & m_ss).sum())
            ap_n += int(m_ap.sum())
            ap_ok += int((hit & m_ap).sum())
            eg_n += int(m_eg.sum())
            eg_ok += int((hit & m_eg).sum())
            eg_starve += int(((pred == 6) & m_eg).sum())
            ed_prod_n += int(m_edp.sum())
            ed_prod_ok += int((hit & m_edp).sum())
            ed_purch_n += int(m_edb.sum())
            ed_purch_ok += int((hit & m_edb).sum())

        out["target_top1_acc"] = round(t_correct / max(1, n_t), 5)
        out["target_mean_prob"] = round(float(np.mean(t_probs)), 5) if t_probs else 0.0
        if ss_n > 0:
            out["ss_only_n"] = ss_n
            out["ss_only_top1_acc"] = round(ss_ok / ss_n, 5)
        if ap_n > 0:
            out["apollo_only_n"] = ap_n
            out["apollo_only_top1_acc"] = round(ap_ok / ap_n, 5)
        if eg_n > 0:
            out["early_growth_n"] = eg_n
            out["early_growth_food_acc"] = round(eg_ok / eg_n, 5)
            out["early_growth_starve_rate"] = round(eg_starve / eg_n, 5)
        if ed_prod_n > 0:
            out["early_defense_prod_n"] = ed_prod_n
            out["early_defense_prod_acc"] = round(ed_prod_ok / ed_prod_n, 5)
        if ed_purch_n > 0:
            out["early_defense_purch_n"] = ed_purch_n
            out["early_defense_purch_acc"] = round(ed_purch_ok / ed_purch_n, 5)

    # 2. Anchor zero-collision retention across all non-target rows & critical boundaries
    n_a = int(val_anchors["sub_id"].shape[0]) if val_anchors else 0
    out["n_val_anchors"] = n_a
    if n_a > 0:
        kl_sum = 0.0
        agree_sum = 0
        thr_n = thr_ok = early_p_n = early_p_ok = 0
        peace_p_n = peace_p_ok = peace_b_n = peace_b_ok = 0
        st_cit_n = st_cit_ok = late_cit_n = late_cit_ok = 0
        for st in range(0, n_a, batch_size):
            idx = np.arange(st, min(n_a, st + batch_size))
            s_logits, cm = de._forward_logits_batch(student, val_anchors, idx, device=device, use_bf16=use_bf16)
            i_logits, _ = de._forward_logits_batch(init_model, val_anchors, idx, device=device, use_bf16=use_bf16)
            p_init = F.softmax(i_logits.float().masked_fill(~cm, -1e9), dim=-1)
            kl_row = de.compute_forward_kl_per_row(s_logits, p_init, cm)
            kl_sum += float(kl_row.sum().item())

            s_pred = s_logits.float().masked_fill(~cm, -1e9).argmax(dim=-1).cpu().numpy()
            i_pred = i_logits.float().masked_fill(~cm, -1e9).argmax(dim=-1).cpu().numpy()
            eq = s_pred == i_pred
            agree_sum += int(eq.sum())

            sub_b = val_anchors["sub_id"][idx]
            turn_b = val_anchors["turn"][idx]
            cf_b = val_anchors["cand_feat"][idx]
            cm_b = np.asarray(val_anchors["cand_mask"][idx], dtype=bool)

            # Boundary 1: Besieged & Peaceful SUB_CITY_PRODUCTION
            m_prod = sub_b == SUB_CITY_PRODUCTION
            if np.any(m_prod):
                has_thr = m_prod & (cf_b[:, 0, 15] > 0.5)
                thr_n += int(has_thr.sum())
                thr_ok += int((eq & has_thr).sum())
                m_pp = m_prod & (cf_b[:, 0, 15] <= 0.5)
                peace_p_n += int(m_pp.sum())
                peace_p_ok += int((eq & m_pp).sum())
                m_ep = m_prod & (turn_b < 140)
                early_p_n += int(m_ep.sum())
                early_p_ok += int((eq & m_ep).sum())

            # Boundary 1b: Peaceful SUB_CITY_PURCHASE (zero Faith-GS / peaceful gold collateral)
            m_purch = sub_b == SUB_CITY_PURCHASE
            if np.any(m_purch):
                any_thr_p = (cf_b[:, :, 7] > 0.5).any(axis=-1)
                m_pb = m_purch & (~any_thr_p)
                peace_b_n += int(m_pb.sum())
                peace_b_ok += int((eq & m_pb).sum())

            # Boundary 2: Settler/Threat SUB_CITY_CITIZENS & Late SUB_CITY_CITIZENS (>=T80)
            m_cit = sub_b == SUB_CITY_CITIZENS
            if np.any(m_cit) and cm_b.shape[1] > 6:
                m_st = m_cit & cm_b[:, 6] & (cf_b[:, 6, 0] > 0.80)
                st_cit_n += int(m_st.sum())
                st_cit_ok += int(((s_pred == 6) & m_st).sum())
                m_lc = m_cit & (turn_b >= 80)
                late_cit_n += int(m_lc.sum())
                late_cit_ok += int((eq & m_lc).sum())

        out["non_target_kl"] = round(kl_sum / max(1, n_a), 6)
        out["non_target_agree"] = round(agree_sum / max(1, n_a), 5)
        if thr_n > 0:
            out["threat_prod_n"] = thr_n
            out["threat_prod_agree"] = round(thr_ok / thr_n, 5)
        if peace_p_n > 0:
            out["peace_prod_n"] = peace_p_n
            out["peace_prod_agree"] = round(peace_p_ok / peace_p_n, 5)
        if peace_b_n > 0:
            out["peace_purch_n"] = peace_b_n
            out["peace_purch_agree"] = round(peace_b_ok / peace_b_n, 5)
        if early_p_n > 0:
            out["early_prod_n"] = early_p_n
            out["early_prod_agree"] = round(early_p_ok / early_p_n, 5)
        if st_cit_n > 0:
            out["settler_threat_cit_n"] = st_cit_n
            out["settler_threat_prod_retention"] = round(st_cit_ok / st_cit_n, 5)
        if late_cit_n > 0:
            out["late_cit_n"] = late_cit_n
            out["late_cit_agree"] = round(late_cit_ok / late_cit_n, 5)

    return out


def check_zero_collision_gate(ev: Dict[str, Any], *, mode: str) -> Dict[str, Any]:
    """Fail-closed offline gate verifying high surgical conversion AND near-zero collateral drift."""
    if mode not in ("ss_conv", "early_growth", "both", "early_defense", "early_defense_purch"):
        raise ValueError(f"Unsupported surgical mode: {mode!r}")
    floors = {"non_target_agree": 0.985}
    ceilings = {"non_target_kl": 0.006}
    if mode in ("ss_conv", "both"):
        floors.update(ss_only_top1_acc=0.90, threat_prod_agree=0.965, early_prod_agree=0.980)
    if mode in ("early_growth", "both"):
        floors.update(early_growth_food_acc=0.88, settler_threat_prod_retention=0.95, late_cit_agree=0.95)
        ceilings["early_growth_starve_rate"] = 0.05
    if mode == "early_defense":
        floors.update(early_defense_prod_acc=0.85, early_defense_purch_acc=0.85,
                      peace_prod_agree=0.980, peace_purch_agree=0.985)
    if mode == "early_defense_purch":
        floors.update(early_defense_purch_acc=0.88, peace_prod_agree=0.985, peace_purch_agree=0.985)

    # The evaluator omits a slice when its denominator is zero.
    reasons: List[str] = []
    for key in (*floors, *ceilings):
        value = ev.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            reasons.append(f"{key} missing or invalid: {value}")
        elif value < floors.get(key, 0.0):
            reasons.append(f"{key}={value}<{floors.get(key, 0.0)}")
        elif value > ceilings.get(key, 1.0):
            reasons.append(f"{key}={value}>{ceilings.get(key, 1.0)}")
    return {"passed": not reasons, "reasons": reasons}


def select_min_kl_safe_alpha(alpha_calib_table: Sequence[Dict[str, Any]], mode: str) -> float:
    """Minimize measured train-split KL, preferring rows with a safety margin.

    Fall back to the trained weights when no calibration point passes.
    The final holdout gate still applies in all cases.
    """
    passing = [r for r in alpha_calib_table if r["passed"] is True]
    if not passing:
        return 1.0

    def buffered(r: Dict[str, Any]) -> bool:
        if r["non_target_kl"] > 0.0048 or r["non_target_agree"] < 0.9875:
            return False
        if mode in ("ss_conv", "both") and r["ss_only_top1_acc"] < 0.935:
            return False
        if mode in ("early_growth", "both"):
            if r["early_growth_food_acc"] < 0.915 or r["early_growth_starve_rate"] > 0.035:
                return False
        if mode == "early_defense_purch":
            return r["early_defense_purch_acc"] >= 0.915
        if mode == "early_defense":
            return min(r["early_defense_prod_acc"], r["early_defense_purch_acc"]) >= 0.885
        return True

    pool = [r for r in passing if buffered(r)] or passing
    # Weight interpolation need not be monotone in output KL.
    return float(min(pool, key=lambda r: (r["non_target_kl"], r["alpha"]))["alpha"])


def apply_weight_interpolation(
    student: PureCivFormer,
    init_state_dict: Dict[str, torch.Tensor],
    trained_state_dict: Dict[str, torch.Tensor],
    alpha: float,
) -> None:
    """In-place linear weight interpolation theta(alpha) = (1 - alpha)*init + alpha*trained."""
    a = float(alpha)
    with torch.no_grad():
        for k, p in student.state_dict().items():
            if k in init_state_dict and k in trained_state_dict and p.is_floating_point():
                p.copy_((1.0 - a) * init_state_dict[k] + a * trained_state_dict[k])


def train_surgical_cf_distill(
    *,
    init_checkpoint: Path,
    shards_dir: Path,
    out_dir: Path,
    mode: str = "ss_conv",
    scope: str = "bridge_head",
    holdout_shards: int = 8,
    steps: int = 800,
    target_batch_size: int = 128,
    anchor_batch_size: int = 384,
    max_anchor_rows_per_shard: int = 8000,
    lr: float = 2.0e-4,
    trunk_lr: float = 1.5e-5,
    weight_decay: float = 1e-4,
    kl_coef: float = 2.5,
    target_ce_coef: float = 1.0,
    target_margin_cap: float = 0.0,
    boundary_anchor_frac: float = 0.35,
    label_smoothing: float = 0.02,
    min_rel_prod: float = 0.65,
    include_apollo: bool = True,
    resume_checkpoint: Optional[Path] = None,
    post_alpha_calibrate: bool = False,
    alpha_grid: Sequence[float] = (1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55),
    seed: int = 20261291,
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

    init_model = load_cvfc_binary(str(init_checkpoint)).to(device=device).eval()
    for p in init_model.parameters():
        p.requires_grad_(False)
    start_ckpt = resume_checkpoint if resume_checkpoint is not None else init_checkpoint
    student = load_cvfc_binary(str(start_ckpt)).to(device=device)
    bridge_params, trunk_params, n_train, n_total = de.configure_student_trainable_params(student, scope)

    param_groups: List[Dict[str, Any]] = []
    if bridge_params:
        param_groups.append({"params": bridge_params, "lr": float(lr)})
    if trunk_params:
        param_groups.append({"params": trunk_params, "lr": float(trunk_lr)})
    opt = torch.optim.AdamW(param_groups, weight_decay=float(weight_decay))

    t0 = time.time()
    tr_targets, tr_anchors = load_surgical_and_anchor_pools(
        train_shards,
        mode=mode,
        max_anchor_rows_per_shard=max_anchor_rows_per_shard,
        min_rel_prod=min_rel_prod,
        include_apollo=include_apollo,
        boundary_anchor_frac=boundary_anchor_frac,
        seed=seed,
    )
    va_targets, va_anchors = load_surgical_and_anchor_pools(
        val_shards,
        mode=mode,
        max_anchor_rows_per_shard=min(4000, max_anchor_rows_per_shard),
        min_rel_prod=min_rel_prod,
        include_apollo=include_apollo,
        boundary_anchor_frac=boundary_anchor_frac,
        seed=seed + 1000,
    )

    n_tr_t = int(tr_targets["sub_id"].shape[0]) if tr_targets else 0
    n_tr_a = int(tr_anchors["sub_id"].shape[0]) if tr_anchors else 0
    if n_tr_t < 16 or n_tr_a < 64:
        raise RuntimeError(f"Insufficient surgical/anchor rows: targets={n_tr_t}, anchors={n_tr_a}")

    print(
        f"[surgical-cf] mode={mode} scope={scope} trainable={n_train:,}/{n_total:,} "
        f"train_targets={n_tr_t:,} train_anchors={n_tr_a:,} "
        f"val_targets={int(va_targets['sub_id'].shape[0]) if va_targets else 0:,} "
        f"val_anchors={int(va_anchors['sub_id'].shape[0]) if va_anchors else 0:,} "
        f"openings={split_info}",
        flush=True,
    )

    baseline_val = evaluate_surgical_holdout(
        student, init_model, va_targets, va_anchors, mode=mode, device=device, use_bf16=use_bf16
    )
    print(f"[surgical-cf] BASELINE: {json.dumps(baseline_val)}", flush=True)

    rng = np.random.default_rng(int(seed))
    warmup = max(10, int(0.08 * int(steps)))
    eval_every = max(50, int(steps) // 4)
    history: List[Dict[str, Any]] = []

    loss_ce_acc = loss_kl_acc = 0.0
    for step in range(1, int(steps) + 1):
        student.train()
        if step <= warmup:
            lr_scale = float(step) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, int(steps) - warmup))
            lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        for pg, base_lr in zip(opt.param_groups, ([lr] if bridge_params else []) + ([trunk_lr] if trunk_params else [])):
            pg["lr"] = float(base_lr) * lr_scale

        t_idx = rng.integers(0, n_tr_t, size=min(int(target_batch_size), n_tr_t))
        a_idx = rng.integers(0, n_tr_a, size=min(int(anchor_batch_size), n_tr_a))

        # Surgical target loss: either margin-capped hinge (exact 0 grad once margin >= cap) or label-smoothed CE
        s_t_logits, cm_t = de._forward_logits_batch(student, tr_targets, t_idx, device=device, use_bf16=use_bf16)
        tgt_y = torch.from_numpy(tr_targets["surgical_target_idx"][t_idx]).to(device=device, dtype=torch.long)
        if float(target_margin_cap) > 0.0:
            ce_loss = compute_margin_hinge_loss(s_t_logits, cm_t, tgt_y, float(target_margin_cap))
        else:
            s_t_masked = s_t_logits.float().masked_fill(~cm_t, -1e9)
            logp_t = F.log_softmax(s_t_masked, dim=-1)
            nll_hard = -logp_t.gather(-1, tgt_y.unsqueeze(-1)).squeeze(-1)
            if label_smoothing > 0.0:
                n_valid = cm_t.float().sum(dim=-1).clamp(min=1.0)
                smooth_nll = -(logp_t.masked_fill(~cm_t, 0.0).sum(dim=-1) / n_valid)
                ce_loss = ((1.0 - float(label_smoothing)) * nll_hard + float(label_smoothing) * smooth_nll).mean()
            else:
                ce_loss = nll_hard.mean()

        # Tight Forward KL on anchor rows
        with torch.no_grad():
            i_a_logits, cm_a = de._forward_logits_batch(init_model, tr_anchors, a_idx, device=device, use_bf16=use_bf16)
            p_init_a = F.softmax(i_a_logits.float().masked_fill(~cm_a, -1e9), dim=-1)
        s_a_logits, _ = de._forward_logits_batch(student, tr_anchors, a_idx, device=device, use_bf16=use_bf16)
        kl_loss = de.compute_forward_kl_per_row(s_a_logits, p_init_a, cm_a).mean()

        loss = float(target_ce_coef) * ce_loss + float(kl_coef) * kl_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], max_norm=1.0)
        opt.step()

        loss_ce_acc += float(ce_loss.item())
        loss_kl_acc += float(kl_loss.item())

        if step % eval_every == 0 or step == int(steps):
            val_ev = evaluate_surgical_holdout(
                student, init_model, va_targets, va_anchors, mode=mode, device=device, use_bf16=use_bf16
            )
            gate = check_zero_collision_gate(val_ev, mode=mode)
            row = {
                "step": step,
                "elapsed_s": round(time.time() - t0, 1),
                "train_ce": round(loss_ce_acc / max(1, eval_every if step % eval_every == 0 else step % eval_every), 5),
                "train_kl": round(loss_kl_acc / max(1, eval_every if step % eval_every == 0 else step % eval_every), 5),
                "val": val_ev,
                "gate": gate,
            }
            loss_ce_acc = loss_kl_acc = 0.0
            history.append(row)
            print(
                f"[surgical-cf:{mode}] step={step}/{steps} ce={row['train_ce']:.4f} kl={row['train_kl']:.5f} "
                f"val_tgt={val_ev.get('target_top1_acc')} val_kl={val_ev.get('non_target_kl')} "
                f"val_agree={val_ev.get('non_target_agree')} gate={gate['passed']} ({row['elapsed_s']}s)",
                flush=True,
            )

    # Optional leak-free train-split quadratic-vs-linear weight interpolation calibration
    alpha_selected = 1.0
    alpha_calib_table: List[Dict[str, Any]] = []
    if post_alpha_calibrate:
        # Calibrate strictly on a subsample of TRAIN shards (NEVER val_shards -> zero holdout leakage!)
        calib_rng = np.random.default_rng(int(seed) + 777)
        ct_n = min(4000, n_tr_t)
        ca_n = min(16000, n_tr_a)
        ct_idx = np.sort(calib_rng.choice(n_tr_t, size=ct_n, replace=False)) if n_tr_t > ct_n else np.arange(n_tr_t)
        ca_idx = np.sort(calib_rng.choice(n_tr_a, size=ca_n, replace=False)) if n_tr_a > ca_n else np.arange(n_tr_a)
        calib_targets = _slice_dict(tr_targets, ct_idx)
        calib_anchors = _slice_dict(tr_anchors, ca_idx)

        init_sd = {k: v.detach().clone() for k, v in init_model.state_dict().items()}
        trained_sd = {k: v.detach().clone() for k, v in student.state_dict().items()}

        for a in alpha_grid:
            apply_weight_interpolation(student, init_sd, trained_sd, float(a))
            cev = evaluate_surgical_holdout(
                student, init_model, calib_targets, calib_anchors, mode=mode, device=device, use_bf16=use_bf16
            )
            cgate = check_zero_collision_gate(cev, mode=mode)
            cal_row: Dict[str, Any] = {
                "alpha": float(a),
                "passed": bool(cgate["passed"]),
                "reasons": list(cgate["reasons"]),
                "target_top1_acc": cev.get("target_top1_acc"),
                "non_target_kl": cev.get("non_target_kl"),
                "non_target_agree": cev.get("non_target_agree"),
            }
            for extra_k in (
                "ss_only_top1_acc",
                "early_growth_food_acc",
                "early_growth_starve_rate",
                "early_defense_prod_acc",
                "early_defense_purch_acc",
            ):
                if extra_k in cev:
                    cal_row[extra_k] = cev[extra_k]
            alpha_calib_table.append(cal_row)
            print(
                f"[surgical-cf:{mode}:alpha-calib] alpha={a:.2f} train_calib_pass={cgate['passed']} "
                f"tgt={cev.get('target_top1_acc')} kl={cev.get('non_target_kl')} agree={cev.get('non_target_agree')} "
                f"reasons={cgate['reasons']}",
                flush=True,
            )
        alpha_selected = select_min_kl_safe_alpha(alpha_calib_table, mode=mode)
        apply_weight_interpolation(student, init_sd, trained_sd, alpha_selected)
        print(f"[surgical-cf:{mode}:alpha-calib] SELECTED min-KL safe alpha={alpha_selected:.2f} (from train-calib only)", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_cvfc = out_dir / f"student_surgical_{mode}_{scope}.cvfc"
    with torch.no_grad():
        sq_delta = 0.0
        for (n_s, p_s), (_, p_i) in zip(student.named_parameters(), init_model.named_parameters()):
            if n_s.startswith("training_heads."):
                continue
            d = p_s.detach().float() - p_i.detach().float()
            sq_delta += float((d * d).sum().item())
        delta_l2 = round(math.sqrt(sq_delta), 6)

    # Evaluate final exported model ONCE on untouched 48-opening validation holdout
    if post_alpha_calibrate or int(steps) == 0:
        final_val = evaluate_surgical_holdout(
            student, init_model, va_targets, va_anchors, mode=mode, device=device, use_bf16=use_bf16
        )
    else:
        final_val = history[-1]["val"] if history else baseline_val
    final_gate = check_zero_collision_gate(final_val, mode=mode)
    export_cvfc_binary(student.eval().cpu(), str(out_cvfc))
    report = {
        "mode": mode,
        "scope": scope,
        "trainable_params": n_train,
        "total_params": n_total,
        "delta_l2_vs_init": delta_l2,
        "init_checkpoint": str(init_checkpoint),
        "resume_checkpoint": str(resume_checkpoint) if resume_checkpoint else None,
        "alpha_selected": alpha_selected,
        "alpha_calib_table": alpha_calib_table,
        "out_cvfc": str(out_cvfc),
        "split_info": split_info,
        "train_counts": {"targets": n_tr_t, "anchors": n_tr_a},
        "hyperparams": {
            "steps": int(steps),
            "target_batch_size": int(target_batch_size),
            "anchor_batch_size": int(anchor_batch_size),
            "lr": float(lr),
            "trunk_lr": float(trunk_lr),
            "kl_coef": float(kl_coef),
            "target_ce_coef": float(target_ce_coef),
            "target_margin_cap": float(target_margin_cap),
            "boundary_anchor_frac": float(boundary_anchor_frac),
            "label_smoothing": float(label_smoothing),
            "min_rel_prod": float(min_rel_prod),
            "include_apollo": bool(include_apollo),
            "post_alpha_calibrate": bool(post_alpha_calibrate),
            "seed": int(seed),
        },
        "baseline_val": baseline_val,
        "final_val": final_val,
        "zero_collision_gate": final_gate,
        "history": history,
    }
    (out_dir / "surgical_cf_eval.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Surgical Zero-Collision Counterfactual Distillation")
    ap.add_argument("--init-checkpoint", type=Path, required=True)
    ap.add_argument("--shards-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--mode",
        choices=("ss_conv", "early_growth", "both", "early_defense", "early_defense_purch"),
        default="ss_conv",
    )
    ap.add_argument("--scope", choices=("head", "bridge_head", "bridge_head_u1", "full_trunk"), default="bridge_head")
    ap.add_argument("--holdout-shards", type=int, default=8)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--target-batch-size", type=int, default=128)
    ap.add_argument("--anchor-batch-size", type=int, default=384)
    ap.add_argument("--max-anchor-rows-per-shard", type=int, default=8000)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--trunk-lr", type=float, default=1.5e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--kl-coef", type=float, default=2.5)
    ap.add_argument("--target-ce-coef", type=float, default=1.0)
    ap.add_argument("--target-margin-cap", type=float, default=0.0)
    ap.add_argument("--boundary-anchor-frac", type=float, default=0.35)
    ap.add_argument("--label-smoothing", type=float, default=0.02)
    ap.add_argument("--min-rel-prod", type=float, default=0.65)
    ap.add_argument("--no-apollo", action="store_true")
    ap.add_argument("--resume-checkpoint", type=Path, default=None)
    ap.add_argument("--post-alpha-calibrate", action="store_true")
    ap.add_argument("--seed", type=int, default=20261291)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    rep = train_surgical_cf_distill(
        init_checkpoint=args.init_checkpoint,
        shards_dir=args.shards_dir,
        out_dir=args.out_dir,
        mode=args.mode,
        scope=args.scope,
        holdout_shards=args.holdout_shards,
        steps=args.steps,
        target_batch_size=args.target_batch_size,
        anchor_batch_size=args.anchor_batch_size,
        max_anchor_rows_per_shard=args.max_anchor_rows_per_shard,
        lr=args.lr,
        trunk_lr=args.trunk_lr,
        weight_decay=args.weight_decay,
        kl_coef=args.kl_coef,
        target_ce_coef=args.target_ce_coef,
        target_margin_cap=args.target_margin_cap,
        boundary_anchor_frac=args.boundary_anchor_frac,
        label_smoothing=args.label_smoothing,
        min_rel_prod=args.min_rel_prod,
        include_apollo=not args.no_apollo,
        resume_checkpoint=args.resume_checkpoint,
        post_alpha_calibrate=args.post_alpha_calibrate,
        seed=args.seed,
        device_str=args.device,
    )
    print(json.dumps({"zero_collision_gate": rep["zero_collision_gate"], "final_val": rep["final_val"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
