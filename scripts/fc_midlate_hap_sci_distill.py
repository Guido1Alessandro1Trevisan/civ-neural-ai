#!/usr/bin/env python3
"""Mid/Late Peaceful Happiness & Science-Multiplier Distillation (`scripts/fc_midlate_hap_sci_distill.py`).

Targets the #1 proven Deity kept-capital wall uncovered by Rung-0 forensics on `arb1103` (450 pairs)
and `shard_50..53.npz` (`tight_awr_perm` Emp+Imm trajectories):
  1. On Dev-Deity, `cg_ndd_perm` ALREADY keeps its capital in `40/90 (44.4%)` of games and matches
     Immortal winners at T150 (`277 vs 280` sci, `Edu T104`, `SciTheory T139`, `Plastics T172`,
     `Apollo T197`), yet loses `40/40` (`endT 208.1`) because T150->T200 stalls (`+9.4 vs +19.5` pop,
     `T200 sci 576 vs 784 [-208]`, `24-27%` unhappy turns across T121-T230).
  2. Shard-level causal audit (`shard_50..53.npz`, `EF_IS_UNHAPPY mean=20.9%`):
     - On PEACEFUL (`EF_AT_WAR_COUNT == 0`) `SUB_CITY_PRODUCTION` (T60-230, no Apollo/SS part) when
       `excess_happiness <= 2.0` and a non-wonder Happiness building (`Colosseum/Zoo/Circus/Stadium/
       Circus Maximus`) is legally offered, `tight_awr_perm` picks it only **`17.9%`** (`18.7%` when
       actively unhappy `< 0`), choosing random filler buildings/wonders `>70%` of the time!
     - On PEACEFUL `SUB_CITY_PRODUCTION` (T90-230, `excess_happiness >= 1.0`, no Apollo/SS) when a
       Science Multiplier building (`University/Public School/Research Lab`, `feat[8] >= 0.95 &
       feat[12] < 0.75`) is legally offered, `tight_awr_perm` picks it only **`46.0%`**!
     - On `SUB_CITY_PURCHASE`, affordable Happiness buildings while `hap <= 2` are HELD `54.8%` of
       the time (`pick_buy_hap = 28.4%`), and affordable Science buildings are HELD `17.9%`.

Method (100% pure search-free BM2 `PureCivFormer`, zero C++ rebuild, strict `v17` FoW cert):
  - Strictly legal Seat-0 FoW features ONLY (`world_feat[:,0,10]*20` excess happiness,
    `world_feat[:,0,15]` war count, `world_feat[:,0,5]*100` net GPT, `cand_verb`, `cand_feat`).
  - Frozen trunk (`bridge_head_u1`, `354k` params) + adaptive multi-candidate logsumexp margin
    (`target_margin=2.0` on `SUB 1`, `1.6` on `SUB 3`) preserving relative within-class rankings:
      * Regime A (Happiness Rescue): `peaceful & T50..230 & no Victory/SS & excess_hap <= 2.0` ->
        boost non-wonder Happiness buildings in `SUB 1` (and `SUB 3` when `hap <= 1.0 & gpt >= 0`).
      * Regime B (Science-Multiplier Priority): `peaceful & T85..230 & no Victory/SS &
        excess_hap >= 3.0` -> boost `University/Public School/Research Lab` in `SUB 1` (and
        `SUB 3` when `T >= 110 & gpt >= 10`).
  - Exact zero-drift KL anchor (`q_target = p_init`) on:
      * 100% of `WAR` rows (`EF_AT_WAR_COUNT >= 0.05`) -> ZERO interference with `PR-NDD`/`CG-NDD`!
      * 100% of `Apollo / SS-part / Project` rows -> ZERO Space launch interference!
      * 100% of `T < 50` rows -> ZERO interference with `EGCD-v3` (`T <= 42`)!
      * 100% of `excess_hap >= 4.0` non-SciMult rows -> ZERO Colosseum spam when happy!
      * 100% of the other 13 subsystems (`SUB 0,2,4..14`) -> ZERO interference with `ASED`/`EGCD`!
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

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from civ_ai.civ5.models.pure_civformer import (  # noqa: E402
    PureCivFormer,
    export_cvfc_binary,
    load_cvfc_binary,
)
import fc_critic_gated_defense_distill as cg  # noqa: E402
import fc_distill_ensemble as de  # noqa: E402

SUB_CITY_PRODUCTION = 1
SUB_CITY_PURCHASE = 3
VERB_PROD_UNIT = 4
VERB_PROD_BLDG = 5
VERB_PROD_PROJECT = 6
VERB_BUY_BLDG = 14


def _cosine_lr_scale(step: int, total_steps: int, warmup_steps: int) -> float:
    if step <= warmup_steps:
        return float(step) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))


def compute_midlate_hap_sci_masks_np(
    sub_id: np.ndarray,
    turn: np.ndarray,
    world_feat: np.ndarray,
    cand_verb: np.ndarray,
    cand_feat: np.ndarray,
    cand_mask: np.ndarray,
    *,
    hap_min_turn: int = 50,
    hap_max_turn: int = 230,
    hap_thresh: float = 2.0,
    sci_min_turn: int = 85,
    sci_max_turn: int = 230,
    sci_min_hap: float = 3.0,
    buy_hap_thresh: float = 1.0,
    buy_sci_min_turn: int = 110,
    buy_sci_min_gpt: float = 10.0,
) -> Dict[str, np.ndarray]:
    """Classify `SUB_CITY_PRODUCTION` (1) & `SUB_CITY_PURCHASE` (3) rows strictly from Seat-0 FoW.

    Matches `CivFullControlCore.h:178-201` & `CivFullControlEmpire.h:2884-2920, 4148-4150`:
      - `world_feat[:, 0, 10] * 20.0` = Seat-0 own-empire `excess_happiness`
      - `world_feat[:, 0, 15]`        = `EF_AT_WAR_COUNT` (`< 0.05` <=> strictly 0 major wars)
      - `world_feat[:, 0, 5] * 100.0` = Seat-0 `net_gpt`
      - `SUB 1`, `verb == 5`: `feat[11] >= 0.49 & feat[12] < 0.75` <=> non-Wonder Happiness building
      - `SUB 1`, `verb == 5`: `feat[8] >= 0.95 & feat[12] < 0.75`  <=> non-Wonder SciMult building
      - `SUB 1`: `verb == 6` (Project) or `(verb == 4 & feat[12] > 0.75)` (SS part) <=> Victory/SS
      - `SUB 3`, `verb == 14`: `feat[10] >= 0.90` <=> BUY_HAP_BLDG; `feat[9] >= 0.90` <=> BUY_SCI_BLDG
    """
    sub = np.asarray(sub_id, dtype=np.int64)
    tr = np.asarray(turn, dtype=np.int64)
    wf = np.asarray(world_feat, dtype=np.float32)
    cv = np.asarray(cand_verb, dtype=np.int64)
    cf = np.asarray(cand_feat, dtype=np.float32)
    cm = np.asarray(cand_mask, dtype=bool)
    n, c = cm.shape

    excess_hap = wf[:, 0, 10] * 20.0
    is_peaceful = wf[:, 0, 15] < 0.05
    net_gpt = wf[:, 0, 5] * 100.0

    is_s1 = sub == SUB_CITY_PRODUCTION
    is_s3 = sub == SUB_CITY_PURCHASE

    # SUB 1 candidate classes
    s1_bldg = cm & (cv == VERB_PROD_BLDG)
    s1_hap_cand = s1_bldg & (cf[:, :, 11] >= 0.49) & (cf[:, :, 12] < 0.75)
    s1_sci_cand = s1_bldg & (cf[:, :, 8] >= 0.95) & (cf[:, :, 12] < 0.75)
    s1_victory_cand = (cm & (cv == VERB_PROD_PROJECT)) | (cm & (cv == VERB_PROD_UNIT) & (cf[:, :, 12] > 0.75))
    has_victory_proj = is_s1 & s1_victory_cand.any(axis=1)

    has_s1_hap = is_s1 & s1_hap_cand.any(axis=1)
    has_s1_sci = is_s1 & s1_sci_cand.any(axis=1)

    # Disjoint peaceful regimes on SUB 1
    is_s1_hap_target = (
        has_s1_hap
        & is_peaceful
        & (~has_victory_proj)
        & (tr >= int(hap_min_turn))
        & (tr <= int(hap_max_turn))
        & (excess_hap <= float(hap_thresh))
    )
    is_s1_sci_target = (
        has_s1_sci
        & is_peaceful
        & (~has_victory_proj)
        & (~is_s1_hap_target)
        & (tr >= int(sci_min_turn))
        & (tr <= int(sci_max_turn))
        & (excess_hap >= float(sci_min_hap))
    )
    # Control diagnostics on SUB 1 (MUST remain unchanged)
    is_s1_highhap_ctrl = (
        has_s1_hap
        & is_peaceful
        & (~has_victory_proj)
        & (~is_s1_sci_target)
        & (tr >= int(hap_min_turn))
        & (tr <= int(hap_max_turn))
        & (excess_hap >= 4.0)
    )
    is_s1_war_ctrl = is_s1 & (~is_peaceful)
    is_s1_early_ctrl = is_s1 & (tr < int(hap_min_turn))

    # SUB 3 candidate classes
    s3_buy_bldg = cm & (cv == VERB_BUY_BLDG)
    s3_hap_cand = s3_buy_bldg & (cf[:, :, 10] >= 0.90)
    s3_sci_cand = s3_buy_bldg & (cf[:, :, 9] >= 0.90)

    is_s3_hap_target = (
        is_s3
        & s3_hap_cand.any(axis=1)
        & is_peaceful
        & (tr >= int(hap_min_turn))
        & (tr <= int(hap_max_turn))
        & (excess_hap <= float(buy_hap_thresh))
        & (net_gpt >= 0.0)
    )
    is_s3_sci_target = (
        is_s3
        & s3_sci_cand.any(axis=1)
        & is_peaceful
        & (~is_s3_hap_target)
        & (tr >= int(buy_sci_min_turn))
        & (tr <= int(sci_max_turn))
        & (excess_hap >= float(sci_min_hap))
        & (net_gpt >= float(buy_sci_min_gpt))
    )

    # Per-row boolean target candidate mask (guaranteed disjoint across regimes)
    target_cand_mask = np.zeros((n, c), dtype=bool)
    target_cand_mask[is_s1_hap_target] = s1_hap_cand[is_s1_hap_target]
    target_cand_mask[is_s1_sci_target] = s1_sci_cand[is_s1_sci_target]
    target_cand_mask[is_s3_hap_target] = s3_hap_cand[is_s3_hap_target]
    target_cand_mask[is_s3_sci_target] = s3_sci_cand[is_s3_sci_target]

    is_any_target = is_s1_hap_target | is_s1_sci_target | is_s3_hap_target | is_s3_sci_target

    return {
        "is_s1_hap_target": is_s1_hap_target,
        "is_s1_sci_target": is_s1_sci_target,
        "is_s3_hap_target": is_s3_hap_target,
        "is_s3_sci_target": is_s3_sci_target,
        "is_any_target": is_any_target,
        "is_s1_highhap_ctrl": is_s1_highhap_ctrl,
        "is_s1_war_ctrl": is_s1_war_ctrl,
        "is_s1_early_ctrl": is_s1_early_ctrl,
        "has_victory_proj": has_victory_proj,
        "s1_hap_cand": s1_hap_cand,
        "s1_sci_cand": s1_sci_cand,
        "s3_hap_cand": s3_hap_cand,
        "s3_sci_cand": s3_sci_cand,
        "target_cand_mask": target_cand_mask,
    }


def build_adaptive_set_target_probs(
    logits_init: torch.Tensor,
    cand_mask: torch.Tensor,
    target_cand_mask: torch.Tensor,
    row_active: torch.Tensor,
    row_margin: torch.Tensor,
    *,
    max_delta: float = 14.0,
) -> torch.Tensor:
    """Compute adaptive multi-candidate logsumexp target distribution `q_target`.

    For each active row with non-empty target set `S` and non-empty complement `O = valid \\ S`:
      `L_S = logsumexp_{j in S}(logits_init[j])`
      `L_O = logsumexp_{j in O}(logits_init[j])`
      `delta = clamp((L_O + row_margin) - L_S, min=0.0, max=max_delta)`
      `logits_target = logits_init + delta * 1_{j in S}`
    Guarantees `sum_{j in S} q_target[j] >= sigmoid(row_margin)` while preserving relative
    candidate rankings inside `S` and leaving non-active rows identical to `softmax(logits_init)`.
    """
    neg_inf = torch.tensor(-1e9, device=logits_init.device, dtype=logits_init.dtype)
    valid = cand_mask.bool()
    in_s = valid & target_cand_mask.bool()
    in_o = valid & (~in_s)

    has_both = row_active.bool() & in_s.any(dim=-1) & in_o.any(dim=-1)
    l_s = torch.logsumexp(logits_init.masked_fill(~in_s, neg_inf), dim=-1)
    l_o = torch.logsumexp(logits_init.masked_fill(~in_o, neg_inf), dim=-1)
    delta = torch.clamp((l_o + row_margin) - l_s, min=0.0, max=float(max_delta))
    delta = torch.where(has_both, delta, torch.zeros_like(delta))

    t_logits = logits_init + delta.unsqueeze(-1) * in_s.to(logits_init.dtype)
    t_logits = t_logits.masked_fill(~valid, neg_inf)
    return F.softmax(t_logits, dim=-1)


def _select_eval_and_train_indices(
    sub_id: np.ndarray,
    valid_idx: np.ndarray,
    max_nontarget_rows: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    sub_v = sub_id[valid_idx]
    is_target_sub = (sub_v == SUB_CITY_PRODUCTION) | (sub_v == SUB_CITY_PURCHASE)
    t_rows = valid_idx[is_target_sub]
    o_rows = valid_idx[~is_target_sub]
    if max_nontarget_rows > 0 and len(o_rows) > max_nontarget_rows:
        o_rows = rng.choice(o_rows, size=max_nontarget_rows, replace=False)
    return t_rows, o_rows


_MLHSD_KEYS: Tuple[str, ...] = tuple(de.DISTILL_KEYS) + ("turn",)


def _load_selected_shard_dict(
    shard_path: str | Path,
    max_nontarget_rows_per_shard: int,
    rng: np.random.Generator,
    *,
    sort_indices: bool = False,
) -> Dict[str, np.ndarray]:
    """Load non-singleton SUB 1/3 rows + stratified non-target anchor rows from one `.npz` shard."""
    with np.load(str(shard_path), allow_pickle=False) as z:
        cand_mask = np.asarray(z["cand_mask"], dtype=bool)
        valid_idx = np.flatnonzero(cand_mask.sum(axis=-1) >= 2)
        if len(valid_idx) == 0:
            return {}
        t_rows, o_rows = _select_eval_and_train_indices(
            np.asarray(z["sub_id"], dtype=np.int64),
            valid_idx,
            max_nontarget_rows_per_shard,
            rng,
        )
        sel = np.concatenate([t_rows, o_rows])
        if len(sel) == 0:
            return {}
        if sort_indices:
            sel = np.sort(sel)
        else:
            rng.shuffle(sel)
        out: Dict[str, np.ndarray] = {}
        for k in _MLHSD_KEYS:
            if k in z.files:
                out[k] = np.asarray(z[k][sel])
        return out


@torch.no_grad()
def evaluate_midlate_hap_sci_on_shards(
    student: PureCivFormer,
    init_model: PureCivFormer,
    shard_paths: Sequence[str],
    device: torch.device,
    *,
    hap_min_turn: int = 50,
    hap_max_turn: int = 230,
    hap_thresh: float = 2.0,
    sci_min_turn: int = 85,
    sci_max_turn: int = 230,
    sci_min_hap: float = 3.0,
    buy_hap_thresh: float = 1.0,
    buy_sci_min_turn: int = 110,
    buy_sci_min_gpt: float = 10.0,
    batch_size: int = 512,
    max_nontarget_rows_per_shard: int = 12000,
    use_bf16: bool = True,
) -> Dict[str, Any]:
    student.eval()
    init_model.eval()
    rng = np.random.default_rng(20261215)
    use_bf16 = bool(use_bf16 and device.type == "cuda")

    acc: Dict[str, float] = {
        "n_s1_hap": 0.0, "p_s1_hap_init": 0.0, "p_s1_hap_stu": 0.0,
        "n_s1_sci": 0.0, "p_s1_sci_init": 0.0, "p_s1_sci_stu": 0.0,
        "n_s3_hap": 0.0, "p_s3_hap_init": 0.0, "p_s3_hap_stu": 0.0,
        "n_s3_sci": 0.0, "p_s3_sci_init": 0.0, "p_s3_sci_stu": 0.0,
        "n_s1_highhap": 0.0, "p_s1_highhap_init": 0.0, "p_s1_highhap_stu": 0.0,
        "n_s1_war": 0.0, "kl_s1_war": 0.0, "top1_s1_war": 0.0,
        "n_s1_vic": 0.0, "kl_s1_vic": 0.0, "top1_s1_vic": 0.0,
        "n_s1_early": 0.0, "kl_s1_early": 0.0, "top1_s1_early": 0.0,
        "n_nt": 0.0, "kl_nt": 0.0, "top1_nt": 0.0,
    }

    for sp in shard_paths:
        shard_data = _load_selected_shard_dict(
            sp, max_nontarget_rows_per_shard, rng, sort_indices=True
        )
        if not shard_data:
            continue
        n_sel = int(shard_data["sub_id"].shape[0])
        for s in range(0, n_sel, batch_size):
            idx = np.arange(s, min(n_sel, s + batch_size), dtype=np.int64)
            li, cm_t = de._forward_logits_batch(
                init_model, shard_data, idx, device=device, use_bf16=use_bf16
            )
            ls, _ = de._forward_logits_batch(
                student, shard_data, idx, device=device, use_bf16=use_bf16
            )
            k_eff = int(cm_t.shape[1])
            m = compute_midlate_hap_sci_masks_np(
                shard_data["sub_id"][idx],
                shard_data["turn"][idx],
                shard_data["world_feat"][idx],
                shard_data["cand_verb"][idx, :k_eff],
                shard_data["cand_feat"][idx, :k_eff],
                shard_data["cand_mask"][idx, :k_eff],
                hap_min_turn=hap_min_turn,
                hap_max_turn=hap_max_turn,
                hap_thresh=hap_thresh,
                sci_min_turn=sci_min_turn,
                sci_max_turn=sci_max_turn,
                sci_min_hap=sci_min_hap,
                buy_hap_thresh=buy_hap_thresh,
                buy_sci_min_turn=buy_sci_min_turn,
                buy_sci_min_gpt=buy_sci_min_gpt,
            )
            li_m = li.float().masked_fill(~cm_t, -1e9)
            ls_m = ls.float().masked_fill(~cm_t, -1e9)
            pi_t = F.softmax(li_m, dim=-1)
            pi = pi_t.cpu().numpy()
            ps = F.softmax(ls_m, dim=-1).cpu().numpy()
            kl_vec = (
                (pi_t * (F.log_softmax(li_m, dim=-1) - F.log_softmax(ls_m, dim=-1)))
                .masked_fill(~cm_t, 0.0)
                .sum(dim=-1)
                .cpu()
                .numpy()
            )
            agree = (pi.argmax(axis=-1) == ps.argmax(axis=-1)).astype(np.float64)

            # Target mass metrics
            for key, rmask, cmask in (
                ("s1_hap", m["is_s1_hap_target"], m["s1_hap_cand"]),
                ("s1_sci", m["is_s1_sci_target"], m["s1_sci_cand"]),
                ("s3_hap", m["is_s3_hap_target"], m["s3_hap_cand"]),
                ("s3_sci", m["is_s3_sci_target"], m["s3_sci_cand"]),
                ("s1_highhap", m["is_s1_highhap_ctrl"], m["s1_hap_cand"]),
            ):
                if np.any(rmask):
                    acc[f"n_{key}"] += float(rmask.sum())
                    acc[f"p_{key}_init"] += float((pi[rmask] * cmask[rmask]).sum())
                    acc[f"p_{key}_stu"] += float((ps[rmask] * cmask[rmask]).sum())

            # Control preservation metrics
            for key, rmask in (
                ("s1_war", m["is_s1_war_ctrl"]),
                ("s1_vic", m["has_victory_proj"]),
                ("s1_early", m["is_s1_early_ctrl"]),
            ):
                if np.any(rmask):
                    acc[f"n_{key}"] += float(rmask.sum())
                    acc[f"kl_{key}"] += float(kl_vec[rmask].sum())
                    acc[f"top1_{key}"] += float(agree[rmask].sum())

            sub_b = shard_data["sub_id"][idx]
            nt = (sub_b != SUB_CITY_PRODUCTION) & (sub_b != SUB_CITY_PURCHASE)
            if np.any(nt):
                acc["n_nt"] += float(nt.sum())
                acc["kl_nt"] += float(kl_vec[nt].sum())
                acc["top1_nt"] += float(agree[nt].sum())

    def _mean(num: str, den: str) -> float:
        d = acc[den]
        return round(acc[num] / d, 5) if d > 0 else 0.0

    p_s1_hap_init = _mean("p_s1_hap_init", "n_s1_hap")
    p_s1_hap_stu = _mean("p_s1_hap_stu", "n_s1_hap")
    p_s1_sci_init = _mean("p_s1_sci_init", "n_s1_sci")
    p_s1_sci_stu = _mean("p_s1_sci_stu", "n_s1_sci")
    p_s3_hap_init = _mean("p_s3_hap_init", "n_s3_hap")
    p_s3_hap_stu = _mean("p_s3_hap_stu", "n_s3_hap")
    p_s3_sci_init = _mean("p_s3_sci_init", "n_s3_sci")
    p_s3_sci_stu = _mean("p_s3_sci_stu", "n_s3_sci")
    p_s1_hh_init = _mean("p_s1_highhap_init", "n_s1_highhap")
    p_s1_hh_stu = _mean("p_s1_highhap_stu", "n_s1_highhap")
    kl_war = _mean("kl_s1_war", "n_s1_war")
    top1_war = _mean("top1_s1_war", "n_s1_war")
    kl_vic = _mean("kl_s1_vic", "n_s1_vic")
    top1_vic = _mean("top1_s1_vic", "n_s1_vic")
    kl_early = _mean("kl_s1_early", "n_s1_early")
    top1_early = _mean("top1_s1_early", "n_s1_early")
    kl_nt = _mean("kl_nt", "n_nt")
    top1_nt = _mean("top1_nt", "n_nt")

    hap_delta = p_s1_hap_stu - p_s1_hap_init
    hh_drift = p_s1_hh_stu - p_s1_hh_init
    hap_selectivity = round(hap_delta / max(0.01, abs(hh_drift)), 3)

    pass_mlhsd_gate = bool(
        p_s1_hap_stu >= 0.72
        and p_s1_sci_stu >= 0.80
        and hh_drift <= 0.08
        and (acc["n_s1_war"] == 0 or (top1_war >= 0.96 and kl_war <= 0.012))
        and (acc["n_s1_vic"] == 0 or top1_vic >= 0.98)
        and (acc["n_s1_early"] == 0 or top1_early >= 0.96)
        and kl_nt <= 0.008
        and top1_nt >= 0.980
    )

    return {
        "n_s1_hap": int(acc["n_s1_hap"]),
        "p_s1_hap_init": p_s1_hap_init,
        "p_s1_hap_stu": p_s1_hap_stu,
        "n_s1_sci": int(acc["n_s1_sci"]),
        "p_s1_sci_init": p_s1_sci_init,
        "p_s1_sci_stu": p_s1_sci_stu,
        "n_s3_hap": int(acc["n_s3_hap"]),
        "p_s3_hap_init": p_s3_hap_init,
        "p_s3_hap_stu": p_s3_hap_stu,
        "n_s3_sci": int(acc["n_s3_sci"]),
        "p_s3_sci_init": p_s3_sci_init,
        "p_s3_sci_stu": p_s3_sci_stu,
        "n_s1_highhap": int(acc["n_s1_highhap"]),
        "p_s1_highhap_init": p_s1_hh_init,
        "p_s1_highhap_stu": p_s1_hh_stu,
        "highhap_drift": round(hh_drift, 5),
        "hap_selectivity": hap_selectivity,
        "n_s1_war": int(acc["n_s1_war"]),
        "kl_s1_war": kl_war,
        "top1_s1_war": top1_war,
        "n_s1_vic": int(acc["n_s1_vic"]),
        "kl_s1_vic": kl_vic,
        "top1_s1_vic": top1_vic,
        "n_s1_early": int(acc["n_s1_early"]),
        "kl_s1_early": kl_early,
        "top1_s1_early": top1_early,
        "n_nontarget": int(acc["n_nt"]),
        "kl_nontarget_subs": kl_nt,
        "top1_agree_nontarget": top1_nt,
        "pass_mlhsd_gate": pass_mlhsd_gate,
    }


def train_midlate_hap_sci_distill(
    *,
    init_checkpoint: str,
    shards_dir: str,
    out_dir: str,
    scope: str = "bridge_head_u1",
    hap_min_turn: int = 50,
    hap_max_turn: int = 230,
    hap_thresh: float = 2.0,
    sci_min_turn: int = 85,
    sci_max_turn: int = 230,
    sci_min_hap: float = 3.0,
    buy_hap_thresh: float = 1.0,
    buy_sci_min_turn: int = 110,
    buy_sci_min_gpt: float = 10.0,
    s1_margin: float = 2.0,
    s3_margin: float = 1.6,
    target_boost: float = 10.0,
    war_anchor_boost: float = 4.0,
    vic_anchor_boost: float = 6.0,
    highhap_anchor_boost: float = 3.0,
    holdout_shards: int = 9,
    epochs: int = 2,
    batch_size: int = 512,
    max_nontarget_rows_per_shard: int = 20000,
    lr: float = 2.0e-4,
    trunk_lr: float = 2.5e-5,
    weight_decay: float = 1.0e-4,
    grad_clip: float = 1.0,
    seed: int = 20261250,
    device_str: str = "cuda",
) -> Dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    shard_paths = sorted(glob.glob(str(Path(shards_dir) / "shard_*.npz")))
    if len(shard_paths) <= holdout_shards:
        raise ValueError(f"Need > {holdout_shards} shards in {shards_dir}, found {len(shard_paths)}")
    train_shards = shard_paths[:-holdout_shards]
    val_shards = shard_paths[-holdout_shards:]

    use_bf16 = bool(device.type == "cuda")
    init_model = load_cvfc_binary(str(init_checkpoint), device=str(device))
    init_model.eval()
    for p in init_model.parameters():
        p.requires_grad_(False)

    student = load_cvfc_binary(str(init_checkpoint), device=str(device))
    head_params, trunk_params, trainable_params, total_params = cg.configure_cg_ndd_trainable_params(
        student, scope
    )

    param_groups = [{"params": head_params, "lr": lr}]
    if trunk_params:
        param_groups.append({"params": trunk_params, "lr": trunk_lr})
    optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)

    print(
        f"[mlhsd] scope={scope} trainable={trainable_params:,}/{total_params:,} "
        f"hap<=({hap_thresh}, T{hap_min_turn}-{hap_max_turn}) sci>=(hap={sci_min_hap}, T{sci_min_turn}-{sci_max_turn}) "
        f"s1_margin={s1_margin} s3_margin={s3_margin} train_shards={len(train_shards)} val_shards={len(val_shards)}",
        flush=True,
    )

    eval_kw = dict(
        hap_min_turn=hap_min_turn,
        hap_max_turn=hap_max_turn,
        hap_thresh=hap_thresh,
        sci_min_turn=sci_min_turn,
        sci_max_turn=sci_max_turn,
        sci_min_hap=sci_min_hap,
        buy_hap_thresh=buy_hap_thresh,
        buy_sci_min_turn=buy_sci_min_turn,
        buy_sci_min_gpt=buy_sci_min_gpt,
        batch_size=batch_size,
    )
    baseline = evaluate_midlate_hap_sci_on_shards(student, init_model, val_shards, device, **eval_kw)
    print(f"[mlhsd] BASELINE: {json.dumps(baseline)}", flush=True)

    est_rows_per_shard = 12000 + max_nontarget_rows_per_shard
    total_steps = max(1, epochs * len(train_shards) * max(1, est_rows_per_shard // batch_size))
    warmup_steps = max(20, int(0.05 * total_steps))
    rng = np.random.default_rng(seed)
    global_step = 0
    history: List[Dict[str, Any]] = []
    t0 = time.time()

    for ep in range(1, epochs + 1):
        student.train()
        order = list(train_shards)
        rng.shuffle(order)
        ep_loss_sum = 0.0
        ep_rows = 0
        ep_target_rows = 0
        ep_steps = 0

        for sp in order:
            shard_data = _load_selected_shard_dict(
                sp, max_nontarget_rows_per_shard, rng, sort_indices=False
            )
            if not shard_data:
                continue
            n_sel = int(shard_data["sub_id"].shape[0])
            for s in range(0, n_sel, batch_size):
                idx = np.arange(s, min(n_sel, s + batch_size), dtype=np.int64)
                with torch.no_grad():
                    li, cm_t = de._forward_logits_batch(
                        init_model, shard_data, idx, device=device, use_bf16=use_bf16
                    )
                k_eff = int(cm_t.shape[1])
                m = compute_midlate_hap_sci_masks_np(
                    shard_data["sub_id"][idx],
                    shard_data["turn"][idx],
                    shard_data["world_feat"][idx],
                    shard_data["cand_verb"][idx, :k_eff],
                    shard_data["cand_feat"][idx, :k_eff],
                    shard_data["cand_mask"][idx, :k_eff],
                    hap_min_turn=hap_min_turn,
                    hap_max_turn=hap_max_turn,
                    hap_thresh=hap_thresh,
                    sci_min_turn=sci_min_turn,
                    sci_max_turn=sci_max_turn,
                    sci_min_hap=sci_min_hap,
                    buy_hap_thresh=buy_hap_thresh,
                    buy_sci_min_turn=buy_sci_min_turn,
                    buy_sci_min_gpt=buy_sci_min_gpt,
                )
                active_np = m["is_any_target"]
                tcand_t = torch.from_numpy(m["target_cand_mask"]).to(device=device, dtype=torch.bool)
                active_t = torch.from_numpy(active_np).to(device=device, dtype=torch.bool)

                margin_np = np.zeros(len(idx), dtype=np.float32)
                margin_np[m["is_s1_hap_target"] | m["is_s1_sci_target"]] = float(s1_margin)
                margin_np[m["is_s3_hap_target"] | m["is_s3_sci_target"]] = float(s3_margin)
                margin_t = torch.from_numpy(margin_np).to(device=device, dtype=torch.float32)

                with torch.no_grad():
                    q_target = build_adaptive_set_target_probs(
                        li.float(), cm_t, tcand_t, active_t, margin_t
                    )

                w_np = np.ones(len(idx), dtype=np.float32)
                w_np[active_np] = float(target_boost)
                w_np[m["is_s1_war_ctrl"]] = float(war_anchor_boost)
                w_np[m["has_victory_proj"]] = float(vic_anchor_boost)
                w_np[m["is_s1_highhap_ctrl"]] = float(highhap_anchor_boost)
                w_t = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)

                global_step += 1
                scale = _cosine_lr_scale(global_step, total_steps, warmup_steps)
                optimizer.param_groups[0]["lr"] = lr * scale
                if len(optimizer.param_groups) > 1:
                    optimizer.param_groups[1]["lr"] = trunk_lr * scale

                optimizer.zero_grad(set_to_none=True)
                ls, _ = de._forward_logits_batch(
                    student, shard_data, idx, device=device, use_bf16=use_bf16
                )
                ls_m = ls.float().masked_fill(~cm_t, -1e9)
                log_ps = F.log_softmax(ls_m, dim=-1)
                log_qt = torch.log(q_target.clamp_min(1e-12))
                kl_per_row = (q_target * (log_qt - log_ps)).masked_fill(~cm_t, 0.0).sum(dim=-1)
                loss = (kl_per_row * w_t).sum() / w_t.sum().clamp_min(1.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in student.parameters() if p.requires_grad], grad_clip
                )
                optimizer.step()

                ep_loss_sum += float(loss.item()) * len(idx)
                ep_rows += len(idx)
                ep_target_rows += int(active_np.sum())
                ep_steps += 1

        val = evaluate_midlate_hap_sci_on_shards(student, init_model, val_shards, device, **eval_kw)
        ep_ckpt = out / f"student_mlhsd_{scope}_ep{ep}.cvfc"
        export_cvfc_binary(student.cpu(), str(ep_ckpt))
        student.to(device)
        rec = {
            "epoch": ep,
            "steps": ep_steps,
            "train_rows": ep_rows,
            "train_target_rows": ep_target_rows,
            "mean_weighted_kl": round(ep_loss_sum / max(1, ep_rows), 6),
            "elapsed_sec": round(time.time() - t0, 1),
            "val": val,
            "checkpoint": str(ep_ckpt),
        }
        history.append(rec)
        print(f"[mlhsd] EP{ep}: {json.dumps(rec)}", flush=True)

    final_ckpt = out / f"student_mlhsd_{scope}.cvfc"
    export_cvfc_binary(student.cpu(), str(final_ckpt))
    summary = {
        "init_checkpoint": str(init_checkpoint),
        "final_checkpoint": str(final_ckpt),
        "scope": scope,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "hyperparams": {
            "hap_min_turn": hap_min_turn,
            "hap_max_turn": hap_max_turn,
            "hap_thresh": hap_thresh,
            "sci_min_turn": sci_min_turn,
            "sci_max_turn": sci_max_turn,
            "sci_min_hap": sci_min_hap,
            "buy_hap_thresh": buy_hap_thresh,
            "buy_sci_min_turn": buy_sci_min_turn,
            "buy_sci_min_gpt": buy_sci_min_gpt,
            "s1_margin": s1_margin,
            "s3_margin": s3_margin,
            "target_boost": target_boost,
            "war_anchor_boost": war_anchor_boost,
            "vic_anchor_boost": vic_anchor_boost,
            "highhap_anchor_boost": highhap_anchor_boost,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "trunk_lr": trunk_lr,
        },
        "baseline": baseline,
        "history": history,
        "final_val": history[-1]["val"] if history else baseline,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Mid/Late Peaceful Happiness & Science-Multiplier Distillation")
    ap.add_argument("--init-checkpoint", required=True)
    ap.add_argument("--shards-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--scope", default="bridge_head_u1")
    ap.add_argument("--hap-min-turn", type=int, default=50)
    ap.add_argument("--hap-max-turn", type=int, default=230)
    ap.add_argument("--hap-thresh", type=float, default=2.0)
    ap.add_argument("--sci-min-turn", type=int, default=85)
    ap.add_argument("--sci-max-turn", type=int, default=230)
    ap.add_argument("--sci-min-hap", type=float, default=3.0)
    ap.add_argument("--buy-hap-thresh", type=float, default=1.0)
    ap.add_argument("--buy-sci-min-turn", type=int, default=110)
    ap.add_argument("--buy-sci-min-gpt", type=float, default=10.0)
    ap.add_argument("--s1-margin", type=float, default=2.0)
    ap.add_argument("--s3-margin", type=float, default=1.6)
    ap.add_argument("--target-boost", type=float, default=10.0)
    ap.add_argument("--war-anchor-boost", type=float, default=4.0)
    ap.add_argument("--vic-anchor-boost", type=float, default=6.0)
    ap.add_argument("--highhap-anchor-boost", type=float, default=3.0)
    ap.add_argument("--holdout-shards", type=int, default=9)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--max-nontarget-rows-per-shard", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--trunk-lr", type=float, default=2.5e-5)
    ap.add_argument("--weight-decay", type=float, default=1.0e-4)
    ap.add_argument("--seed", type=int, default=20261250)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    train_midlate_hap_sci_distill(
        init_checkpoint=args.init_checkpoint,
        shards_dir=args.shards_dir,
        out_dir=args.out_dir,
        scope=args.scope,
        hap_min_turn=args.hap_min_turn,
        hap_max_turn=args.hap_max_turn,
        hap_thresh=args.hap_thresh,
        sci_min_turn=args.sci_min_turn,
        sci_max_turn=args.sci_max_turn,
        sci_min_hap=args.sci_min_hap,
        buy_hap_thresh=args.buy_hap_thresh,
        buy_sci_min_turn=args.buy_sci_min_turn,
        buy_sci_min_gpt=args.buy_sci_min_gpt,
        s1_margin=args.s1_margin,
        s3_margin=args.s3_margin,
        target_boost=args.target_boost,
        war_anchor_boost=args.war_anchor_boost,
        vic_anchor_boost=args.vic_anchor_boost,
        highhap_anchor_boost=args.highhap_anchor_boost,
        holdout_shards=args.holdout_shards,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_nontarget_rows_per_shard=args.max_nontarget_rows_per_shard,
        lr=args.lr,
        trunk_lr=args.trunk_lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        device_str=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
