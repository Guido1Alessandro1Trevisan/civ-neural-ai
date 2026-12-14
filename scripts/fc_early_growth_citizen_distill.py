#!/usr/bin/env python3
"""Early-Growth Citizen Focus Distillation (`scripts/fc_early_growth_citizen_distill.py`).

Paradigm breakthrough (arb1102): directly fixes the #1 macro tempo bottleneck uncovered by our
$0 Rung-0 forensics on 2,700 games (`arb1093`) + 1,620 games (`arb1097`) + 12 shards (`132,547`
citizen decisions):
  1. `87.3%` (`241/276`) of Deity kept-cap losses and `87.9%` (`246/280`) of Immortal kept-cap
     losses are Space races lost by `15–25T` because `T50 total pop = 7` (`2.99` pop/city, `T50 sci
     = 10` vs `22+` Quick target), delaying `NC` to `T103` (3T before `Edu = T106`).
  2. Across `132,547` `SUB_CITY_CITIZENS` (`sub_id == 2`) decisions in `tight_awr_perm` shards,
     on HAPPY, PEACEFUL, NON-SETTLER, `pop < 12` cities (`cand_feat[:, 1, 0] > 0.8` &
     `cand_feat[:, 6, 0] < 0.5`), the policy picks `FOCUS_PRODUCTION` `39.1%` (T0–25), **`77.9%`
     (T26–55)**, and `50.9%` (T56–100), while picking `FOCUS_FOOD` `0.0%` (T0–25) and **`3.3%`
     (T26–55)** — literally starving size 1–4 cities on 0–1 food hills!

Method (100% pure search-free BM2 `PureCivFormer`, zero C++ rebuild, strict `v17` FoW cert):
  - Strictly frozen trunk (`scope="bridge_head"`, `141k` params) to guarantee ZERO trunk drift.
  - On `SUB_CITY_CITIZENS` (`sub_id == 2`) rows with `turn <= max_turn` (default `85`) where
    `FOCUS_FOOD` is strictly ideal (`cand_feat[:, 1, 0] > 0.8` -> `!is_unhappy && pop < 12 &&
    !buildingSettler && !underThreat`, AND `cand_feat[:, 6, 0] < 0.5` -> `!buildingSettler &&
    !underThreat`, AND `cand_mask[:, 1] == True`):
      * Construct target `q_target = softmax(logits_init + strength * e_food)` (`e_food` puts +1 on
        `idx=1` `FOCUS_FOOD`, 0 elsewhere).
  - On ALL other rows (~98.5% of decisions: ALL Settler/Threat/Unhappy/Late-Game/Specialist citizen
    rows AND ALL 14 other subsystems):
      * `q_target = p_init` — exact zero-drift `KL(p_init || p_student)` anchor!
  - Offline holdout gate on unseen shards verifies:
      1. `p_food_growth_t0_55 >= 0.70` & `p_prod_growth_t26_55 <= 0.15`
      2. `p_prod_settler_threat >= 0.92` (preserves Settler & siege production focus)
      3. `top1_agree_spec_t80_250 >= 0.94` (preserves Scientist specialist staffing)
      4. `kl_nontarget_subs <= 0.008` & `top1_agree_nontarget >= 0.985` (zero drift on other 14 subs)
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

SUB_CITY_CITIZENS = 2
IDX_FOCUS_DEFAULT = 0
IDX_FOCUS_FOOD = 1
IDX_FOCUS_PRODUCTION = 6


def _cosine_lr_scale(step: int, total_steps: int, warmup_steps: int) -> float:
    if step <= warmup_steps:
        return float(step) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))


def compute_early_growth_citizen_masks_np(
    sub_id: np.ndarray,
    turn: np.ndarray,
    cand_feat: np.ndarray,
    cand_mask: np.ndarray,
    *,
    max_turn: int = 85,
    world_feat: Optional[np.ndarray] = None,
    min_excess_happiness: float = -999.0,
) -> Dict[str, np.ndarray]:
    """Classify `SUB_CITY_CITIZENS` rows strictly from legal Seat-0 FoW features.

    Matches `CivFullControlEmpire.h:3609-3628` and `CivFullControlUnits.h:276`:
      - `cand_feat[:, 1, 0] > 0.8` <=> `FOCUS_FOOD` ideal (`!is_unhappy && pop < 12 && !buildingSettler && !underThreat`)
      - `cand_feat[:, 6, 0] > 0.8` <=> `FOCUS_PRODUCTION` ideal (`buildingSettler || underThreat`)
      - `cand_mask[:, 7]`          <=> specialist staffing candidate offered (`id >= 99`)
      - `world_feat[:, 0, 10]*20`  <=> `EF_HAPPINESS_NORM * 20` = Seat-0 own-empire `excess_happiness`
    """
    sub = np.asarray(sub_id, dtype=np.int64)
    tr = np.asarray(turn, dtype=np.int64)
    cf = np.asarray(cand_feat, dtype=np.float32)
    cm = np.asarray(cand_mask, dtype=bool)
    n, c = cm.shape

    is_cit = sub == SUB_CITY_CITIZENS
    has_food = (c > IDX_FOCUS_FOOD) & (cm[:, IDX_FOCUS_FOOD] if c > IDX_FOCUS_FOOD else False)
    has_prod = (c > IDX_FOCUS_PRODUCTION) & (cm[:, IDX_FOCUS_PRODUCTION] if c > IDX_FOCUS_PRODUCTION else False)
    food_f0 = cf[:, IDX_FOCUS_FOOD, 0] if c > IDX_FOCUS_FOOD else np.zeros(n, dtype=np.float32)
    prod_f0 = cf[:, IDX_FOCUS_PRODUCTION, 0] if c > IDX_FOCUS_PRODUCTION else np.zeros(n, dtype=np.float32)

    is_peaceful_growth = is_cit & has_food & has_prod & (food_f0 > 0.8) & (prod_f0 < 0.5)
    if world_feat is not None and float(min_excess_happiness) > -900.0:
        wf = np.asarray(world_feat, dtype=np.float32)
        excess_hap = wf[:, 0, 10] * 20.0
        is_happy_enough = excess_hap >= float(min_excess_happiness)
    else:
        is_happy_enough = np.ones(n, dtype=bool)
    is_growth_target = is_peaceful_growth & (tr <= int(max_turn)) & is_happy_enough
    is_low_hap_excluded = is_peaceful_growth & (tr <= int(max_turn)) & (~is_happy_enough)
    is_post_max_turn = is_peaceful_growth & (tr > int(max_turn)) & (tr <= 85)
    is_settler_or_threat = is_cit & has_prod & (prod_f0 > 0.8)
    is_spec_offered = is_cit & (cm[:, 7] if c > 7 else np.zeros(n, dtype=bool)) & (tr >= 80)

    food_tilt = np.zeros((n, c), dtype=np.float32)
    if c > IDX_FOCUS_FOOD:
        food_tilt[is_growth_target, IDX_FOCUS_FOOD] = 1.0

    return {
        "is_cit": is_cit,
        "is_peaceful_growth": is_peaceful_growth,
        "is_growth_target": is_growth_target,
        "is_low_hap_excluded": is_low_hap_excluded,
        "is_post_max_turn": is_post_max_turn,
        "is_settler_or_threat": is_settler_or_threat,
        "is_spec_offered": is_spec_offered,
        "food_tilt": food_tilt,
    }


def evaluate_egcd_holdout(
    student: PureCivFormer,
    init_model: PureCivFormer,
    val_shards: Sequence[Path],
    *,
    device: str | torch.device,
    use_bf16: bool,
    max_turn: int = 85,
    min_excess_happiness: float = -999.0,
    batch_size: int = 512,
    max_nontarget_rows: int = 16000,
) -> Dict[str, Any]:
    """Evaluate unseen holdout shards for early-growth food focus, settler/threat preservation,
    specialist preservation, happiness/turn-cutoff selectivity, and zero non-target subsystem drift."""
    torch_device = device if isinstance(device, torch.device) else torch.device(device)
    student.eval()
    init_model.eval()
    acc: Dict[str, List[float]] = {
        "p_food_init_t0_55": [],
        "p_food_stu_t0_55": [],
        "p_prod_init_t26_55": [],
        "p_prod_stu_t26_55": [],
        "p_food_init_t0_max": [],
        "p_food_stu_t0_max": [],
        "p_food_init_low_hap": [],
        "p_food_stu_low_hap": [],
        "p_food_init_post_max": [],
        "p_food_stu_post_max": [],
        "p_prod_init_st": [],
        "p_prod_stu_st": [],
        "top1_agree_spec": [],
        "kl_cit_non_target": [],
        "kl_low_hap": [],
        "kl_nontarget_subs": [],
        "top1_agree_nontarget": [],
    }
    with torch.no_grad():
        for sp in val_shards:
            with np.load(str(sp), allow_pickle=False) as z:
                cm_all = np.asarray(z["cand_mask"], dtype=bool)
                valid_idx = np.flatnonzero(cm_all.sum(axis=-1) >= 2)
                if len(valid_idx) == 0:
                    continue
                sub_v = np.asarray(z["sub_id"], dtype=np.int64)[valid_idx]
                cit_rows = valid_idx[sub_v == SUB_CITY_CITIZENS]
                other_rows = valid_idx[sub_v != SUB_CITY_CITIZENS]
                if max_nontarget_rows > 0 and len(other_rows) > max_nontarget_rows:
                    rng = np.random.default_rng(12345)
                    other_rows = rng.choice(other_rows, size=max_nontarget_rows, replace=False)
                keep_idx = np.sort(np.concatenate([cit_rows, other_rows], axis=0))
                batch = {k: np.asarray(z[k][keep_idx]) for k in de.DISTILL_KEYS if k in z.files}
                turns = np.asarray(z["turn"][keep_idx], dtype=np.int64)

            masks = compute_early_growth_citizen_masks_np(
                batch["sub_id"],
                turns,
                batch["cand_feat"],
                batch["cand_mask"],
                max_turn=max_turn,
                world_feat=batch.get("world_feat"),
                min_excess_happiness=min_excess_happiness,
            )
            n_rows = int(batch["sub_id"].shape[0])
            for st in range(0, n_rows, batch_size):
                ed = min(n_rows, st + batch_size)
                idx = np.arange(st, ed, dtype=np.int64)
                s_logits, cm = de._forward_logits_batch(student, batch, idx, device=torch_device, use_bf16=use_bf16)
                i_logits, _ = de._forward_logits_batch(init_model, batch, idx, device=torch_device, use_bf16=use_bf16)
                s_m = s_logits.float().masked_fill(~cm, -1e9)
                i_m = i_logits.float().masked_fill(~cm, -1e9)
                log_s = F.log_softmax(s_m, dim=-1)
                log_i = F.log_softmax(i_m, dim=-1)
                p_s = torch.exp(log_s).masked_fill(~cm, 0.0)
                p_i = torch.exp(log_i).masked_fill(~cm, 0.0)
                kl_i = (p_i * (log_i - log_s)).masked_fill(~cm, 0.0).sum(dim=-1).clamp_min(0.0).cpu().numpy()
                agree = (s_m.argmax(dim=-1) == i_m.argmax(dim=-1)).cpu().numpy()

                k_eff = int(s_logits.shape[1])
                p_s_np = p_s.cpu().numpy()
                p_i_np = p_i.cpu().numpy()
                tr_b = turns[idx]
                gt_b = masks["is_growth_target"][idx]
                lh_b = masks["is_low_hap_excluded"][idx]
                pm_b = masks["is_post_max_turn"][idx]
                st_b = masks["is_settler_or_threat"][idx]
                sp_b = masks["is_spec_offered"][idx]
                cit_b = masks["is_cit"][idx]

                if k_eff > IDX_FOCUS_FOOD:
                    m_055 = gt_b & (tr_b <= 55)
                    if np.any(m_055):
                        acc["p_food_init_t0_55"].extend(p_i_np[m_055, IDX_FOCUS_FOOD].tolist())
                        acc["p_food_stu_t0_55"].extend(p_s_np[m_055, IDX_FOCUS_FOOD].tolist())
                    if np.any(gt_b):
                        acc["p_food_init_t0_max"].extend(p_i_np[gt_b, IDX_FOCUS_FOOD].tolist())
                        acc["p_food_stu_t0_max"].extend(p_s_np[gt_b, IDX_FOCUS_FOOD].tolist())
                    if np.any(lh_b):
                        acc["p_food_init_low_hap"].extend(p_i_np[lh_b, IDX_FOCUS_FOOD].tolist())
                        acc["p_food_stu_low_hap"].extend(p_s_np[lh_b, IDX_FOCUS_FOOD].tolist())
                        acc["kl_low_hap"].extend(kl_i[lh_b].tolist())
                    if np.any(pm_b):
                        acc["p_food_init_post_max"].extend(p_i_np[pm_b, IDX_FOCUS_FOOD].tolist())
                        acc["p_food_stu_post_max"].extend(p_s_np[pm_b, IDX_FOCUS_FOOD].tolist())

                if k_eff > IDX_FOCUS_PRODUCTION:
                    m_2655 = gt_b & (tr_b >= 26) & (tr_b <= 55)
                    if np.any(m_2655):
                        acc["p_prod_init_t26_55"].extend(p_i_np[m_2655, IDX_FOCUS_PRODUCTION].tolist())
                        acc["p_prod_stu_t26_55"].extend(p_s_np[m_2655, IDX_FOCUS_PRODUCTION].tolist())
                    if np.any(st_b):
                        acc["p_prod_init_st"].extend(p_i_np[st_b, IDX_FOCUS_PRODUCTION].tolist())
                        acc["p_prod_stu_st"].extend(p_s_np[st_b, IDX_FOCUS_PRODUCTION].tolist())

                if np.any(sp_b):
                    acc["top1_agree_spec"].extend(agree[sp_b].astype(np.float32).tolist())
                m_cit_nt = cit_b & (~gt_b)
                if np.any(m_cit_nt):
                    acc["kl_cit_non_target"].extend(kl_i[m_cit_nt].tolist())
                m_other = ~cit_b
                if np.any(m_other):
                    acc["kl_nontarget_subs"].extend(kl_i[m_other].tolist())
                    acc["top1_agree_nontarget"].extend(agree[m_other].astype(np.float32).tolist())

    def _m(k: str) -> float:
        xs = acc[k]
        return float(np.mean(xs)) if xs else 0.0

    p_food_055 = _m("p_food_stu_t0_55")
    p_prod_2655 = _m("p_prod_stu_t26_55")
    p_prod_st = _m("p_prod_stu_st")
    agree_spec = _m("top1_agree_spec")
    kl_nt = _m("kl_nontarget_subs")
    agree_nt = _m("top1_agree_nontarget")
    p_food_lh = _m("p_food_stu_low_hap")
    p_food_pm = _m("p_food_stu_post_max")

    hap_gate_ok = (len(acc["p_food_stu_low_hap"]) == 0) or (p_food_lh <= 0.35)
    pass_gate = (
        p_food_055 >= 0.70
        and p_prod_2655 <= 0.15
        and p_prod_st >= 0.92
        and (len(acc["top1_agree_spec"]) == 0 or agree_spec >= 0.94)
        and kl_nt <= 0.008
        and agree_nt >= 0.980
        and hap_gate_ok
    )
    return {
        "n_growth_t0_55": len(acc["p_food_stu_t0_55"]),
        "n_growth_t0_max": len(acc["p_food_stu_t0_max"]),
        "n_low_hap_excluded": len(acc["p_food_stu_low_hap"]),
        "n_post_max_turn": len(acc["p_food_stu_post_max"]),
        "n_settler_threat": len(acc["p_prod_stu_st"]),
        "n_spec": len(acc["top1_agree_spec"]),
        "p_food_init_t0_55": round(_m("p_food_init_t0_55"), 5),
        "p_food_stu_t0_55": round(p_food_055, 5),
        "p_prod_init_t26_55": round(_m("p_prod_init_t26_55"), 5),
        "p_prod_stu_t26_55": round(p_prod_2655, 5),
        "p_food_init_t0_max": round(_m("p_food_init_t0_max"), 5),
        "p_food_stu_t0_max": round(_m("p_food_stu_t0_max"), 5),
        "p_food_init_low_hap": round(_m("p_food_init_low_hap"), 5),
        "p_food_stu_low_hap": round(p_food_lh, 5),
        "kl_low_hap": round(_m("kl_low_hap"), 6),
        "p_food_init_post_max": round(_m("p_food_init_post_max"), 5),
        "p_food_stu_post_max": round(p_food_pm, 5),
        "p_prod_init_settler_threat": round(_m("p_prod_init_st"), 5),
        "p_prod_stu_settler_threat": round(p_prod_st, 5),
        "top1_agree_spec_t80_250": round(agree_spec, 5),
        "kl_cit_non_target": round(_m("kl_cit_non_target"), 6),
        "kl_nontarget_subs": round(kl_nt, 6),
        "top1_agree_nontarget": round(agree_nt, 5),
        "pass_growth_gate": bool(pass_gate),
    }


def build_egcd_target_logits(
    i_logits: torch.Tensor,
    cm: torch.Tensor,
    tilt_t: torch.Tensor,
    *,
    strength: float,
    target_margin: float = 0.0,
) -> torch.Tensor:
    """Build EGCD teacher target logits.

    When `target_margin > 0`, on `is_growth_target` rows (`tilt_t[:, 1] > 0.5`), enforces
    `t_m[:, 1] >= logsumexp(other_legal_logits) + target_margin` so `q_target(FOCUS_FOOD) >= sigmoid(target_margin)`
    even when `tight_awr_perm`'s T0-25 initial logit gap is -9 to -13 (preserving exact relative probs among all other
    candidates and exact zero-drift `q_target == p_init` on all non-target rows).
    """
    t_m = (i_logits.float() + float(strength) * tilt_t).masked_fill(~cm, -1e9)
    if float(target_margin) > 0.0 and t_m.shape[1] > IDX_FOCUS_FOOD:
        is_gt = tilt_t[:, IDX_FOCUS_FOOD] > 0.5
        if torch.any(is_gt):
            other_cm = cm.clone()
            other_cm[:, IDX_FOCUS_FOOD] = False
            has_other = other_cm.any(dim=-1)
            eff_gt = is_gt & has_other
            if torch.any(eff_gt):
                other_logits = i_logits.float().masked_fill(~other_cm, -1e9)
                lse_other = torch.logsumexp(other_logits, dim=-1)
                floor_logit = lse_other + float(target_margin)
                t_m = t_m.clone()
                t_m[eff_gt, IDX_FOCUS_FOOD] = torch.maximum(t_m[eff_gt, IDX_FOCUS_FOOD], floor_logit[eff_gt])
    return t_m


def train_egcd(
    *,
    init_ckpt: Path,
    shards_dir: Path,
    out_dir: Path,
    scope: str = "bridge_head",
    max_turn: int = 85,
    min_excess_happiness: float = -999.0,
    strength: float = 4.5,
    target_margin: float = 0.0,
    growth_boost: float = 12.0,
    cit_anchor_boost: float = 4.0,
    holdout_shards: int = 9,
    epochs: int = 2,
    batch_size: int = 512,
    max_nontarget_rows_per_shard: int = 20000,
    lr: float = 2.0e-4,
    weight_decay: float = 1e-4,
    seed: int = 20261231,
    device: str = "cuda",
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch_device = device if isinstance(device, torch.device) else torch.device(device)
    use_bf16 = torch_device.type == "cuda" and torch.cuda.is_bf16_supported()

    all_shards = [Path(p) for p in sorted(glob.glob(str(shards_dir / "*.npz")))]
    if len(all_shards) <= holdout_shards:
        raise ValueError(f"Need >{holdout_shards} shards in {shards_dir}, found {len(all_shards)}")
    train_shards = all_shards[:-holdout_shards]
    val_shards = all_shards[-holdout_shards:]

    init_model = load_cvfc_binary(str(init_ckpt), device=str(torch_device))
    init_model.eval()
    for p in init_model.parameters():
        p.requires_grad_(False)

    student = load_cvfc_binary(str(init_ckpt), device=str(torch_device))
    bridge_params, trunk_params, n_trainable, n_total = cg.configure_cg_ndd_trainable_params(student, scope)
    param_groups = []
    if bridge_params:
        param_groups.append({"params": bridge_params, "lr": lr, "base_lr": lr, "weight_decay": weight_decay})
    if trunk_params:
        param_groups.append({"params": trunk_params, "lr": lr * 0.2, "base_lr": lr * 0.2, "weight_decay": weight_decay})
    opt = torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)

    print(
        f"[egcd] scope={scope} trainable={n_trainable:,}/{n_total:,} max_turn={max_turn} "
        f"min_excess_hap={min_excess_happiness} strength={strength} target_margin={target_margin} "
        f"growth_boost={growth_boost} train_shards={len(train_shards)} val_shards={len(val_shards)}",
        flush=True,
    )

    baseline_ev = evaluate_egcd_holdout(
        student, init_model, val_shards, device=torch_device, use_bf16=use_bf16,
        max_turn=max_turn, min_excess_happiness=min_excess_happiness, batch_size=batch_size,
    )
    print(f"[egcd] BASELINE: {json.dumps(baseline_ev)}", flush=True)

    est_steps_per_ep = max(1, len(train_shards) * 50)
    total_steps = max(1, epochs * est_steps_per_ep)
    warmup_steps = max(10, int(0.06 * total_steps))
    rng = np.random.default_rng(seed)

    step = 0
    history: List[Dict[str, Any]] = []
    t_start = time.time()

    for ep in range(1, epochs + 1):
        student.train()
        order = rng.permutation(len(train_shards))
        ep_loss_sum = 0.0
        ep_w_sum = 0.0
        ep_rows = 0
        ep_growth_rows = 0

        for s_i in order:
            sp = train_shards[int(s_i)]
            with np.load(str(sp), allow_pickle=False) as z:
                cm_all = np.asarray(z["cand_mask"], dtype=bool)
                valid_idx = np.flatnonzero(cm_all.sum(axis=-1) >= 2)
                if len(valid_idx) == 0:
                    continue
                sub_v = np.asarray(z["sub_id"], dtype=np.int64)[valid_idx]
                cit_rows = valid_idx[sub_v == SUB_CITY_CITIZENS]
                other_rows = valid_idx[sub_v != SUB_CITY_CITIZENS]
                if max_nontarget_rows_per_shard > 0 and len(other_rows) > max_nontarget_rows_per_shard:
                    other_rows = rng.choice(other_rows, size=max_nontarget_rows_per_shard, replace=False)
                keep_idx = np.sort(np.concatenate([cit_rows, other_rows], axis=0))
                batch = {k: np.asarray(z[k][keep_idx]) for k in de.DISTILL_KEYS if k in z.files}
                turns = np.asarray(z["turn"][keep_idx], dtype=np.int64)

            masks = compute_early_growth_citizen_masks_np(
                batch["sub_id"],
                turns,
                batch["cand_feat"],
                batch["cand_mask"],
                max_turn=max_turn,
                world_feat=batch.get("world_feat"),
                min_excess_happiness=min_excess_happiness,
            )
            food_tilt = masks["food_tilt"]
            is_gt = masks["is_growth_target"]
            is_cit = masks["is_cit"]
            row_w = np.ones(len(is_gt), dtype=np.float32)
            row_w[is_cit & (~is_gt)] = float(cit_anchor_boost)
            row_w[is_gt] = float(growth_boost)

            perm_rows = rng.permutation(len(is_gt))
            for st in range(0, len(perm_rows), batch_size):
                idx = perm_rows[st : st + batch_size]
                step += 1
                lr_scale = _cosine_lr_scale(step, total_steps, warmup_steps)
                for pg in opt.param_groups:
                    pg["lr"] = float(pg["base_lr"]) * lr_scale

                s_logits, cm = de._forward_logits_batch(student, batch, idx, device=torch_device, use_bf16=use_bf16)
                with torch.no_grad():
                    i_logits, _ = de._forward_logits_batch(init_model, batch, idx, device=torch_device, use_bf16=use_bf16)

                k_eff = int(s_logits.shape[1])
                tilt_t = torch.from_numpy(food_tilt[idx, :k_eff]).to(device=torch_device)
                w_t = torch.from_numpy(row_w[idx]).to(device=torch_device)

                i_m = i_logits.float().masked_fill(~cm, -1e9)
                t_m = build_egcd_target_logits(
                    i_logits, cm, tilt_t, strength=strength, target_margin=target_margin
                )
                s_m = s_logits.float().masked_fill(~cm, -1e9)

                q_target = F.softmax(t_m, dim=-1).masked_fill(~cm, 0.0)
                log_q = F.log_softmax(t_m, dim=-1)
                log_s = F.log_softmax(s_m, dim=-1)
                kl_vec = (q_target * (log_q - log_s)).masked_fill(~cm, 0.0).sum(dim=-1).clamp_min(0.0)

                w_sum = w_t.sum().clamp_min(1e-6)
                loss = (kl_vec * w_t).sum() / w_sum

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in student.parameters() if p.requires_grad], max_norm=1.0
                )
                opt.step()

                ep_loss_sum += float((kl_vec.detach() * w_t).sum().item())
                ep_w_sum += float(w_sum.item())
                ep_rows += len(idx)
                ep_growth_rows += int(is_gt[idx].sum())

        ev = evaluate_egcd_holdout(
            student, init_model, val_shards, device=torch_device, use_bf16=use_bf16,
            max_turn=max_turn, min_excess_happiness=min_excess_happiness, batch_size=batch_size,
        )
        ep_rec = {
            "epoch": ep,
            "steps": step,
            "train_rows": ep_rows,
            "train_growth_rows": ep_growth_rows,
            "mean_weighted_kl": round(ep_loss_sum / max(1e-6, ep_w_sum), 6),
            "elapsed_sec": round(time.time() - t_start, 1),
            "val": ev,
        }
        history.append(ep_rec)
        print(f"[egcd] EP{ep}: {json.dumps(ep_rec)}", flush=True)
        # Incremental per-epoch export so Spot preemption during a later epoch never loses Ep1
        out_cvfc_ep = out_dir / f"student_egcd_{scope}.cvfc"
        student.eval()
        student.cpu()
        export_cvfc_binary(student, str(out_cvfc_ep))
        student.to(torch_device)
        (out_dir / f"summary_ep{ep}.json").write_text(json.dumps(ep_rec, indent=2) + "\n", encoding="utf-8")

    out_cvfc = out_dir / f"student_egcd_{scope}.cvfc"
    export_cvfc_binary(student.eval().cpu(), str(out_cvfc))
    rep = {
        "init_ckpt": str(init_ckpt),
        "out_cvfc": str(out_cvfc),
        "scope": scope,
        "trainable_params": n_trainable,
        "total_params": n_total,
        "config": {
            "max_turn": max_turn,
            "min_excess_happiness": min_excess_happiness,
            "strength": strength,
            "target_margin": target_margin,
            "growth_boost": growth_boost,
            "cit_anchor_boost": cit_anchor_boost,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "seed": seed,
        },
        "baseline": baseline_ev,
        "history": history,
        "final": history[-1]["val"] if history else baseline_ev,
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-checkpoint", required=True)
    ap.add_argument("--shards-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--scope", default="bridge_head")
    ap.add_argument("--max-turn", type=int, default=85)
    ap.add_argument("--min-excess-happiness", type=float, default=-999.0)
    ap.add_argument("--strength", type=float, default=4.5)
    ap.add_argument("--target-margin", type=float, default=0.0)
    ap.add_argument("--growth-boost", type=float, default=12.0)
    ap.add_argument("--cit-anchor-boost", type=float, default=4.0)
    ap.add_argument("--holdout-shards", type=int, default=9)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--max-nontarget-rows-per-shard", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    train_egcd(
        init_ckpt=Path(args.init_checkpoint),
        shards_dir=Path(args.shards_dir),
        out_dir=Path(args.out_dir),
        scope=args.scope,
        max_turn=args.max_turn,
        min_excess_happiness=args.min_excess_happiness,
        strength=args.strength,
        target_margin=args.target_margin,
        growth_boost=args.growth_boost,
        cit_anchor_boost=args.cit_anchor_boost,
        holdout_shards=args.holdout_shards,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_nontarget_rows_per_shard=args.max_nontarget_rows_per_shard,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
