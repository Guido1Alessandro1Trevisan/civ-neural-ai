#!/usr/bin/env python3
"""Anti-Suicide-Embarkation & Naval Survival Distillation (`scripts/fc_anti_suicide_embark_distill.py`).

Rung-0 causal breakthrough (`arb1107`): directly fixes Failure Mode #2 (`embarked_naval_bleed = 36.74%`
of ALL losses in `runs/arb1106_r0_triage/triage_tight_arb1097_540.json`), uncovered by our `$0` forensic
audit on `arb1097` (`540` games) + `18` Emp+Imm shards (`1,192,038` `SUB_UNIT_ORDER` decisions):
  1. On `arb1097`, `tight_awr_perm` has POSITIVE naval combat K/D (`1.36` Emp Arch, `1.24` Imm Arch),
     yet collapses to `0.67 / 0.56` overall K/D because it loses **`7.51` embarked land units/game**
     on Emperor Archipelago (`40.0%` of all combat losses!), **`5.58/g`** on Immortal Archipelago
     (`1.0/g` in wins vs **`5.9/g`** in losses — a 6x gap!), `3.25/g` on Continents, and `1.90/g` on
     Pangaea.
  2. Across `12` Emp+Imm shards (`~96` games), `SUB_UNIT_ORDER` (`sub_id == 11`, `ACT_MOVE` `verb == 60`):
     - Land units safely on land (`act_feat[:, 10] < 0.5`) embark into threatened water
       (`cand_feat[:, :, 10] > 0.5` & `cand_feat[:, :, 1] >= 0.5`) **`7.92%`** of the time (`0.5<=t<1`
       — HIGHER than peaceful `t==0` water `6.85%`!) and **`3.25%`** into lethal `t>=1.0` fire
       (`1,540` land->water threatened embarkations across 12 shards).
     - Already-embarked units (`act_feat[:, 10] > 0.5`) sail directly into `0.5<=t<1` water **`27.21%`**
       (`2,457`x) and lethal `t>=1.0` water **`16.61%`** (`1,261`x)!

Method (100% pure search-free BM2 `PureCivFormer`, zero C++ rebuild, strict `v17` FoW cert):
  - Strictly frozen trunk (`scope="bridge_head"`, `141k` params) to guarantee ZERO trunk drift.
  - Operates strictly on legal Seat-0 FoW features matching `CivFullControlUnits.h:456,5887-5921`:
      * `act_feat[:, 10] > 0.5`       <=> `bCurEmbarked` (`pU->isEmbarked()`)
      * `cand_verb == 60`             <=> `ACT_MOVE` (never touches amphibious attacks `verb=44`!)
      * `cand_feat[:, :, 10] > 0.5`   <=> `bWillEmbark` (moving onto water as land unit / staying embarked)
      * `cand_feat[:, :, 1]`          <=> `hexThreatNorm` (`>= 1.0` lethal vs unit's embarked defense)
      * `cand_feat[:, :, 2]`          <=> `curThreatNorm`
  - Target rows (`SUB_UNIT_ORDER == 11`):
      1. Threatened embarkation move (`verb == 60`, `bWillEmbark > 0.5`, `hexThreatNorm >= min_threat`)
         is offered AND at least one safer non-threatened-embark alternative exists:
         suppress threatened embark candidates by `-strength * mult * clip(base + hexThreatNorm, base, 2.5)`
         (`mult=1.25, base=0.6` for land->water; `mult=1.00, base=0.5` for already-embarked).
      2. Already-embarked unit currently under threat (`bCurEmbarked`, `curThreatNorm >= 0.5`) with a
         safe disembark move (`verb == 60`, `bWillEmbark < 0.5`, `hexThreatNorm < 0.5`):
         boost safe disembark candidates by `+0.50 * strength`.
  - Exact Zero-Drift Anchor: exact `KL(p_init || p_student)` on ALL 14 other subsystems AND ALL safe
    `SUB_UNIT_ORDER` rows (including peaceful `hexThreatNorm == 0` embarkation for island expansion,
    plus all land/naval attacks!).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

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

SUB_UNIT_ORDER = 11
VERB_ACT_MOVE = 60
ACT_FEAT_CUR_EMBARKED = 10
CAND_FEAT_HEX_THREAT = 1
CAND_FEAT_CUR_THREAT = 2
CAND_FEAT_WILL_EMBARK = 10


def _cosine_lr_scale(step: int, total_steps: int, warmup_steps: int) -> float:
    if step <= warmup_steps:
        return float(step) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))


def compute_anti_suicide_embark_masks_np(
    sub_id: np.ndarray,
    act_feat: np.ndarray,
    cand_verb: np.ndarray,
    cand_feat: np.ndarray,
    cand_mask: np.ndarray,
    *,
    min_threat: float = 0.25,
) -> Dict[str, np.ndarray]:
    """Compute exact FoW-legal anti-suicide-embarkation logit tilts and diagnostic masks.

    Matches `CivFullControlUnits.h:456` (`act_feat[10] = isEmbarked`) and
    `CivFullControlUnits.h:5887-5920` (`cand_feat[1] = hexThreatNorm`,
    `cand_feat[2] = curThreatNorm`, `cand_feat[10] = bWillEmbark`, `verb == 60 = ACT_MOVE`).
    """
    sub = np.asarray(sub_id, dtype=np.int64)
    af = np.asarray(act_feat, dtype=np.float32)
    cv = np.asarray(cand_verb, dtype=np.int64)
    cf = np.asarray(cand_feat, dtype=np.float32)
    cm = np.asarray(cand_mask, dtype=bool)
    n, c = cm.shape

    is_u11 = sub == SUB_UNIT_ORDER
    cur_emb = (af[:, ACT_FEAT_CUR_EMBARKED] > 0.5) if af.shape[1] > ACT_FEAT_CUR_EMBARKED else np.zeros(n, dtype=bool)
    is_move = cm & (cv == VERB_ACT_MOVE) & is_u11[:, None]
    will_emb = cf[:, :, CAND_FEAT_WILL_EMBARK] > 0.5
    hex_threat = cf[:, :, CAND_FEAT_HEX_THREAT]
    cur_threat = cf[:, :, CAND_FEAT_CUR_THREAT]

    is_move_emb = is_move & will_emb
    is_threat_emb = is_move_emb & (hex_threat >= float(min_threat))
    is_safe_emb = is_move_emb & (hex_threat < 1e-4)

    # Only suppress threatened embarkation when at least one safer alternative exists
    has_non_threat_emb_alt = (cm & (~is_threat_emb)).any(axis=1)
    row_has_threat_emb = is_u11 & is_threat_emb.any(axis=1) & has_non_threat_emb_alt

    # Safe disembark escape for already-embarked units currently under threat
    row_cur_threat_high = (is_move & (cur_threat >= 0.5)).any(axis=1)
    is_safe_disembark = is_move & (~will_emb) & (hex_threat < 0.5) & (cur_emb & row_cur_threat_high)[:, None]
    row_has_safe_disembark = is_u11 & is_safe_disembark.any(axis=1)

    is_target = row_has_threat_emb | row_has_safe_disembark

    tilt = np.zeros((n, c), dtype=np.float32)
    if np.any(row_has_threat_emb):
        # Land->water suicide embarkation penalty (-1.25x)
        m_land_te = is_threat_emb & (row_has_threat_emb & (~cur_emb))[:, None]
        if np.any(m_land_te):
            tilt[m_land_te] = -1.25 * np.clip(0.6 + hex_threat[m_land_te], 0.6, 2.5)
        # Already-embarked sailing into threatened water (-1.0x)
        m_emb_te = is_threat_emb & (row_has_threat_emb & cur_emb)[:, None]
        if np.any(m_emb_te):
            tilt[m_emb_te] = -1.00 * np.clip(0.5 + hex_threat[m_emb_te], 0.5, 2.5)

    if np.any(row_has_safe_disembark):
        tilt[is_safe_disembark] += 0.50

    # Diagnostic masks for holdout evaluation
    is_land_threat_emb_row = is_u11 & (~cur_emb) & (is_move_emb & (hex_threat >= 0.5)).any(axis=1) & has_non_threat_emb_alt
    is_emb_lethal_row = is_u11 & cur_emb & (is_move_emb & (hex_threat >= 1.0)).any(axis=1) & has_non_threat_emb_alt
    is_peaceful_emb_row = is_u11 & (~cur_emb) & is_safe_emb.any(axis=1) & (~is_target)
    is_combat_attack_row = is_u11 & (~is_target) & (cm & ((cv == 44) | (cv == 45) | (cv == 46) | (cv == 47))).any(axis=1)

    return {
        "is_u11": is_u11,
        "cur_emb": cur_emb,
        "is_threat_emb_cand": is_threat_emb,
        "is_safe_emb_cand": is_safe_emb,
        "is_safe_disembark_cand": is_safe_disembark,
        "is_target": is_target,
        "is_land_threat_emb_row": is_land_threat_emb_row,
        "is_emb_lethal_row": is_emb_lethal_row,
        "is_peaceful_emb_row": is_peaceful_emb_row,
        "is_combat_attack_row": is_combat_attack_row,
        "tilt": tilt,
    }


def evaluate_ased_holdout(
    student: PureCivFormer,
    init_model: PureCivFormer,
    val_shards: Sequence[Path],
    *,
    device: str | torch.device,
    use_bf16: bool,
    min_threat: float = 0.25,
    batch_size: int = 512,
    max_nontarget_rows: int = 16000,
) -> Dict[str, Any]:
    """Evaluate unseen holdout shards for threatened-embark suppression, peaceful embark preservation,
    combat-attack preservation, and zero non-target subsystem drift."""
    torch_device = device if isinstance(device, torch.device) else torch.device(device)
    student.eval()
    init_model.eval()
    acc: Dict[str, List[float]] = {
        "p_land_te_init": [],
        "p_land_te_stu": [],
        "p_emb_lethal_init": [],
        "p_emb_lethal_stu": [],
        "p_safe_disemb_init": [],
        "p_safe_disemb_stu": [],
        "p_peace_emb_init": [],
        "p_peace_emb_stu": [],
        "top1_agree_attacks": [],
        "kl_u11_non_target": [],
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
                u11_rows = valid_idx[sub_v == SUB_UNIT_ORDER]
                other_rows = valid_idx[sub_v != SUB_UNIT_ORDER]
                if max_nontarget_rows > 0 and len(other_rows) > max_nontarget_rows:
                    rng = np.random.default_rng(12345)
                    other_rows = rng.choice(other_rows, size=max_nontarget_rows, replace=False)
                # Keep ALL target SUB_UNIT_ORDER rows + subsample safe u11 rows if huge
                keep_idx = np.sort(np.concatenate([u11_rows, other_rows], axis=0))
                batch = {k: np.asarray(z[k][keep_idx]) for k in de.DISTILL_KEYS if k in z.files}

            masks = compute_anti_suicide_embark_masks_np(
                batch["sub_id"],
                batch["act_feat"],
                batch["cand_verb"],
                batch["cand_feat"],
                batch["cand_mask"],
                min_threat=min_threat,
            )
            # Subsample safe non-target u11 rows in holdout eval to keep eval fast (<30s) while keeping 100% of targets
            u11_safe_idx = np.flatnonzero(masks["is_u11"] & (~masks["is_target"]))
            if max_nontarget_rows > 0 and len(u11_safe_idx) > max_nontarget_rows:
                rng2 = np.random.default_rng(54321)
                keep_safe = set(rng2.choice(u11_safe_idx, size=max_nontarget_rows, replace=False).tolist())
                eval_idx = np.array(
                    [i for i in range(len(batch["sub_id"])) if (not masks["is_u11"][i]) or masks["is_target"][i] or (i in keep_safe)],
                    dtype=np.int64,
                )
            else:
                eval_idx = np.arange(len(batch["sub_id"]), dtype=np.int64)

            for st in range(0, len(eval_idx), batch_size):
                idx = eval_idx[st : st + batch_size]
                s_logits, cm = de._forward_logits_batch(student, batch, idx, device=torch_device, use_bf16=use_bf16)
                i_logits, _ = de._forward_logits_batch(init_model, batch, idx, device=torch_device, use_bf16=use_bf16)
                s_m = s_logits.float().masked_fill(~cm, -1e9)
                i_m = i_logits.float().masked_fill(~cm, -1e9)
                log_s = F.log_softmax(s_m, dim=-1)
                log_i = F.log_softmax(i_m, dim=-1)
                p_s = torch.exp(log_s).masked_fill(~cm, 0.0).cpu().numpy()
                p_i = torch.exp(log_i).masked_fill(~cm, 0.0).cpu().numpy()
                kl_i = (
                    (torch.exp(log_i) * (log_i - log_s)).masked_fill(~cm, 0.0).sum(dim=-1).clamp_min(0.0).cpu().numpy()
                )
                agree = (s_m.argmax(dim=-1) == i_m.argmax(dim=-1)).cpu().numpy()

                k_eff = int(s_logits.shape[1])
                te_cand = masks["is_threat_emb_cand"][idx, :k_eff]
                se_cand = masks["is_safe_emb_cand"][idx, :k_eff]
                sd_cand = masks["is_safe_disembark_cand"][idx, :k_eff]
                cf_ht = np.asarray(batch["cand_feat"][idx, :k_eff, CAND_FEAT_HEX_THREAT], dtype=np.float32)

                m_lte = masks["is_land_threat_emb_row"][idx]
                if np.any(m_lte):
                    te50 = te_cand[m_lte] & (cf_ht[m_lte] >= 0.5)
                    acc["p_land_te_init"].extend((p_i[m_lte] * te50).sum(axis=-1).tolist())
                    acc["p_land_te_stu"].extend((p_s[m_lte] * te50).sum(axis=-1).tolist())

                m_el = masks["is_emb_lethal_row"][idx]
                if np.any(m_el):
                    te100 = te_cand[m_el] & (cf_ht[m_el] >= 1.0)
                    acc["p_emb_lethal_init"].extend((p_i[m_el] * te100).sum(axis=-1).tolist())
                    acc["p_emb_lethal_stu"].extend((p_s[m_el] * te100).sum(axis=-1).tolist())

                m_sd = sd_cand.any(axis=1)
                if np.any(m_sd):
                    acc["p_safe_disemb_init"].extend((p_i[m_sd] * sd_cand[m_sd]).sum(axis=-1).tolist())
                    acc["p_safe_disemb_stu"].extend((p_s[m_sd] * sd_cand[m_sd]).sum(axis=-1).tolist())

                m_pe = masks["is_peaceful_emb_row"][idx]
                if np.any(m_pe):
                    acc["p_peace_emb_init"].extend((p_i[m_pe] * se_cand[m_pe]).sum(axis=-1).tolist())
                    acc["p_peace_emb_stu"].extend((p_s[m_pe] * se_cand[m_pe]).sum(axis=-1).tolist())

                m_atk = masks["is_combat_attack_row"][idx]
                if np.any(m_atk):
                    acc["top1_agree_attacks"].extend(agree[m_atk].astype(np.float32).tolist())

                m_u11_nt = masks["is_u11"][idx] & (~masks["is_target"][idx])
                if np.any(m_u11_nt):
                    acc["kl_u11_non_target"].extend(kl_i[m_u11_nt].tolist())

                m_other = ~masks["is_u11"][idx]
                if np.any(m_other):
                    acc["kl_nontarget_subs"].extend(kl_i[m_other].tolist())
                    acc["top1_agree_nontarget"].extend(agree[m_other].astype(np.float32).tolist())

    def _m(k: str) -> float:
        xs = acc[k]
        return float(np.mean(xs)) if xs else 0.0

    p_lte_i, p_lte_s = _m("p_land_te_init"), _m("p_land_te_stu")
    p_el_i, p_el_s = _m("p_emb_lethal_init"), _m("p_emb_lethal_stu")
    p_pe_i, p_pe_s = _m("p_peace_emb_init"), _m("p_peace_emb_stu")
    peace_ratio = p_pe_s / max(1e-6, p_pe_i) if acc["p_peace_emb_init"] else 1.0
    agree_atk = _m("top1_agree_attacks")
    kl_nt = _m("kl_nontarget_subs")
    agree_nt = _m("top1_agree_nontarget")

    pass_gate = (
        (len(acc["p_land_te_stu"]) == 0 or (p_lte_s <= 0.020 and p_lte_s <= 0.40 * max(1e-6, p_lte_i)))
        and (len(acc["p_emb_lethal_stu"]) == 0 or (p_el_s <= 0.065 and p_el_s <= 0.45 * max(1e-6, p_el_i)))
        and peace_ratio >= 0.75
        and (len(acc["top1_agree_attacks"]) == 0 or agree_atk >= 0.96)
        and kl_nt <= 0.008
        and agree_nt >= 0.985
    )
    return {
        "n_land_threat_emb": len(acc["p_land_te_stu"]),
        "n_emb_lethal": len(acc["p_emb_lethal_stu"]),
        "n_safe_disembark": len(acc["p_safe_disemb_stu"]),
        "n_peaceful_emb": len(acc["p_peace_emb_stu"]),
        "n_combat_attacks": len(acc["top1_agree_attacks"]),
        "p_land_threat_emb_init": round(p_lte_i, 5),
        "p_land_threat_emb_stu": round(p_lte_s, 5),
        "p_emb_lethal_init": round(p_el_i, 5),
        "p_emb_lethal_stu": round(p_el_s, 5),
        "p_safe_disembark_init": round(_m("p_safe_disemb_init"), 5),
        "p_safe_disembark_stu": round(_m("p_safe_disemb_stu"), 5),
        "p_peaceful_emb_init": round(p_pe_i, 5),
        "p_peaceful_emb_stu": round(p_pe_s, 5),
        "peaceful_emb_retention_ratio": round(peace_ratio, 4),
        "top1_agree_attacks": round(agree_atk, 5),
        "kl_u11_non_target": round(_m("kl_u11_non_target"), 6),
        "kl_nontarget_subs": round(kl_nt, 6),
        "top1_agree_nontarget": round(agree_nt, 5),
        "pass_ased_gate": bool(pass_gate),
    }


def train_ased(
    *,
    init_ckpt: Path,
    shards_dir: Path,
    out_dir: Path,
    scope: str = "bridge_head",
    min_threat: float = 0.25,
    strength: float = 4.0,
    target_boost: float = 12.0,
    u11_anchor_boost: float = 3.0,
    holdout_shards: int = 9,
    epochs: int = 2,
    batch_size: int = 512,
    max_safe_u11_per_shard: int = 18000,
    max_nontarget_rows_per_shard: int = 18000,
    lr: float = 2.0e-4,
    weight_decay: float = 1e-4,
    seed: int = 20261237,
    device: str | torch.device = "cuda",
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
        f"[ased] scope={scope} trainable={n_trainable:,}/{n_total:,} min_threat={min_threat} "
        f"strength={strength} target_boost={target_boost} train_shards={len(train_shards)} val_shards={len(val_shards)}",
        flush=True,
    )

    baseline_ev = evaluate_ased_holdout(
        student, init_model, val_shards, device=torch_device, use_bf16=use_bf16, min_threat=min_threat, batch_size=batch_size
    )
    print(f"[ased] BASELINE: {json.dumps(baseline_ev)}", flush=True)

    est_steps_per_ep = max(1, len(train_shards) * 80)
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
        ep_target_rows = 0

        for s_i in order:
            sp = train_shards[int(s_i)]
            with np.load(str(sp), allow_pickle=False) as z:
                cm_all = np.asarray(z["cand_mask"], dtype=bool)
                valid_idx = np.flatnonzero(cm_all.sum(axis=-1) >= 2)
                if len(valid_idx) == 0:
                    continue
                sub_v = np.asarray(z["sub_id"], dtype=np.int64)[valid_idx]
                u11_rows = valid_idx[sub_v == SUB_UNIT_ORDER]
                other_rows = valid_idx[sub_v != SUB_UNIT_ORDER]
                if max_nontarget_rows_per_shard > 0 and len(other_rows) > max_nontarget_rows_per_shard:
                    other_rows = rng.choice(other_rows, size=max_nontarget_rows_per_shard, replace=False)

                # Identify ALL target u11 rows first; subsample only safe u11 rows
                if len(u11_rows) > 0:
                    u11_masks = compute_anti_suicide_embark_masks_np(
                        z["sub_id"][u11_rows],
                        z["act_feat"][u11_rows],
                        z["cand_verb"][u11_rows],
                        z["cand_feat"][u11_rows],
                        z["cand_mask"][u11_rows],
                        min_threat=min_threat,
                    )
                    u11_tgt = u11_rows[u11_masks["is_target"]]
                    u11_safe = u11_rows[~u11_masks["is_target"]]
                    if max_safe_u11_per_shard > 0 and len(u11_safe) > max_safe_u11_per_shard:
                        u11_safe = rng.choice(u11_safe, size=max_safe_u11_per_shard, replace=False)
                    keep_idx = np.sort(np.concatenate([u11_tgt, u11_safe, other_rows], axis=0))
                else:
                    keep_idx = np.sort(other_rows)

                batch = {k: np.asarray(z[k][keep_idx]) for k in de.DISTILL_KEYS if k in z.files}

            masks = compute_anti_suicide_embark_masks_np(
                batch["sub_id"],
                batch["act_feat"],
                batch["cand_verb"],
                batch["cand_feat"],
                batch["cand_mask"],
                min_threat=min_threat,
            )
            tilt_np = masks["tilt"]
            is_tgt = masks["is_target"]
            is_u11 = masks["is_u11"]
            row_w = np.ones(len(is_tgt), dtype=np.float32)
            row_w[is_u11 & (~is_tgt)] = float(u11_anchor_boost)
            row_w[is_tgt] = float(target_boost)

            perm_rows = rng.permutation(len(is_tgt))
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
                tilt_t = torch.from_numpy(tilt_np[idx, :k_eff]).to(device=torch_device)
                w_t = torch.from_numpy(row_w[idx]).to(device=torch_device)

                t_m = (i_logits.float() + float(strength) * tilt_t).masked_fill(~cm, -1e9)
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
                ep_target_rows += int(is_tgt[idx].sum())

        ev = evaluate_ased_holdout(
            student, init_model, val_shards, device=torch_device, use_bf16=use_bf16, min_threat=min_threat, batch_size=batch_size
        )
        ep_rec = {
            "epoch": ep,
            "steps": step,
            "train_rows": ep_rows,
            "train_target_rows": ep_target_rows,
            "mean_weighted_kl": round(ep_loss_sum / max(1e-6, ep_w_sum), 6),
            "elapsed_sec": round(time.time() - t_start, 1),
            "val": ev,
        }
        history.append(ep_rec)
        print(f"[ased] EP{ep}: {json.dumps(ep_rec)}", flush=True)

        out_cvfc_ep = out_dir / f"student_ased_{scope}.cvfc"
        student.eval()
        student.cpu()
        export_cvfc_binary(student, str(out_cvfc_ep))
        student.to(torch_device)
        (out_dir / f"summary_ep{ep}.json").write_text(json.dumps(ep_rec, indent=2) + "\n", encoding="utf-8")

    out_cvfc = out_dir / f"student_ased_{scope}.cvfc"
    export_cvfc_binary(student.eval().cpu(), str(out_cvfc))
    rep = {
        "init_ckpt": str(init_ckpt),
        "out_cvfc": str(out_cvfc),
        "scope": scope,
        "trainable_params": n_trainable,
        "total_params": n_total,
        "config": {
            "min_threat": min_threat,
            "strength": strength,
            "target_boost": target_boost,
            "u11_anchor_boost": u11_anchor_boost,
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
    ap.add_argument("--min-threat", type=float, default=0.25)
    ap.add_argument("--strength", type=float, default=4.0)
    ap.add_argument("--target-boost", type=float, default=12.0)
    ap.add_argument("--u11-anchor-boost", type=float, default=3.0)
    ap.add_argument("--holdout-shards", type=int, default=9)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--max-safe-u11-per-shard", type=int, default=18000)
    ap.add_argument("--max-nontarget-rows-per-shard", type=int, default=18000)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=20261237)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    train_ased(
        init_ckpt=Path(args.init_checkpoint),
        shards_dir=Path(args.shards_dir),
        out_dir=Path(args.out_dir),
        scope=args.scope,
        min_threat=args.min_threat,
        strength=args.strength,
        target_boost=args.target_boost,
        u11_anchor_boost=args.u11_anchor_boost,
        holdout_shards=args.holdout_shards,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_safe_u11_per_shard=args.max_safe_u11_per_shard,
        max_nontarget_rows_per_shard=args.max_nontarget_rows_per_shard,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
