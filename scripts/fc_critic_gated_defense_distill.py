#!/usr/bin/env python3
"""Critic-Gated Neural Defense Distillation (`scripts/fc_critic_gated_defense_distill.py`).

Paradigm breakthrough (arb1101): bridges two empirically proven findings into a PURE SEARCH-FREE
NEURAL BM2 `PureCivFormer` (`.cvfc v1`, zero C++ rebuild, zero inference-time heuristic):
  1. `arb1093` (2,700 games, 0 leaks) proved that adding `+4.0` logit to defender production/purchases
     (`SUB_CITY_PRODUCTION`, `SUB_CITY_PURCHASE`) SIGNIFICANTLY saves capitals (`+5.56pp`, `+85/-55`,
     `p=0.01396`), while 100% of its `24/24` Emp & `12/12` Imm losses occur on peaceful kept-cap games
     due to unconditional macro tax (`med T200 sci -78.5 / -332.5`).
  2. `arb1100` (54 shards, Bug-#263-clean) proved that `PureCivFormer`'s own Seat-0 FoW representation
     predicts 50-turn capital loss at `AUROC = 0.876` (`cap20 = 0.931`) vs permuted null `~0.57`.

Method:
  - Score every `(episode_id, turn)` FoW snapshot strictly via a frozen Value+CapRisk Critic
    (`p_risk(s_t) = max(P(cap_risk_50t | s_t), P(cap_risk_20t | s_t))`).
  - Smooth risk gate `g(s_t) = clip((p_risk - tau_lo) / (tau_hi - tau_lo), 0, 1)` for `turn >= min_turn`.
  - On target defense subsystems (`SUB_CITY_PRODUCTION=1`, `SUB_CITY_PURCHASE=3`, `SUB_MILITARY_OP=10`),
    construct the exact C++-matching (`CivFullControlCore.h:2213-2288`) risk-gated target distribution:
        `q_target(a | s_t) = softmax(logits_init(s_t, a) + strength * g(s_t) * defender_tilt(a))`
  - Minimize weighted forward KL `KL(q_target || p_student)`:
      * When `g(s_t) == 0` (peaceful states) or `sub not in {1, 3, 10}` (all 12 other subsystems),
        `q_target == p_init`, imposing an exact zero-drift KL anchor to the BM2 Champion!
      * When `g(s_t) > 0` (high FoW invasion risk), the student learns to shift probability mass onto
        legal military units, defensive buildings (Walls/Castles), and `OP_DEFEND_CITY` directly from
        its own Seat-0 FoW observation!
  - Always pair against an exact matched permuted-critic null control (`critic_perm.pt`) to prove
    causal risk selectivity on unseen holdout shards BEFORE spending CPU evaluation budget.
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
import fc_critic_awr_distill as cad  # noqa: E402
import fc_distill_ensemble as de  # noqa: E402
import fc_es_policy_opt as es_opt  # noqa: E402
import fc_train_value_critic as vc  # noqa: E402

SUB_CITY_PRODUCTION = 1
SUB_CITY_PURCHASE = 3
SUB_MILITARY_OP = 10
TARGET_SUBS = (SUB_CITY_PRODUCTION, SUB_CITY_PURCHASE, SUB_MILITARY_OP)

EXTRA_KEYS = (
    "episode_id",
    "turn",
    "source_seed",
    "seed",
    "official_outcome",
    "cap_risk_20t_label",
    "cap_risk_20t_valid",
)


def _cosine_lr_scale(step: int, total_steps: int, warmup_steps: int) -> float:
    if step <= warmup_steps:
        return float(step) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))


def compute_buy_defender_tilt_np(
    sub_id: np.ndarray,
    cand_verb: np.ndarray,
    cand_feat: np.ndarray,
    cand_mask: np.ndarray,
    *,
    include_mil_op: bool = True,
) -> np.ndarray:
    """Compute exact C++-matching (`CivFullControlCore.h:2213-2288`) binary defender tilt mask `[N, C]`.

    Matches `PLAN_BIAS_BUY_DEFENDER` on `SUB_CITY_PURCHASE` (3) and `SUB_CITY_PRODUCTION` (1),
    plus `OP_DEFEND_CITY` (verb 41) on `SUB_MILITARY_OP` (10) when `include_mil_op=True`.
    Zero on all other 12 subsystems.
    """
    sub = np.asarray(sub_id, dtype=np.int64)
    verb = np.asarray(cand_verb, dtype=np.int64)
    cf = np.asarray(cand_feat, dtype=np.float32)
    mask = np.asarray(cand_mask, dtype=bool)
    n, c = verb.shape
    tilt = np.zeros((n, c), dtype=np.float32)

    # SUB_CITY_PURCHASE (3): verb 13 = BUY_UNIT (0.5 < feat[8] < 1.5), verb 14 = BUY_BUILDING (0.25 < feat[10] < 0.75)
    m3 = sub == SUB_CITY_PURCHASE
    if np.any(m3):
        t3_u = mask[m3] & (verb[m3] == 13) & (cf[m3, :, 8] > 0.5) & (cf[m3, :, 8] < 1.5)
        t3_b = mask[m3] & (verb[m3] == 14) & (cf[m3, :, 10] > 0.25) & (cf[m3, :, 10] < 0.75)
        tilt[m3] = (t3_u | t3_b).astype(np.float32)

    # SUB_CITY_PRODUCTION (1): verb 4 = UNIT (feat[9] > 0.5), verb 5 = BUILDING (0.4 < feat[4] < 0.6 & feat[12] < 0.25)
    m1 = sub == SUB_CITY_PRODUCTION
    if np.any(m1):
        t1_u = mask[m1] & (verb[m1] == 4) & (cf[m1, :, 9] > 0.5)
        t1_b = mask[m1] & (verb[m1] == 5) & (cf[m1, :, 4] > 0.4) & (cf[m1, :, 4] < 0.6) & (cf[m1, :, 12] < 0.25)
        tilt[m1] = (t1_u | t1_b).astype(np.float32)

    # SUB_MILITARY_OP (10): verb 41 = OP_DEFEND_CITY
    if include_mil_op:
        m10 = sub == SUB_MILITARY_OP
        if np.any(m10):
            tilt[m10] = (mask[m10] & (verb[m10] == 41)).astype(np.float32)

    return tilt


def compute_risk_gate_np(
    p_risk: np.ndarray,
    turn: np.ndarray,
    *,
    tau_lo: float = 0.80,
    tau_hi: float = 0.96,
    min_turn: int = 35,
    gate_mode: str = "quantile",
) -> np.ndarray:
    """Smooth `[0, 1]` FoW risk gate: 0 below `tau_lo` or `turn < min_turn`, 1 above `tau_hi`.

    - `gate_mode="prob"`: direct probability thresholds `[tau_lo, tau_hi]`.
    - `gate_mode="quantile"`: exposure-matched per-shard empirical quantile thresholds
      `(q_lo=tau_lo, q_hi=tau_hi)` over `turn >= min_turn` rows (e.g. `0.80..0.96`), guaranteeing
      real and permuted-critic arms tilt the exact same marginal fraction of states regardless of
      prediction dispersion!
    """
    pr = np.asarray(p_risk, dtype=np.float32)
    tr = np.asarray(turn, dtype=np.int64)
    elig = tr >= int(min_turn)
    if gate_mode == "quantile":
        if not np.any(elig):
            return np.zeros_like(pr, dtype=np.float32)
        lo = float(np.quantile(pr[elig], float(tau_lo)))
        hi = float(np.quantile(pr[elig], float(tau_hi)))
        if hi <= lo + 1e-6:
            ranks = np.argsort(np.argsort(pr[elig])).astype(np.float32) / max(1.0, float(elig.sum() - 1))
            g_elig = np.clip((ranks - float(tau_lo)) / max(1e-6, float(tau_hi) - float(tau_lo)), 0.0, 1.0)
            gate = np.zeros_like(pr, dtype=np.float32)
            gate[elig] = g_elig
            return gate
    elif gate_mode == "prob":
        lo, hi = float(tau_lo), float(tau_hi)
    else:
        raise ValueError(f"Unsupported gate_mode: {gate_mode!r}")
    denom = max(1e-6, hi - lo)
    gate = np.clip((pr - lo) / denom, 0.0, 1.0).astype(np.float32)
    gate[~elig] = 0.0
    return gate


def compute_proactive_deterrence_gate_np(
    world_feat: np.ndarray,
    turn: np.ndarray,
    sub_id: np.ndarray,
    *,
    min_turn: int = 20,
    max_turn: int = 105,
    min_gpt: float = -2.0,
) -> np.ndarray:
    """Strictly Seat-0 own-empire FoW-safe proactive early-mid deterrence gate `[0, 1]`.

    Uses ONLY Seat-0's own empire global features (`CivFullControlUnits.h:266-282`):
      - `world_feat[:, 0, 2]`  = `log1p(num_cities) / 3.0`
      - `world_feat[:, 0, 5]`  = `net_gpt / 100.0`
      - `world_feat[:, 0, 12]` = `log1p(num_combat_units) / 4.0`
      - `world_feat[:, 0, 15]` = `num_major_wars / 4.0`

    Active ONLY on peaceful (`at_war == 0`), solvent (`gpt >= min_gpt`), under-garrisoned states
    during the early-mid AI DOW window (`min_turn <= turn <= max_turn`) on `SUB_CITY_PRODUCTION` (1)
    and `SUB_CITY_PURCHASE` (3) — zero macro tax once `num_combat_units >= target_units` or after `max_turn`.
    """
    wf = np.asarray(world_feat, dtype=np.float32)
    tr = np.asarray(turn, dtype=np.float32)
    sub = np.asarray(sub_id, dtype=np.int64)
    if wf.ndim != 3 or wf.shape[2] <= 15:
        return np.zeros(len(sub), dtype=np.float32)

    num_cities = np.expm1(np.clip(wf[:, 0, 2] * 3.0, 0.0, 10.0))
    gpt = wf[:, 0, 5] * 100.0
    num_combat = np.expm1(np.clip(wf[:, 0, 12] * 4.0, 0.0, 10.0))
    at_war = wf[:, 0, 15] > 0.05

    target_units = np.clip(np.maximum(2.5, 1.0 * num_cities + (tr - 20.0) / 35.0), 2.5, 6.5)
    deficit = np.clip((target_units - num_combat) / 2.5, 0.0, 1.0)
    elig = (
        (tr >= float(min_turn))
        & (tr <= float(max_turn))
        & (~at_war)
        & (gpt >= float(min_gpt))
        & ((sub == SUB_CITY_PRODUCTION) | (sub == SUB_CITY_PURCHASE))
    )
    gate = np.where(elig, deficit, 0.0).astype(np.float32)
    return gate


def configure_cg_ndd_trainable_params(
    student: PureCivFormer,
    scope: str,
) -> Tuple[List[nn.Parameter], List[nn.Parameter], int, int]:
    """Configure trainable parameters for `bridge_head`, `bridge_head_u1`, `bridge_head_u2`, or `full_trunk`."""
    if scope in ("bridge_head", "full_trunk"):
        return de.configure_student_trainable_params(student, scope)
    if scope not in ("bridge_head_u1", "bridge_head_u2"):
        raise ValueError(f"Unknown scope: {scope!r}")

    bridge_set = set(es_opt.ES_BRIDGE_NAMES)
    inf_names = {n for n, _ in student.iter_inference_tensors()}
    n_world_blocks = len(getattr(student, "world_blocks", []))
    n_unfreeze_world = 1 if scope == "bridge_head_u1" else 2
    unfrozen_world_prefixes = tuple(
        f"world_blocks.{i}." for i in range(max(0, n_world_blocks - n_unfreeze_world), n_world_blocks)
    )
    unfrozen_extra_prefixes = ("world_norm.",)

    bridge_params: List[nn.Parameter] = []
    trunk_params: List[nn.Parameter] = []
    n_train = 0
    n_total = 0
    for name, p in student.named_parameters():
        n_total += int(p.numel())
        if name not in inf_names:
            p.requires_grad_(False)
            continue
        if name in bridge_set:
            p.requires_grad_(True)
            bridge_params.append(p)
            n_train += int(p.numel())
        elif name.startswith(unfrozen_world_prefixes) or name.startswith(unfrozen_extra_prefixes):
            p.requires_grad_(True)
            trunk_params.append(p)
            n_train += int(p.numel())
        else:
            p.requires_grad_(False)
    return bridge_params, trunk_params, n_train, n_total


def compute_cg_ndd_loss_per_row(
    student_logits: torch.Tensor,
    init_logits: torch.Tensor,
    cand_mask: torch.Tensor,
    def_tilt: torch.Tensor,
    risk_gate: torch.Tensor,
    *,
    strength: float = 3.5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return `(kl_target_per_row, kl_init_per_row)` for masked candidate logits `[B, C]`.

    - `q_logits = init_logits + (strength * risk_gate[:, None]) * def_tilt`
    - When `risk_gate == 0` (peaceful or non-target sub), `q_probs == p_init`, so `kl_target == kl_init`!
    """
    neg_inf = torch.tensor(-1e9, dtype=student_logits.dtype, device=student_logits.device)
    s_m = student_logits.float().masked_fill(~cand_mask, -1e9)
    i_m = init_logits.float().masked_fill(~cand_mask, -1e9)
    q_m = (init_logits.float() + (float(strength) * risk_gate.float().unsqueeze(-1)) * def_tilt.float()).masked_fill(
        ~cand_mask, -1e9
    )

    log_p = F.log_softmax(s_m, dim=-1)
    log_i = F.log_softmax(i_m, dim=-1)
    log_q = F.log_softmax(q_m, dim=-1)
    p_i = torch.exp(log_i).masked_fill(~cand_mask, 0.0)
    p_q = torch.exp(log_q).masked_fill(~cand_mask, 0.0)

    kl_target = (p_q * (log_q - log_p)).masked_fill(~cand_mask, 0.0).sum(dim=-1).clamp_min(0.0)
    kl_init = (p_i * (log_i - log_p)).masked_fill(~cand_mask, 0.0).sum(dim=-1).clamp_min(0.0)
    return kl_target, kl_init


def load_shard_with_critic_risk(
    shard_path: Path,
    critic: vc.PureCivFormerValueCritic,
    *,
    device: torch.device,
    max_nontarget_rows: int = 24000,
    seed: int = 42,
    tau_lo: float = 0.80,
    tau_hi: float = 0.96,
    gate_mode: str = "quantile",
    min_turn: int = 35,
    include_mil_op: bool = True,
    proactive_weight: float = 0.0,
    proactive_min_turn: int = 20,
    proactive_max_turn: int = 105,
    proactive_min_gpt: float = -2.0,
    critic_batch_size: int = 512,
    use_bf16: bool = True,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Score FoW snapshots with frozen Critic and keep 100% of target-sub rows + balanced anchor rows."""
    snaps = vc.extract_turn_snapshots_from_shards([shard_path], min_turn=0, max_turn=400)
    pred = vc._predict_all(
        critic, snaps, device=device, batch_size=critic_batch_size, use_bf16=use_bf16, return_cap50=True
    )
    cap20_logits = np.asarray(pred[1], dtype=np.float32)
    cap50_logits = pred[2]
    p20 = 1.0 / (1.0 + np.exp(-np.clip(cap20_logits, -30.0, 30.0)))
    if cap50_logits is not None:
        p50 = 1.0 / (1.0 + np.exp(-np.clip(np.asarray(cap50_logits, dtype=np.float32), -30.0, 30.0)))
        p_risk_snap = np.maximum(p50, p20).astype(np.float32)
    else:
        p50 = p20
        p_risk_snap = p20.astype(np.float32)

    key_snap = snaps["episode_id"].astype(np.int64) * 10000 + snaps["turn"].astype(np.int64)
    risk_map = {int(k): float(r) for k, r in zip(key_snap.tolist(), p_risk_snap.tolist())}

    with np.load(str(shard_path), allow_pickle=False) as z:
        cand_mask = np.asarray(z["cand_mask"], dtype=bool)
        valid_idx = np.flatnonzero(cand_mask.sum(axis=-1) >= 2)
        if len(valid_idx) == 0:
            return {}, {"n_rows": 0}
        sub_all = np.asarray(z["sub_id"], dtype=np.int64)[valid_idx]
        target_set = set(TARGET_SUBS if include_mil_op else (SUB_CITY_PRODUCTION, SUB_CITY_PURCHASE))
        is_target = np.isin(sub_all, list(target_set))
        target_rows = valid_idx[is_target]
        other_rows = valid_idx[~is_target]

        if max_nontarget_rows > 0 and len(other_rows) > max_nontarget_rows:
            rng = np.random.default_rng(int(seed))
            other_subs = np.asarray(z["sub_id"], dtype=np.int64)[other_rows]
            uniq_subs, counts = np.unique(other_subs, return_counts=True)
            chosen_parts: List[np.ndarray] = []
            rem = int(max_nontarget_rows)
            order = np.argsort(counts)
            n_left = len(order)
            for idx_u in order:
                s_id = int(uniq_subs[idx_u])
                s_rows = other_rows[other_subs == s_id]
                cap = max(1, rem // max(1, n_left))
                if len(s_rows) <= cap:
                    chosen_parts.append(s_rows)
                    rem -= len(s_rows)
                else:
                    chosen_parts.append(rng.choice(s_rows, size=cap, replace=False))
                    rem -= cap
                n_left -= 1
            other_rows = np.concatenate(chosen_parts, axis=0) if chosen_parts else np.zeros(0, dtype=np.int64)

        keep_idx = np.sort(np.concatenate([target_rows, other_rows], axis=0))
        all_keys = tuple(dict.fromkeys((*de.DISTILL_KEYS, *EXTRA_KEYS)))
        out: Dict[str, np.ndarray] = {}
        for k in all_keys:
            if k in z.files:
                out[k] = np.asarray(z[k][keep_idx])

    row_keys = out["episode_id"].astype(np.int64) * 10000 + out["turn"].astype(np.int64)
    p_risk_row = np.array([risk_map.get(int(k), 0.0) for k in row_keys.tolist()], dtype=np.float32)
    def_tilt = compute_buy_defender_tilt_np(
        out["sub_id"], out["cand_verb"], out["cand_feat"], out["cand_mask"], include_mil_op=include_mil_op
    )
    has_def = def_tilt.sum(axis=-1) > 0.0
    raw_gate = compute_risk_gate_np(
        p_risk_row, out["turn"], tau_lo=tau_lo, tau_hi=tau_hi, min_turn=min_turn, gate_mode=gate_mode
    )
    if float(proactive_weight) > 0.0 and "world_feat" in out:
        pro_gate = compute_proactive_deterrence_gate_np(
            out["world_feat"],
            out["turn"],
            out["sub_id"],
            min_turn=proactive_min_turn,
            max_turn=proactive_max_turn,
            min_gpt=proactive_min_gpt,
        )
        raw_gate = np.maximum(raw_gate, float(proactive_weight) * pro_gate).astype(np.float32)
    eff_gate = np.where(has_def, raw_gate, 0.0).astype(np.float32)

    out["p_risk"] = p_risk_row
    out["def_tilt"] = def_tilt
    out["risk_gate"] = eff_gate

    is_t = np.isin(out["sub_id"], list(target_set))
    stats = {
        "n_rows": int(len(keep_idx)),
        "n_target_rows": int(is_t.sum()),
        "n_active_gate_rows": int((eff_gate > 0.0).sum()),
        "mean_gate_target": round(float(eff_gate[is_t].mean()), 4) if np.any(is_t) else 0.0,
        "p_risk_p50": round(float(np.percentile(p_risk_snap, 50)), 4) if len(p_risk_snap) else 0.0,
        "p_risk_p90": round(float(np.percentile(p_risk_snap, 90)), 4) if len(p_risk_snap) else 0.0,
    }
    return out, stats


def evaluate_cg_ndd_holdout(
    student: PureCivFormer,
    init_model: PureCivFormer,
    val_shards: Sequence[Path],
    *,
    device: torch.device,
    batch_size: int = 512,
    max_nontarget_rows: int = 6000,
    min_turn: int = 35,
    include_mil_op: bool = True,
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """Evaluate TRUE ground-truth risk selectivity & peaceful preservation on disjoint holdout shards."""
    student.eval()
    init_model.eval()

    # Accumulators split by true ground-truth cap_risk_50t (from episode outcome, strictly offline eval!)
    acc: Dict[str, List[float]] = {
        "p_def_init_risk50": [],
        "p_def_stu_risk50": [],
        "p_def_init_peace": [],
        "p_def_stu_peace": [],
        "sub3_init_risk50": [],
        "sub3_stu_risk50": [],
        "sub3_init_peace": [],
        "sub3_stu_peace": [],
        "sub1_init_risk50": [],
        "sub1_stu_risk50": [],
        "sub1_init_peace": [],
        "sub1_stu_peace": [],
        "kl_peace_all": [],
        "kl_nontarget": [],
        "top1_agree_peace": [],
        "top1_agree_nontarget": [],
        "pro_under_init": [],
        "pro_under_stu": [],
        "pro_adequate_init": [],
        "pro_adequate_stu": [],
    }
    target_set = set(TARGET_SUBS if include_mil_op else (SUB_CITY_PRODUCTION, SUB_CITY_PURCHASE))

    with torch.no_grad():
        for sp in val_shards:
            with np.load(str(sp), allow_pickle=False) as z:
                cand_mask = np.asarray(z["cand_mask"], dtype=bool)
                valid_idx = np.flatnonzero(cand_mask.sum(axis=-1) >= 2)
                if len(valid_idx) == 0:
                    continue
                # Derive exact ground-truth cap_risk_50t on ALL episode rows before subsampling
                ep_all = np.asarray(z["episode_id"], dtype=np.int64)
                tr_all = np.asarray(z["turn"], dtype=np.int64)
                c20_lbl = np.asarray(z["cap_risk_20t_label"], dtype=np.float32)
                c20_val = np.asarray(z["cap_risk_20t_valid"], dtype=bool)
                c50_lbl_all, c50_val_all = vc.derive_cap_risk_50t_labels(
                    {
                        "episode_id": ep_all,
                        "turn": tr_all,
                        "cap_risk_20t_label": c20_lbl,
                        "cap_risk_20t_valid": c20_val,
                    }
                )

                # Identify episodes that EVER suffered capital loss
                lost_eps = set(ep_all[c20_val & (c20_lbl > 0.5)].tolist())

                sub_v = np.asarray(z["sub_id"], dtype=np.int64)[valid_idx]
                is_t = np.isin(sub_v, list(target_set))
                t_rows = valid_idx[is_t]
                o_rows = valid_idx[~is_t]
                if max_nontarget_rows > 0 and len(o_rows) > max_nontarget_rows:
                    rng = np.random.default_rng(12345)
                    o_rows = rng.choice(o_rows, size=max_nontarget_rows, replace=False)
                keep_idx = np.sort(np.concatenate([t_rows, o_rows], axis=0))
                batch = {k: np.asarray(z[k][keep_idx]) for k in de.DISTILL_KEYS if k in z.files}
                ep_k = ep_all[keep_idx]
                tr_k = tr_all[keep_idx]
                c50_k = c50_lbl_all[keep_idx]
                c50v_k = c50_val_all[keep_idx]
                is_peace_ep = np.array([int(e) not in lost_eps for e in ep_k.tolist()], dtype=bool)

            def_tilt = compute_buy_defender_tilt_np(
                batch["sub_id"], batch["cand_verb"], batch["cand_feat"], batch["cand_mask"], include_mil_op=include_mil_op
            )
            has_def = def_tilt.sum(axis=-1) > 0.0
            pro_g_all = (
                compute_proactive_deterrence_gate_np(batch["world_feat"], tr_k, batch["sub_id"])
                if "world_feat" in batch
                else np.zeros(len(tr_k), dtype=np.float32)
            )
            n_rows = int(batch["sub_id"].shape[0])
            for st in range(0, n_rows, batch_size):
                ed = min(n_rows, st + batch_size)
                idx = np.arange(st, ed, dtype=np.int64)
                s_logits, cm = de._forward_logits_batch(student, batch, idx, device=device, use_bf16=use_bf16)
                i_logits, _ = de._forward_logits_batch(init_model, batch, idx, device=device, use_bf16=use_bf16)
                s_m = s_logits.float().masked_fill(~cm, -1e9)
                i_m = i_logits.float().masked_fill(~cm, -1e9)
                log_s = F.log_softmax(s_m, dim=-1)
                log_i = F.log_softmax(i_m, dim=-1)
                p_s = torch.exp(log_s).masked_fill(~cm, 0.0)
                p_i = torch.exp(log_i).masked_fill(~cm, 0.0)
                kl_i = (p_i * (log_i - log_s)).masked_fill(~cm, 0.0).sum(dim=-1).clamp_min(0.0).cpu().numpy()
                agree = (s_m.argmax(dim=-1) == i_m.argmax(dim=-1)).cpu().numpy()

                k_eff = int(s_logits.shape[1])
                dt_t = torch.from_numpy(def_tilt[idx, :k_eff]).to(device=device)
                p_def_s = (p_s * dt_t).sum(dim=-1).cpu().numpy()
                p_def_i = (p_i * dt_t).sum(dim=-1).cpu().numpy()

                sub_b = batch["sub_id"][idx]
                tr_b = tr_k[idx]
                hd_b = has_def[idx] & (tr_b >= int(min_turn))
                r50_b = c50v_k[idx] & (c50_k[idx] > 0.5)
                pce_b = is_peace_ep[idx]

                # Combined SUB_CITY_PRODUCTION (1) + SUB_CITY_PURCHASE (3) defender probability
                m_bp = hd_b & ((sub_b == SUB_CITY_PRODUCTION) | (sub_b == SUB_CITY_PURCHASE))
                m_r = m_bp & r50_b
                m_p = m_bp & pce_b
                if np.any(m_r):
                    acc["p_def_init_risk50"].extend(p_def_i[m_r].tolist())
                    acc["p_def_stu_risk50"].extend(p_def_s[m_r].tolist())
                if np.any(m_p):
                    acc["p_def_init_peace"].extend(p_def_i[m_p].tolist())
                    acc["p_def_stu_peace"].extend(p_def_s[m_p].tolist())

                # Proactive state-conditioned check in peaceful T20..105 (under-garrisoned vs adequate garrison)
                pg_b = pro_g_all[idx]
                m_pro_win = has_def[idx] & ((sub_b == SUB_CITY_PRODUCTION) | (sub_b == SUB_CITY_PURCHASE)) & (tr_b >= 20) & (tr_b <= 105) & pce_b
                m_pro_under = m_pro_win & (pg_b >= 0.40)
                m_pro_adeq = m_pro_win & (pg_b == 0.0)
                if np.any(m_pro_under):
                    acc["pro_under_init"].extend(p_def_i[m_pro_under].tolist())
                    acc["pro_under_stu"].extend(p_def_s[m_pro_under].tolist())
                if np.any(m_pro_adeq):
                    acc["pro_adequate_init"].extend(p_def_i[m_pro_adeq].tolist())
                    acc["pro_adequate_stu"].extend(p_def_s[m_pro_adeq].tolist())

                for s_code, prefix in ((SUB_CITY_PURCHASE, "sub3"), (SUB_CITY_PRODUCTION, "sub1")):
                    ms_r = hd_b & (sub_b == s_code) & r50_b
                    ms_p = hd_b & (sub_b == s_code) & pce_b
                    if np.any(ms_r):
                        acc[f"{prefix}_init_risk50"].extend(p_def_i[ms_r].tolist())
                        acc[f"{prefix}_stu_risk50"].extend(p_def_s[ms_r].tolist())
                    if np.any(ms_p):
                        acc[f"{prefix}_init_peace"].extend(p_def_i[ms_p].tolist())
                        acc[f"{prefix}_stu_peace"].extend(p_def_s[ms_p].tolist())

                if np.any(pce_b):
                    acc["kl_peace_all"].extend(kl_i[pce_b].tolist())
                    acc["top1_agree_peace"].extend(agree[pce_b].astype(np.float32).tolist())
                m_nt = ~np.isin(sub_b, list(target_set))
                if np.any(m_nt):
                    acc["kl_nontarget"].extend(kl_i[m_nt].tolist())
                    acc["top1_agree_nontarget"].extend(agree[m_nt].astype(np.float32).tolist())

    def _mean(k: str) -> float:
        xs = acc[k]
        return float(np.mean(xs)) if xs else 0.0

    def _block(prefix_init: str, prefix_stu: str) -> Dict[str, Any]:
        ir = _mean(f"{prefix_init}_risk50")
        sr = _mean(f"{prefix_stu}_risk50")
        ip = _mean(f"{prefix_init}_peace")
        sp = _mean(f"{prefix_stu}_peace")
        dr = sr - ir
        dp = sp - ip
        return {
            "n_risk50": len(acc[f"{prefix_init}_risk50"]),
            "n_peace": len(acc[f"{prefix_init}_peace"]),
            "p_def_init_risk50": round(ir, 5),
            "p_def_stu_risk50": round(sr, 5),
            "delta_p_def_risk50": round(dr, 5),
            "p_def_init_peace": round(ip, 5),
            "p_def_stu_peace": round(sp, 5),
            "delta_p_def_peace": round(dp, 5),
            "net_risk_minus_peace": round(dr - dp, 5),
            "selectivity_ratio": round(dr / max(0.005, abs(dp)), 3),
        }

    comb = _block("p_def_init", "p_def_stu")
    sub3 = _block("sub3_init", "sub3_stu")
    sub1 = _block("sub1_init", "sub1_stu")
    d_under = _mean("pro_under_stu") - _mean("pro_under_init")
    d_adeq = _mean("pro_adequate_stu") - _mean("pro_adequate_init")
    pro_block = {
        "n_under": len(acc["pro_under_init"]),
        "n_adequate": len(acc["pro_adequate_init"]),
        "p_def_init_under": round(_mean("pro_under_init"), 5),
        "p_def_stu_under": round(_mean("pro_under_stu"), 5),
        "delta_p_def_under": round(d_under, 5),
        "p_def_init_adequate": round(_mean("pro_adequate_init"), 5),
        "p_def_stu_adequate": round(_mean("pro_adequate_stu"), 5),
        "delta_p_def_adequate": round(d_adeq, 5),
        "proactive_selectivity": round(d_under / max(0.005, abs(d_adeq)), 3),
    }
    return {
        "combined_buy_prod": comb,
        "sub3_purchase": sub3,
        "sub1_production": sub1,
        "proactive_deterrence": pro_block,
        "kl_peaceful_all": round(_mean("kl_peace_all"), 6),
        "kl_nontarget_subs": round(_mean("kl_nontarget"), 6),
        "top1_agree_peaceful": round(_mean("top1_agree_peace"), 5),
        "top1_agree_nontarget": round(_mean("top1_agree_nontarget"), 5),
    }


def train_cg_ndd(
    *,
    init_checkpoint: Path,
    critic_checkpoint: Path,
    critic_base_checkpoint: Path,
    shards_dir: Path,
    out_dir: Path,
    scope: str = "bridge_head_u1",
    holdout_shards: int = 9,
    epochs: int = 2,
    batch_size: int = 512,
    max_nontarget_rows_per_shard: int = 24000,
    lr: float = 1.5e-4,
    trunk_lr: float = 2.0e-5,
    weight_decay: float = 1e-4,
    tau_lo: float = 0.80,
    tau_hi: float = 0.96,
    gate_mode: str = "quantile",
    strength: float = 3.5,
    min_turn: int = 35,
    active_boost: float = 4.0,
    purchase_boost: float = 2.0,
    include_mil_op: bool = True,
    proactive_weight: float = 0.0,
    proactive_min_turn: int = 20,
    proactive_max_turn: int = 105,
    proactive_min_gpt: float = -2.0,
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

    init_model = load_cvfc_binary(str(init_checkpoint)).to(device=device).eval()
    for p in init_model.parameters():
        p.requires_grad_(False)
    student = load_cvfc_binary(str(init_checkpoint)).to(device=device)
    bridge_params, trunk_params, n_train, n_total = configure_cg_ndd_trainable_params(student, scope)

    critic = cad.load_frozen_value_critic(critic_checkpoint, critic_base_checkpoint, device)

    param_groups: List[Dict[str, Any]] = []
    if bridge_params:
        param_groups.append({"params": bridge_params, "lr": float(lr)})
    if trunk_params:
        param_groups.append({"params": trunk_params, "lr": float(trunk_lr)})
    opt = torch.optim.AdamW(param_groups, weight_decay=float(weight_decay))

    print(
        f"[cg-ndd] scope={scope} trainable={n_train:,}/{n_total:,} critic={critic_checkpoint.name} "
        f"tau=[{tau_lo},{tau_hi}] strength={strength} min_turn={min_turn} "
        f"proactive_weight={proactive_weight} (T{proactive_min_turn}-{proactive_max_turn}, gpt>={proactive_min_gpt}) "
        f"train_shards={len(train_shards)} val_shards={len(val_shards)} openings={split_info}",
        flush=True,
    )

    cached_shards: List[Dict[str, np.ndarray]] = []
    shard_stats: List[Dict[str, Any]] = []
    for s_i, sp in enumerate(train_shards):
        b, st = load_shard_with_critic_risk(
            sp,
            critic,
            device=device,
            max_nontarget_rows=max_nontarget_rows_per_shard,
            seed=int(seed) + s_i,
            tau_lo=tau_lo,
            tau_hi=tau_hi,
            gate_mode=gate_mode,
            min_turn=min_turn,
            include_mil_op=include_mil_op,
            proactive_weight=proactive_weight,
            proactive_min_turn=proactive_min_turn,
            proactive_max_turn=proactive_max_turn,
            proactive_min_gpt=proactive_min_gpt,
            use_bf16=use_bf16,
        )
        if b:
            cached_shards.append(b)
            shard_stats.append(st)
    del critic
    if device.type == "cuda":
        torch.cuda.empty_cache()

    total_rows = sum(s["n_rows"] for s in shard_stats)
    total_active = sum(s["n_active_gate_rows"] for s in shard_stats)
    print(
        f"[cg-ndd] Pre-scored {len(cached_shards)} shards: total_rows={total_rows:,} "
        f"active_risk_gate_rows={total_active:,} ({100.0 * total_active / max(1, total_rows):.2f}%)",
        flush=True,
    )

    baseline_ev = evaluate_cg_ndd_holdout(
        student, init_model, val_shards,
        device=device, batch_size=batch_size, min_turn=min_turn, include_mil_op=include_mil_op, use_bf16=use_bf16,
    )
    print(f"[cg-ndd] BASELINE: {json.dumps(baseline_ev)}", flush=True)

    est_steps_per_ep = sum(max(1, (int(b["sub_id"].shape[0]) + batch_size - 1) // batch_size) for b in cached_shards)
    total_steps = max(1, est_steps_per_ep * int(epochs))
    warmup_steps = max(10, int(0.05 * total_steps))
    rng = np.random.default_rng(int(seed))
    global_step = 0
    history: List[Dict[str, Any]] = []
    t0 = time.time()

    for ep in range(1, int(epochs) + 1):
        student.train()
        order = rng.permutation(len(cached_shards))
        ep_loss = ep_kl_init = 0.0
        ep_steps = ep_rows = 0
        for s_pos in order.tolist():
            batch = cached_shards[s_pos]
            n_rows = int(batch["sub_id"].shape[0])
            perm_idx = rng.permutation(n_rows)
            for st in range(0, n_rows, batch_size):
                idx = perm_idx[st : min(n_rows, st + batch_size)]
                if len(idx) < 4:
                    continue
                global_step += 1
                lr_scale = _cosine_lr_scale(global_step, total_steps, warmup_steps)
                for pg, base_lr in zip(opt.param_groups, ([lr] if bridge_params else []) + ([trunk_lr] if trunk_params else [])):
                    pg["lr"] = float(base_lr) * lr_scale

                with torch.no_grad():
                    i_logits, cm = de._forward_logits_batch(init_model, batch, idx, device=device, use_bf16=use_bf16)
                s_logits, _ = de._forward_logits_batch(student, batch, idx, device=device, use_bf16=use_bf16)
                k_eff = int(s_logits.shape[1])
                dt = torch.from_numpy(batch["def_tilt"][idx, :k_eff]).to(device=device)
                rg = torch.from_numpy(batch["risk_gate"][idx]).to(device=device)
                sub_t = torch.from_numpy(batch["sub_id"][idx].astype(np.int64)).to(device=device)

                kl_t, kl_i = compute_cg_ndd_loss_per_row(s_logits, i_logits, cm, dt, rg, strength=strength)
                # Upweight active high-risk rows (especially SUB_CITY_PURCHASE) while preserving peaceful/anchor KL
                w = 1.0 + float(active_boost) * rg
                w = torch.where((sub_t == SUB_CITY_PURCHASE) & (rg > 0.0), w * float(purchase_boost), w)
                loss = (w * kl_t).sum() / w.sum().clamp_min(1e-6)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(bridge_params + trunk_params, max_norm=1.0)
                opt.step()

                ep_loss += float(loss.item())
                ep_kl_init += float(kl_i.mean().item())
                ep_steps += 1
                ep_rows += len(idx)

        ev = evaluate_cg_ndd_holdout(
            student, init_model, val_shards,
            device=device, batch_size=batch_size, min_turn=min_turn, include_mil_op=include_mil_op, use_bf16=use_bf16,
        )
        rec = {
            "epoch": ep,
            "train_loss": round(ep_loss / max(1, ep_steps), 6),
            "train_kl_init": round(ep_kl_init / max(1, ep_steps), 6),
            "train_rows": ep_rows,
            "elapsed_sec": round(time.time() - t0, 1),
            "holdout": ev,
        }
        history.append(rec)
        print(
            f"[cg-ndd] ep={ep}/{epochs} loss={rec['train_loss']:.5f} "
            f"risk50_delta={ev['combined_buy_prod']['delta_p_def_risk50']:+.4f} "
            f"peace_delta={ev['combined_buy_prod']['delta_p_def_peace']:+.4f} "
            f"sel={ev['combined_buy_prod']['selectivity_ratio']:.2f}x "
            f"sub3_r50={ev['sub3_purchase']['delta_p_def_risk50']:+.4f} "
            f"kl_peace={ev['kl_peaceful_all']:.5f} t={rec['elapsed_sec']}s",
            flush=True,
        )
        # Spot-resilient incremental per-epoch checkpointing (never lose finished epoch on preemption)
        out_dir.mkdir(parents=True, exist_ok=True)
        ep_cvfc = out_dir / f"student_cg_ndd_{scope}_ep{ep}.cvfc"
        student.eval().cpu()
        export_cvfc_binary(student, str(ep_cvfc))
        student.to(device)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_cvfc = out_dir / f"student_cg_ndd_{scope}.cvfc"
    student.eval().cpu()
    export_cvfc_binary(student, str(out_cvfc))
    summary = {
        "init_checkpoint": str(init_checkpoint),
        "critic_checkpoint": str(critic_checkpoint),
        "scope": scope,
        "trainable_params": n_train,
        "total_params": n_total,
        "tau_lo": tau_lo,
        "tau_hi": tau_hi,
        "gate_mode": gate_mode,
        "strength": strength,
        "min_turn": min_turn,
        "active_boost": active_boost,
        "purchase_boost": purchase_boost,
        "include_mil_op": include_mil_op,
        "proactive_weight": proactive_weight,
        "proactive_min_turn": proactive_min_turn,
        "proactive_max_turn": proactive_max_turn,
        "proactive_min_gpt": proactive_min_gpt,
        "split_info": split_info,
        "train_total_rows": total_rows,
        "train_active_gate_rows": total_active,
        "baseline": baseline_ev,
        "final": history[-1]["holdout"] if history else baseline_ev,
        "history": history,
        "out_cvfc": str(out_cvfc),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Critic-Gated Neural Defense Distillation into BM2 PureCivFormer")
    ap.add_argument("--init-checkpoint", required=True)
    ap.add_argument("--critic-checkpoint", required=True)
    ap.add_argument("--critic-base-checkpoint", required=True)
    ap.add_argument("--shards-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--scope", default="bridge_head_u1", choices=["bridge_head", "bridge_head_u1", "bridge_head_u2", "full_trunk"])
    ap.add_argument("--holdout-shards", type=int, default=9)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--max-nontarget-rows-per-shard", type=int, default=24000)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--trunk-lr", type=float, default=2.0e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--tau-lo", type=float, default=0.80)
    ap.add_argument("--tau-hi", type=float, default=0.96)
    ap.add_argument("--gate-mode", default="quantile", choices=["quantile", "prob"])
    ap.add_argument("--strength", type=float, default=3.5)
    ap.add_argument("--min-turn", type=int, default=35)
    ap.add_argument("--active-boost", type=float, default=4.0)
    ap.add_argument("--purchase-boost", type=float, default=2.0)
    ap.add_argument("--no-mil-op", action="store_true")
    ap.add_argument("--proactive-weight", type=float, default=0.0)
    ap.add_argument("--proactive-min-turn", type=int, default=20)
    ap.add_argument("--proactive-max-turn", type=int, default=105)
    ap.add_argument("--proactive-min-gpt", type=float, default=-2.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    train_cg_ndd(
        init_checkpoint=Path(args.init_checkpoint).resolve(),
        critic_checkpoint=Path(args.critic_checkpoint).resolve(),
        critic_base_checkpoint=Path(args.critic_base_checkpoint).resolve(),
        shards_dir=Path(args.shards_dir).resolve(),
        out_dir=Path(args.out_dir).resolve(),
        scope=args.scope,
        holdout_shards=args.holdout_shards,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_nontarget_rows_per_shard=args.max_nontarget_rows_per_shard,
        lr=args.lr,
        trunk_lr=args.trunk_lr,
        weight_decay=args.weight_decay,
        tau_lo=args.tau_lo,
        tau_hi=args.tau_hi,
        gate_mode=args.gate_mode,
        strength=args.strength,
        min_turn=args.min_turn,
        active_boost=args.active_boost,
        purchase_boost=args.purchase_boost,
        include_mil_op=not args.no_mil_op,
        proactive_weight=args.proactive_weight,
        proactive_min_turn=args.proactive_min_turn,
        proactive_max_turn=args.proactive_max_turn,
        proactive_min_gpt=args.proactive_min_gpt,
        seed=args.seed,
        device_str=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
