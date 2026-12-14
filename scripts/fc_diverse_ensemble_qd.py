#!/usr/bin/env python3
"""Diverse N-Model Ensemble Selector, Behavioral MoE Router & Quality-Diversity (MAP-Elites / NSRA-ES) Archive.

Directly unlocks zero-recompile plateau-breakers on `v17-tactsearch-avx2` (which already
supports up to 8-model FoW-safe ensembles via `CIV5_FC_ENSEMBLE_WEIGHTS` + `CIV5_FC_ENSEMBLE_MODE`):

1. **Behavioral-Complementarity-First Zero-Rollout (`$0`) Specialist Screening**:
   - Elevates actual behavioral complementarity — map-type specialization (Pangaea vs Archipelago
     vs Continents), error-set decorrelation (Jaccard distance on lost seeds), subsystem & game-phase
     disagreement (`early <= T80`, `mid T81-T180`, `late > T180`), and discordant-win union lift —
     above rigid weight-space cosine cutoffs.
   - Weight-delta cosine similarity vs an anchor `.cvfc` is a **soft diagnostic warning & mild
     tie-breaker** by default (`hard_cos_reject=False`; strict rejection remains opt-in via
     `--hard-max-cos`).
   - Evaluates exact C++-parity `prob` and `logit` ensemble mixtures on held-out FoW `.npz` shards:
     pairwise Jensen-Shannon divergence (JSD), per-subsystem & per-phase top-1 disagreement,
     within-opening winning-vs-losing action log-prob lift (`D_ens`), and optional pure-critic
     15-turn TD advantage alignment using `PureCivFormerValueCritic` with strict zero outcome leakage.

2. **Behavioral Mixture-of-Experts (MoE) Specialist Routing (`score_behavioral_moe_routing`)**:
   - Evaluates whether map- or phase-gated specialist routing (selecting the best certified
     specialist per map/phase without `1/K` averaging dilution) beats uniform averaging and best
     single model on aligned seeds, with leave-one-seed-out CV anti-overfitting checks.

3. **Quality-Diversity (MAP-Elites + NSRA-ES) Behavioral Archive & Seed Complementarity**:
   - Extracts a FoW-verified 6D Behavioral Descriptor (`pangaea_wr`, `archipelago_wr`,
     `cap_kept_rate`, `combat_kd`, `naval_kd`, `eco_tempo`) from `eval_games.jsonl` logs.
   - Computes seed-aligned complementarity matrices, error-set Jaccard decorrelation, map/phase
     complementarity, union win ceilings, and greedy submodular `ensK` selection.
   - Provides rank-normalized NSRA-ES novelty scoring and a persistent 6-niche MAP-Elites archive.

Strict fair vanilla BNW rules: rejects any `cp_leak > 0` or invalid game rows; zero FoW peeking.
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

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
    load_cvfc_binary,
)

MAX_V17_ENSEMBLE_MEMBERS = 8  # 1 primary + at most 7 extra in CivFullControlNet.h
BD_KEYS: Tuple[str, ...] = (
    "pangaea_wr",
    "archipelago_wr",
    "cap_kept_rate",
    "combat_kd",
    "naval_kd",
    "eco_tempo",
)
NICHE_NAMES: Tuple[str, ...] = (
    "pangaea_survivor",
    "archipelago_naval",
    "science_tempo",
    "balanced_generalist",
    "conquest_aggressor",
    "diplo_culture_flex",
)

# Canonical parameter-scope sets matching `scripts/fc_es_policy_opt.py` without coupling imports.
_HEAD_PREFIXES: Tuple[str, ...] = (
    "sub_emb.",
    "verb_emb.",
    "cand_proj.",
    "cand_rel_proj.",
    "action_norm.",
    "action_score_head.",
    "domain_temp_scale",
)
_BRIDGE_PREFIXES: Tuple[str, ...] = (
    "ptr_proj.",
    "rel_act_emb.",
    "act_fc1.",
    "act_fc2.",
    "plan_basis",
    "plan_proj.",
    "world_pma.",
)


def classify_param_scope(param_name: str) -> str:
    """Classify a `PureCivFormer` inference parameter into `head`, `bridge`, or `trunk`."""
    for pref in _HEAD_PREFIXES:
        if param_name == pref or param_name.startswith(pref):
            return "head"
    for pref in _BRIDGE_PREFIXES:
        if param_name == pref or param_name.startswith(pref):
            return "bridge"
    return "trunk"


# ============================================================================
# 1. Exact C++-Parity Ensemble Combination (`v17-tactsearch-avx2` Spec)
# ============================================================================

def combine_ensemble_logits(
    member_logits: Sequence[torch.Tensor],
    cand_mask: torch.Tensor,
    *,
    mode: str = "prob",
    weights: Optional[Sequence[float]] = None,
) -> torch.Tensor:
    """Combine `K` member logit tensors `[B, C]` matching `CivFullControlNet.h:4556-4627`.

    - `mode='prob'`: masked softmax per member -> weighted probability mixture -> `log(clamp(p, 1e-12))`
    - `mode='logit'`: masked mean-centered logits per member -> weighted average
    """
    k = len(member_logits)
    if k < 1:
        raise ValueError("combine_ensemble_logits requires at least 1 member")
    if k > MAX_V17_ENSEMBLE_MEMBERS:
        raise ValueError(
            f"v17-tactsearch-avx2 supports at most {MAX_V17_ENSEMBLE_MEMBERS} ensemble members (got {k})"
        )
    mode_lo = str(mode).strip().lower()
    if mode_lo not in ("prob", "logit"):
        raise ValueError(f"Unknown ensemble mode {mode!r} (expected 'prob' or 'logit')")

    if weights is None:
        w = [1.0 / float(k)] * k
    else:
        if len(weights) != k:
            raise ValueError(f"weights length {len(weights)} != number of members {k}")
        w_raw = [float(x) for x in weights]
        if any(x < 0.0 or not math.isfinite(x) for x in w_raw):
            raise ValueError(f"Ensemble weights must be finite and non-negative: {weights}")
        w_sum = sum(w_raw)
        if w_sum <= 0.0:
            raise ValueError("Ensemble weights must sum to > 0")
        w = [x / w_sum for x in w_raw]

    mask = cand_mask.to(dtype=torch.bool)
    mask_f = mask.to(dtype=torch.float64)
    denom = mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    accum = torch.zeros(member_logits[0].shape, dtype=torch.float64, device=member_logits[0].device)

    for logits_raw, wi in zip(member_logits, w):
        lg = logits_raw.to(dtype=torch.float64)
        if mode_lo == "logit":
            mean_v = (torch.where(mask, lg, torch.zeros_like(lg)).sum(dim=-1, keepdim=True)) / denom
            centered = torch.where(mask, lg - mean_v, torch.zeros_like(lg))
            accum = accum + centered * wi
        else:
            masked_lg = lg.masked_fill(~mask, -1e9)
            max_v = masked_lg.max(dim=-1, keepdim=True).values
            shifted = torch.where(mask, lg - max_v, torch.full_like(lg, -1e9))
            exp_v = torch.where(mask, torch.exp(shifted), torch.zeros_like(lg))
            sum_e = exp_v.sum(dim=-1, keepdim=True)
            probs = torch.where(sum_e > 1e-30, exp_v / sum_e.clamp(min=1e-30), mask_f / denom)
            accum = accum + probs * wi

    if mode_lo == "logit":
        out = torch.where(mask, accum, torch.full_like(accum, -1e9))
    else:
        out = torch.where(mask, torch.log(accum.clamp(min=1e-12)), torch.full_like(accum, -1e9))
    return out.to(dtype=member_logits[0].dtype)


def format_v17_ensemble_env(
    member_paths: Sequence[Path | str],
    *,
    mode: str = "prob",
) -> Dict[str, str]:
    """Return the exact `v17` runtime environment spec for an N-model ensemble (1 <= N <= 8).

    `primary_checkpoint` is passed as the main `--checkpoint` to `fc_eval.py` / `fc_eval_fleet.py`,
    while `CIV5_FC_ENSEMBLE_WEIGHTS` carries the colon-separated extra models (up to 7).
    """
    paths = [str(Path(p)) for p in member_paths]
    if not paths:
        raise ValueError("member_paths must be non-empty")
    if len(paths) > MAX_V17_ENSEMBLE_MEMBERS:
        raise ValueError(
            f"v17 supports at most {MAX_V17_ENSEMBLE_MEMBERS} ensemble members (got {len(paths)})"
        )
    mode_lo = str(mode).strip().lower()
    if mode_lo not in ("prob", "logit"):
        raise ValueError(f"Invalid mode {mode!r}")
    out: Dict[str, str] = {
        "PRIMARY_CHECKPOINT": paths[0],
        "CIV5_FC_ENSEMBLE_MODE": mode_lo,
    }
    if len(paths) > 1:
        out["CIV5_FC_ENSEMBLE_WEIGHTS"] = ":".join(paths[1:])
    else:
        out["CIV5_FC_ENSEMBLE_WEIGHTS"] = ""
    return out


# ============================================================================
# 2. Scoped Weight-Delta Orthogonality Analyzer
# ============================================================================

def _flatten_scope_deltas(
    model: PureCivFormer,
    anchor: PureCivFormer,
) -> Dict[str, np.ndarray]:
    anchor_map = {n: t.detach().cpu().float().numpy() for n, t in anchor.iter_inference_tensors()}
    buckets: Dict[str, List[np.ndarray]] = {"all": [], "head": [], "bridge": [], "trunk": []}
    for name, tensor in model.iter_inference_tensors():
        if name not in anchor_map:
            continue
        arr = tensor.detach().cpu().float().numpy()
        ref = anchor_map[name]
        if arr.shape != ref.shape:
            continue
        diff = (arr - ref).astype(np.float64, copy=False).reshape(-1)
        buckets["all"].append(diff)
        buckets[classify_param_scope(name)].append(diff)
    return {
        k: (np.concatenate(v, axis=0) if v else np.zeros(0, dtype=np.float64))
        for k, v in buckets.items()
    }


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def compute_weight_orthogonality(
    models: Mapping[str, PureCivFormer],
    anchor: PureCivFormer,
    *,
    correlated_threshold: float = 0.55,
) -> Dict[str, Any]:
    """Compute per-scope delta norms & pairwise delta cosine similarity matrices vs `anchor`.

    Flags correlated pairs (`cos > correlated_threshold`, e.g. correlated ES siblings `cos=+0.73`).
    """
    names = list(models.keys())
    deltas = {name: _flatten_scope_deltas(models[name], anchor) for name in names}
    norms: Dict[str, Dict[str, float]] = {}
    for name in names:
        norms[name] = {
            scope: round(float(np.linalg.norm(deltas[name][scope])), 6)
            for scope in ("all", "head", "bridge", "trunk")
        }

    matrices: Dict[str, Dict[str, Dict[str, float]]] = {}
    correlated_pairs: List[Dict[str, Any]] = []
    for scope in ("all", "head", "bridge", "trunk"):
        mat: Dict[str, Dict[str, float]] = {n: {} for n in names}
        for i, ni in enumerate(names):
            for j, nj in enumerate(names):
                if i == j:
                    c = 1.0 if norms[ni][scope] > 1e-12 else 0.0
                else:
                    c = _cosine_sim(deltas[ni][scope], deltas[nj][scope])
                mat[ni][nj] = round(c, 5)
                if scope == "all" and i < j and c > float(correlated_threshold):
                    correlated_pairs.append(
                        {"a": ni, "b": nj, "delta_cos_all": round(c, 5)}
                    )
        matrices[scope] = mat

    return {
        "names": names,
        "correlated_threshold": float(correlated_threshold),
        "delta_l2_norms": norms,
        "cosine_matrices": matrices,
        "correlated_pairs": correlated_pairs,
    }


# ============================================================================
# 3. Zero-Rollout FoW Shard Ensemble & Value-Critic Screener
# ============================================================================

def classify_game_phase(turn: int) -> str:
    """Bucket a Civ V turn into canonical game phases: `early <= T80`, `mid T81-T180`, `late > T180`."""
    t = int(turn)
    if t <= 80:
        return "early"
    if t <= 180:
        return "mid"
    return "late"


def compute_pairwise_jsd_and_disagreement(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    cand_mask: torch.Tensor,
    sub_ids: Optional[np.ndarray] = None,
    turns: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute masked Jensen-Shannon divergence (nats) and top-1 disagreement overall, by subsystem, and by phase."""
    mask = cand_mask.to(dtype=torch.bool)
    la = logits_a.float().masked_fill(~mask, -1e9)
    lb = logits_b.float().masked_fill(~mask, -1e9)
    pa = F.softmax(la, dim=-1)
    pb = F.softmax(lb, dim=-1)
    pm = 0.5 * (pa + pb)
    eps = 1e-12
    kl_am = torch.where(mask & (pa > eps), pa * (torch.log(pa.clamp(min=eps)) - torch.log(pm.clamp(min=eps))), torch.zeros_like(pa)).sum(dim=-1)
    kl_bm = torch.where(mask & (pb > eps), pb * (torch.log(pb.clamp(min=eps)) - torch.log(pm.clamp(min=eps))), torch.zeros_like(pb)).sum(dim=-1)
    jsd = (0.5 * (kl_am + kl_bm)).clamp(min=0.0).detach().cpu().numpy()

    top_a = la.argmax(dim=-1).detach().cpu().numpy()
    top_b = lb.argmax(dim=-1).detach().cpu().numpy()
    disagree = (top_a != top_b).astype(np.float64)

    by_sub: Dict[str, Dict[str, float]] = {}
    if sub_ids is not None and len(sub_ids) == len(jsd):
        s_arr = np.asarray(sub_ids, dtype=np.int64)
        for s in np.unique(s_arr).tolist():
            sel = s_arr == s
            by_sub[str(int(s))] = {
                "n": int(np.sum(sel)),
                "mean_jsd": round(float(np.mean(jsd[sel])), 6),
                "top1_disagree": round(float(np.mean(disagree[sel])), 5),
            }

    by_phase: Dict[str, Dict[str, float]] = {}
    if turns is not None and len(turns) == len(jsd):
        t_arr = np.asarray(turns, dtype=np.int64)
        phase_masks = {
            "early": t_arr <= 80,
            "mid": (t_arr > 80) & (t_arr <= 180),
            "late": t_arr > 180,
        }
        for pname, sel in phase_masks.items():
            cnt = int(np.sum(sel))
            if cnt > 0:
                by_phase[pname] = {
                    "n": cnt,
                    "mean_jsd": round(float(np.mean(jsd[sel])), 6),
                    "top1_disagree": round(float(np.mean(disagree[sel])), 5),
                }

    return {
        "n_rows": int(len(jsd)),
        "mean_jsd": round(float(np.mean(jsd)) if len(jsd) else 0.0, 6),
        "top1_disagree": round(float(np.mean(disagree)) if len(disagree) else 0.0, 5),
        "by_subsystem": by_sub,
        "by_phase": by_phase,
    }


def compute_within_opening_action_margin(
    logits: torch.Tensor,
    cand_mask: torch.Tensor,
    action_idx: np.ndarray,
    source_seed: np.ndarray,
    official_outcome: np.ndarray,
    *,
    row_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute within-opening winning-vs-losing action log-prob margin `D` on mixed openings.

    Higher `D` means the policy/ensemble assigns higher log-probability to actions taken in
    winning trajectories than to actions taken in losing trajectories on the same `source_seed`.
    """
    mask = cand_mask.to(dtype=torch.bool)
    masked_lg = logits.float().masked_fill(~mask, -1e9)
    log_p = F.log_softmax(masked_lg, dim=-1)
    act = torch.as_tensor(np.asarray(action_idx, dtype=np.int64), device=logits.device).clamp(
        min=0, max=logits.shape[-1] - 1
    )
    chosen_lp = log_p.gather(dim=-1, index=act.unsqueeze(-1)).squeeze(-1).detach().cpu().numpy().astype(np.float64)

    ss = np.asarray(source_seed, dtype=np.int64)
    yo = (np.asarray(official_outcome, dtype=np.int8) > 0).astype(np.int8)
    rw = np.ones_like(chosen_lp, dtype=np.float64) if row_weights is None else np.asarray(row_weights, dtype=np.float64)

    margins: List[float] = []
    for seed_val in np.unique(ss).tolist():
        sel = ss == seed_val
        w_sel = sel & (yo == 1)
        l_sel = sel & (yo == 0)
        if not np.any(w_sel) or not np.any(l_sel):
            continue
        w_den = float(np.sum(rw[w_sel]))
        l_den = float(np.sum(rw[l_sel]))
        if w_den <= 1e-12 or l_den <= 1e-12:
            continue
        w_lp = float(np.sum(chosen_lp[w_sel] * rw[w_sel]) / w_den)
        l_lp = float(np.sum(chosen_lp[l_sel] * rw[l_sel]) / l_den)
        margins.append(w_lp - l_lp)

    if not margins:
        return {"n_mixed_openings": 0, "mean_D": 0.0, "std_D": 0.0, "frac_pos": 0.0}
    arr = np.asarray(margins, dtype=np.float64)
    return {
        "n_mixed_openings": int(arr.size),
        "mean_D": round(float(np.mean(arr)), 6),
        "std_D": round(float(np.std(arr)), 6),
        "frac_pos": round(float(np.mean(arr > 0.0)), 5),
    }


def compute_critic_advantage_alignment(
    logits: torch.Tensor,
    cand_mask: torch.Tensor,
    action_idx: np.ndarray,
    critic_advantages: np.ndarray,
    *,
    min_abs_adv: float = 1e-4,
) -> Dict[str, Any]:
    """Measure pure-critic turning-point alignment: mean chosen action log-prob on critic-positive
    minus critic-negative transitions (zero dependence on `official_outcome`).
    """
    mask = cand_mask.to(dtype=torch.bool)
    masked_lg = logits.float().masked_fill(~mask, -1e9)
    log_p = F.log_softmax(masked_lg, dim=-1)
    act = torch.as_tensor(np.asarray(action_idx, dtype=np.int64), device=logits.device).clamp(
        min=0, max=logits.shape[-1] - 1
    )
    chosen_lp = log_p.gather(dim=-1, index=act.unsqueeze(-1)).squeeze(-1).detach().cpu().numpy().astype(np.float64)
    adv = np.asarray(critic_advantages, dtype=np.float64)
    pos = adv > float(min_abs_adv)
    neg = adv < -float(min_abs_adv)
    if not np.any(pos) or not np.any(neg):
        return {"n_pos": int(np.sum(pos)), "n_neg": int(np.sum(neg)), "critic_lp_gap": 0.0, "adv_corr": 0.0}
    gap = float(np.mean(chosen_lp[pos]) - np.mean(chosen_lp[neg]))
    std_lp = float(np.std(chosen_lp))
    std_adv = float(np.std(adv))
    corr = float(np.corrcoef(chosen_lp, adv)[0, 1]) if (std_lp > 1e-12 and std_adv > 1e-12) else 0.0
    return {
        "n_pos": int(np.sum(pos)),
        "n_neg": int(np.sum(neg)),
        "critic_lp_gap": round(gap, 6),
        "adv_corr": round(corr, 5),
    }


def rank_ensemble_subsets_from_logits(
    member_logits: Mapping[str, torch.Tensor],
    cand_mask: torch.Tensor,
    action_idx: np.ndarray,
    source_seed: np.ndarray,
    official_outcome: np.ndarray,
    *,
    primary_name: str,
    mode: str = "prob",
    min_k: int = 2,
    max_k: int = 4,
    sub_ids: Optional[np.ndarray] = None,
    turns: Optional[np.ndarray] = None,
    critic_advantages: Optional[np.ndarray] = None,
    weight_cos_matrix: Optional[Mapping[str, Mapping[str, float]]] = None,
    max_delta_cos: float = 0.55,
    hard_cos_reject: bool = False,
    cos_soft_penalty: float = 0.01,
    diversity_weight: float = 0.02,
    disagreement_weight: float = 0.02,
    critic_weight: float = 0.50,
    member_paths: Optional[Mapping[str, Path | str]] = None,
) -> Dict[str, Any]:
    """Screen all candidate subsets of size `min_k..max_k` containing `primary_name` at `$0` rollout cost.

    Behavioral-complementarity-first policy:
      - By default (`hard_cos_reject=False`), weight cosine (`cos > max_delta_cos`) is treated as a
        **soft diagnostic warning & mild tie-breaker**, never hard-rejecting behaviorally diverse
        specialists (measured via JSD, subsystem/phase top-1 disagreement, and within-opening lift).
      - Setting `hard_cos_reject=True` (opt-in `--hard-max-cos`) strictly blocks any subset with
        `max_pair_cos > max_delta_cos`.
    """
    names = list(member_logits.keys())
    if primary_name not in member_logits:
        raise ValueError(f"primary_name {primary_name!r} not in member_logits keys {names}")
    max_k = min(int(max_k), len(names), MAX_V17_ENSEMBLE_MEMBERS)
    min_k = max(1, min(int(min_k), max_k))

    # 1. Single-model baselines
    singles: Dict[str, Dict[str, Any]] = {}
    for name in names:
        m_margin = compute_within_opening_action_margin(
            member_logits[name], cand_mask, action_idx, source_seed, official_outcome
        )
        entry: Dict[str, Any] = {"margin": m_margin}
        if critic_advantages is not None:
            entry["critic"] = compute_critic_advantage_alignment(
                member_logits[name], cand_mask, action_idx, critic_advantages
            )
        singles[name] = entry

    primary_D = float(singles[primary_name]["margin"]["mean_D"])
    primary_C = (
        float(singles[primary_name]["critic"]["critic_lp_gap"])
        if critic_advantages is not None
        else 0.0
    )

    # 2. Pairwise behavioral diversity (JSD + subsystem & phase top-1 disagreement)
    pairwise_div: Dict[str, Dict[str, Any]] = {}
    for a, b in itertools.combinations(names, 2):
        div = compute_pairwise_jsd_and_disagreement(
            member_logits[a], member_logits[b], cand_mask, sub_ids=sub_ids, turns=turns
        )
        pairwise_div[f"{a}__vs__{b}"] = div

    def _pair_div(a: str, b: str) -> Dict[str, Any]:
        k1 = f"{a}__vs__{b}"
        return pairwise_div[k1] if k1 in pairwise_div else pairwise_div[f"{b}__vs__{a}"]

    # 3. Screen all subsets of size min_k..max_k anchored on primary_name
    others = [n for n in names if n != primary_name]
    ranked: List[Dict[str, Any]] = []
    rejected_correlated: List[Dict[str, Any]] = []
    cos_warnings: List[Dict[str, Any]] = []

    for k in range(min_k, max_k + 1):
        for tail in itertools.combinations(others, k - 1):
            subset = (primary_name,) + tail
            max_pair_cos: Optional[float] = None
            cos_warning = False
            cos_pen = 0.0
            if weight_cos_matrix is not None and len(subset) >= 2:
                pair_cos_vals = [
                    float(weight_cos_matrix.get(a, {}).get(b, 0.0))
                    for a, b in itertools.combinations(subset, 2)
                ]
                max_pair_cos = max(pair_cos_vals) if pair_cos_vals else 0.0
                if max_pair_cos > float(max_delta_cos):
                    if hard_cos_reject:
                        rejected_correlated.append(
                            {
                                "members": list(subset),
                                "k": k,
                                "max_pair_cos": round(max_pair_cos, 5),
                                "reason": f"max_pair_cos {max_pair_cos:.3f} > {max_delta_cos:.3f}",
                            }
                        )
                        continue
                    cos_warning = True
                    cos_pen = float(cos_soft_penalty) * (max_pair_cos - float(max_delta_cos))
                    cos_warnings.append(
                        {
                            "members": list(subset),
                            "k": k,
                            "max_pair_cos": round(max_pair_cos, 5),
                            "soft_penalty": round(cos_pen, 6),
                            "warning": (
                                f"soft weight-cosine warning: max_pair_cos={max_pair_cos:.3f} "
                                f"> {max_delta_cos:.3f} (retained for behavioral evaluation)"
                            ),
                        }
                    )

            ens_lg = combine_ensemble_logits(
                [member_logits[m] for m in subset], cand_mask, mode=mode
            )
            margin = compute_within_opening_action_margin(
                ens_lg, cand_mask, action_idx, source_seed, official_outcome
            )
            delta_D = float(margin["mean_D"]) - primary_D

            critic_info: Optional[Dict[str, Any]] = None
            delta_C = 0.0
            if critic_advantages is not None:
                critic_info = compute_critic_advantage_alignment(
                    ens_lg, cand_mask, action_idx, critic_advantages
                )
                delta_C = float(critic_info["critic_lp_gap"]) - primary_C

            phase_disagree_summary: Dict[str, float] = {}
            sub_disagree_summary: Dict[str, float] = {}
            if len(subset) >= 2:
                pair_divs = [_pair_div(a, b) for a, b in itertools.combinations(subset, 2)]
                mean_jsd = float(np.mean([d["mean_jsd"] for d in pair_divs]))
                mean_disagree = float(np.mean([d["top1_disagree"] for d in pair_divs]))
                for pname in ("early", "mid", "late"):
                    pvals = [
                        float(d["by_phase"][pname]["top1_disagree"])
                        for d in pair_divs
                        if pname in d.get("by_phase", {})
                    ]
                    if pvals:
                        phase_disagree_summary[pname] = round(float(np.mean(pvals)), 5)
                all_subs = sorted({sk for d in pair_divs for sk in d.get("by_subsystem", {}).keys()})
                for sk in all_subs:
                    svals = [
                        float(d["by_subsystem"][sk]["top1_disagree"])
                        for d in pair_divs
                        if sk in d.get("by_subsystem", {})
                    ]
                    if svals:
                        sub_disagree_summary[sk] = round(float(np.mean(svals)), 5)
            else:
                mean_jsd = 0.0
                mean_disagree = 0.0

            screen_score = (
                delta_D
                + (float(critic_weight) * delta_C if critic_advantages is not None else 0.0)
                + float(diversity_weight) * mean_jsd
                + float(disagreement_weight) * mean_disagree
                - cos_pen
            )
            rec: Dict[str, Any] = {
                "members": list(subset),
                "k": k,
                "mode": mode,
                "screen_score": round(screen_score, 6),
                "delta_D_vs_primary": round(delta_D, 6),
                "margin": margin,
                "mean_pair_jsd": round(mean_jsd, 6),
                "mean_pair_top1_disagree": round(mean_disagree, 5),
                "phase_disagreement": phase_disagree_summary,
                "subsystem_disagreement": sub_disagree_summary,
                "max_pair_cos": round(max_pair_cos, 5) if max_pair_cos is not None else None,
                "cos_warning": cos_warning,
                "cos_soft_penalty": round(cos_pen, 6),
            }
            if critic_info is not None:
                rec["critic"] = critic_info
                rec["delta_critic_gap_vs_primary"] = round(delta_C, 6)
            if member_paths is not None and all(m in member_paths for m in subset):
                rec["v17_env"] = format_v17_ensemble_env(
                    [member_paths[m] for m in subset], mode=mode
                )
            ranked.append(rec)

    ranked.sort(key=lambda r: float(r["screen_score"]), reverse=True)
    return {
        "primary_name": primary_name,
        "mode": mode,
        "hard_cos_reject": bool(hard_cos_reject),
        "max_delta_cos": float(max_delta_cos),
        "singles": singles,
        "pairwise_diversity": pairwise_div,
        "ranked_subsets": ranked,
        "rejected_correlated": rejected_correlated,
        "cos_warnings": cos_warnings,
    }


# ============================================================================
# 4. Quality-Diversity (6D BD, Seed Complementarity, MAP-Elites & NSRA-ES)
# ============================================================================

@dataclasses.dataclass(frozen=True)
class BehavioralDescriptor:
    """FoW-verified 6D Behavioral Descriptor extracted from `eval_games.jsonl` rows."""

    name: str
    n_valid_games: int
    n_rejected_invalid: int
    overall_wr: float
    pangaea_wr: float
    archipelago_wr: float
    cap_kept_rate: float
    combat_kd: float
    naval_kd: float
    eco_tempo: float
    niche_scores: Dict[str, float]
    checkpoint_path: Optional[str] = None
    avg_cities_captured: float = 0.0
    non_space_wr: float = 0.0

    def vector(self) -> np.ndarray:
        return np.array(
            [
                self.pangaea_wr,
                self.archipelago_wr,
                self.cap_kept_rate,
                self.combat_kd,
                self.naval_kd,
                self.eco_tempo,
            ],
            dtype=np.float64,
        )

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "BehavioralDescriptor":
        return cls(
            name=str(d["name"]),
            n_valid_games=int(d["n_valid_games"]),
            n_rejected_invalid=int(d.get("n_rejected_invalid", 0)),
            overall_wr=float(d["overall_wr"]),
            pangaea_wr=float(d["pangaea_wr"]),
            archipelago_wr=float(d["archipelago_wr"]),
            cap_kept_rate=float(d["cap_kept_rate"]),
            combat_kd=float(d["combat_kd"]),
            naval_kd=float(d["naval_kd"]),
            eco_tempo=float(d["eco_tempo"]),
            niche_scores={str(k): float(v) for k, v in dict(d.get("niche_scores", {})).items()},
            checkpoint_path=d.get("checkpoint_path"),
            avg_cities_captured=float(d.get("avg_cities_captured", 0.0)),
            non_space_wr=float(d.get("non_space_wr", 0.0)),
        )


def is_valid_fow_game_row(row: Mapping[str, Any]) -> bool:
    """Return True iff an `eval_games.jsonl` row passed strict zero-leak FoW & validity gates."""
    if int(row.get("cp_leak", 0) or 0) > 0:
        return False
    if row.get("summary_valid") is False:
        return False
    rc = row.get("rc", 0)
    if rc is not None and int(rc) != 0:
        return False
    return True


def _row_won(row: Mapping[str, Any]) -> bool:
    if "official_win" in row and row["official_win"] is not None:
        return bool(row["official_win"])
    if "won" in row and row["won"] is not None:
        return bool(row["won"])
    if "official_outcome" in row and row["official_outcome"] is not None:
        return int(row["official_outcome"]) > 0
    return False


def _row_cap_lost(row: Mapping[str, Any]) -> bool:
    if "cap_lost" in row and row["cap_lost"] is not None:
        return bool(row["cap_lost"])
    if "capital_lost" in row and row["capital_lost"] is not None:
        return bool(row["capital_lost"])
    return False


def load_eval_games_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))
    return rows


def extract_behavioral_descriptor(
    name: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    checkpoint_path: Optional[str] = None,
    kd_shrinkage: float = 4.0,
) -> BehavioralDescriptor:
    """Compute a FoW-verified 6D Behavioral Descriptor and 6 MAP-Elites niche scores from game logs."""
    valid = [r for r in rows if is_valid_fow_game_row(r)]
    n_rej = len(rows) - len(valid)
    if not valid:
        raise ValueError(f"Policy {name!r} has 0 valid zero-leak game rows (rejected={n_rej})")

    wins = [1.0 if _row_won(r) else 0.0 for r in valid]
    overall_wr = float(np.mean(wins))

    def _map_wr(target: str) -> float:
        sub = [1.0 if _row_won(r) else 0.0 for r in valid if str(r.get("map", "")).strip().lower() == target]
        return float(np.mean(sub)) if sub else overall_wr

    pangaea_wr = _map_wr("pangaea")
    archipelago_wr = _map_wr("archipelago")
    cap_kept_rate = float(np.mean([0.0 if _row_cap_lost(r) else 1.0 for r in valid]))

    tot_k = sum(float(r.get("major_combat_kills", r.get("kills", 0)) or 0.0) for r in valid)
    tot_l = sum(float(r.get("major_combat_losses", r.get("losses", 0)) or 0.0) for r in valid)
    combat_kd = float(tot_k / (tot_l + float(kd_shrinkage)))

    nav_k = sum(float(r.get("units_killed_naval", r.get("naval_kills", 0)) or 0.0) for r in valid)
    nav_l = sum(float(r.get("units_lost_naval", r.get("naval_losses", 0)) or 0.0) for r in valid)
    naval_kd = float(nav_k / (nav_l + float(kd_shrinkage)))

    edu_turns = [
        float(r["edu_turn"])
        for r in valid
        if r.get("edu_turn") is not None and float(r["edu_turn"]) > 0
    ]
    t200_scis = [
        float(r["t200_sci"])
        for r in valid
        if r.get("t200_sci") is not None and float(r["t200_sci"]) > 0
    ]
    edu_score = (
        float(np.clip((135.0 - float(np.median(edu_turns))) / 50.0, 0.0, 1.0))
        if edu_turns
        else 0.0
    )
    sci_score = (
        float(np.clip(float(np.median(t200_scis)) / 500.0, 0.0, 1.0))
        if t200_scis
        else 0.0
    )
    if edu_turns and t200_scis:
        eco_tempo = 0.5 * edu_score + 0.5 * sci_score
    else:
        eco_tempo = edu_score if edu_turns else sci_score

    avg_cities_cap = float(np.mean([max(0.0, float(r.get("cities_captured") or 0.0)) for r in valid]))
    non_space_wins = sum(
        1
        for r in valid
        if _row_won(r)
        and str(r.get("victory_type") or "").strip().upper()
        in ("DOM", "DOMINATION", "DIPLO", "DIPLOMATIC", "CULT", "CULTURE")
    )
    non_space_wr = float(non_space_wins) / float(len(valid))

    niche_scores = {
        "pangaea_survivor": round(0.55 * pangaea_wr + 0.30 * cap_kept_rate + 0.15 * min(combat_kd, 2.0) / 2.0, 6),
        "archipelago_naval": round(0.60 * archipelago_wr + 0.25 * min(naval_kd, 2.5) / 2.5 + 0.15 * cap_kept_rate, 6),
        "science_tempo": round(0.55 * overall_wr + 0.35 * eco_tempo + 0.10 * cap_kept_rate, 6),
        "balanced_generalist": round(0.65 * overall_wr + 0.20 * cap_kept_rate + 0.15 * eco_tempo, 6),
        "conquest_aggressor": round(
            0.40 * overall_wr
            + 0.30 * min(avg_cities_cap / 2.0, 1.0)
            + 0.20 * min(combat_kd, 2.0) / 2.0
            + 0.10 * cap_kept_rate,
            6,
        ),
        "diplo_culture_flex": round(
            0.40 * overall_wr
            + 0.35 * min(non_space_wr / 0.15, 1.0)
            + 0.15 * eco_tempo
            + 0.10 * cap_kept_rate,
            6,
        ),
    }

    return BehavioralDescriptor(
        name=name,
        n_valid_games=len(valid),
        n_rejected_invalid=n_rej,
        overall_wr=round(overall_wr, 6),
        pangaea_wr=round(pangaea_wr, 6),
        archipelago_wr=round(archipelago_wr, 6),
        cap_kept_rate=round(cap_kept_rate, 6),
        combat_kd=round(combat_kd, 6),
        naval_kd=round(naval_kd, 6),
        eco_tempo=round(eco_tempo, 6),
        niche_scores=niche_scores,
        checkpoint_path=checkpoint_path,
        avg_cities_captured=round(avg_cities_cap, 6),
        non_space_wr=round(non_space_wr, 6),
    )


def _row_phase_label(row: Mapping[str, Any]) -> str:
    """Resolve canonical game phase (`early`, `mid`, `late`) from explicit `phase` or turn fields."""
    raw_phase = row.get("phase")
    if raw_phase is not None and str(raw_phase).strip():
        p = str(raw_phase).strip().lower()
        if p in ("early", "mid", "late"):
            return p
    for key in ("cap_loss_turn", "end_turn", "turn"):
        v = row.get(key)
        if v is not None:
            try:
                iv = int(v)
                if iv > 0:
                    return classify_game_phase(iv)
            except (TypeError, ValueError):
                pass
    return "mid"


def _row_turn_value(row: Mapping[str, Any]) -> Optional[int]:
    for key in ("end_turn", "turn", "cap_loss_turn"):
        v = row.get(key)
        if v is not None:
            try:
                iv = int(v)
                if iv > 0:
                    return iv
            except (TypeError, ValueError):
                pass
    return None


def compute_seed_complementarity(
    policy_rows: Mapping[str, Sequence[Mapping[str, Any]]],
) -> Dict[str, Any]:
    """Compute aligned-seed behavioral complementarity across policies.

    Measures:
      - Discordant-win union lift (`a_only_wins`, `b_only_wins`, `union_wr`, `marginal_union_gain_pp`)
      - Error-set decorrelation (`error_jaccard_distance = 1 - |L_a ∩ L_b| / |L_a ∪ L_b|`)
      - Map-type complementarity (per-map WR divergence & map-routed gain across Pangaea/Continents/Archipelago)
      - Phase-loss disagreement (`early <= T80`, `mid T81-T180`, `late > T180` failure-phase TV distance)
    """
    names = list(policy_rows.keys())
    seed_rows: Dict[str, Dict[Tuple[str, int], Mapping[str, Any]]] = {}
    for name, rows in policy_rows.items():
        mp: Dict[Tuple[str, int], Mapping[str, Any]] = {}
        for r in rows:
            if not is_valid_fow_game_row(r):
                continue
            if "seed" not in r:
                continue
            key = (str(r.get("difficulty", "unknown")).strip().lower(), int(r["seed"]))
            mp[key] = r
        seed_rows[name] = mp

    shared_keys = set.intersection(*(set(v.keys()) for v in seed_rows.values())) if names else set()
    shared_sorted = sorted(shared_keys)
    n_shared = len(shared_sorted)

    indiv_wr: Dict[str, float] = {}
    win_vecs: Dict[str, np.ndarray] = {}
    per_map_wr: Dict[str, Dict[str, float]] = {}
    per_phase_loss_profile: Dict[str, Dict[str, float]] = {}

    # Canonical map per shared seed (read from first policy having a non-empty map label)
    seed_maps: Dict[Tuple[str, int], str] = {}
    for k in shared_sorted:
        m_val = "unknown"
        for name in names:
            raw_m = str(seed_rows[name][k].get("map", "")).strip().lower()
            if raw_m:
                m_val = raw_m
                break
        seed_maps[k] = m_val

    unique_maps = sorted(set(seed_maps.values()))

    for name in names:
        vec = np.array([1 if _row_won(seed_rows[name][k]) else 0 for k in shared_sorted], dtype=np.int8)
        win_vecs[name] = vec
        indiv_wr[name] = round(float(np.mean(vec)) if n_shared else 0.0, 6)

        m_wr: Dict[str, float] = {}
        for m in unique_maps:
            m_idxs = [i for i, k in enumerate(shared_sorted) if seed_maps[k] == m]
            if m_idxs:
                m_wr[m] = round(float(np.mean(vec[m_idxs])), 6)
        per_map_wr[name] = m_wr

        phase_counts = {"early": 0, "mid": 0, "late": 0}
        n_lost = 0
        for i, k in enumerate(shared_sorted):
            if vec[i] == 0:
                n_lost += 1
                phase_counts[_row_phase_label(seed_rows[name][k])] += 1
        if n_lost > 0:
            per_phase_loss_profile[name] = {
                p: round(float(phase_counts[p]) / float(n_lost), 5)
                for p in ("early", "mid", "late")
            }
        else:
            per_phase_loss_profile[name] = {"early": 0.0, "mid": 0.0, "late": 0.0}

    pairwise: Dict[str, Dict[str, Any]] = {}
    for a, b in itertools.combinations(names, 2):
        va, vb = win_vecs[a], win_vecs[b]
        a_only = int(np.sum((va == 1) & (vb == 0)))
        b_only = int(np.sum((va == 0) & (vb == 1)))
        both = int(np.sum((va == 1) & (vb == 1)))
        union = a_only + b_only + both
        best_single = max(int(np.sum(va)), int(np.sum(vb)))

        # Error-set Jaccard distance on lost seeds (1.0 = disjoint failures, 0.0 = identical failures)
        la = va == 0
        lb = vb == 0
        err_inter = int(np.sum(la & lb))
        err_union = int(np.sum(la | lb))
        err_jaccard_dist = (1.0 - float(err_inter) / float(err_union)) if err_union > 0 else 0.0

        # Map-type complementarity (mean |WR_a(m) - WR_b(m)| across shared maps + pairwise map-routed lift)
        map_diffs: List[float] = []
        map_routed_wins = 0.0
        for m in unique_maps:
            m_idxs = [i for i, k in enumerate(shared_sorted) if seed_maps[k] == m]
            if not m_idxs:
                continue
            wa = float(np.mean(va[m_idxs]))
            wb = float(np.mean(vb[m_idxs]))
            map_diffs.append(abs(wa - wb))
            map_routed_wins += max(wa, wb) * len(m_idxs)
        map_comp = float(np.mean(map_diffs)) if map_diffs else 0.0
        map_routed_wr = map_routed_wins / max(1, n_shared)
        map_routed_gain_pp = 100.0 * (map_routed_wr - float(best_single) / max(1, n_shared))

        # Phase-loss profile disagreement (Total Variation distance in [0, 1])
        pa = per_phase_loss_profile[a]
        pb = per_phase_loss_profile[b]
        phase_tv = 0.5 * sum(abs(pa[p] - pb[p]) for p in ("early", "mid", "late"))

        pairwise[f"{a}__vs__{b}"] = {
            "n_shared": n_shared,
            "a_only_wins": a_only,
            "b_only_wins": b_only,
            "both_wins": both,
            "discordant": a_only + b_only,
            "discordant_rate": round(float(a_only + b_only) / max(1, n_shared), 5),
            "union_wins": union,
            "union_wr": round(float(union) / max(1, n_shared), 6),
            "marginal_union_gain_pp": round(100.0 * float(union - best_single) / max(1, n_shared), 3),
            "error_jaccard_distance": round(err_jaccard_dist, 5),
            "map_complementarity": round(map_comp, 5),
            "map_routed_gain_pp": round(map_routed_gain_pp, 3),
            "phase_loss_disagreement": round(phase_tv, 5),
        }

    all_union = (
        int(np.sum(np.any(np.stack([win_vecs[n] for n in names], axis=0), axis=0)))
        if names and n_shared
        else 0
    )
    return {
        "names": names,
        "n_shared_seeds": n_shared,
        "individual_shared_wr": indiv_wr,
        "per_map_wr": per_map_wr,
        "per_phase_loss_profile": per_phase_loss_profile,
        "all_union_wins": all_union,
        "all_union_wr": round(float(all_union) / max(1, n_shared), 6),
        "pairwise": pairwise,
    }


def _evaluate_stratified_routing(
    names: Sequence[str],
    shared_sorted: Sequence[Tuple[str, int]],
    win_vecs: Mapping[str, np.ndarray],
    cap_kept_rates: Mapping[str, float],
    overall_wrs: Mapping[str, float],
    strata_by_idx: Sequence[str],
    *,
    min_stratum_games: int = 2,
    cv_leave_one_out: bool = True,
) -> Dict[str, Any]:
    """Evaluate specialist routing across discrete strata (map or game phase) vs uniform averaging."""
    n_shared = len(shared_sorted)
    if n_shared == 0 or not names:
        return {
            "routing_table": {},
            "n_distinct_specialists": 0,
            "routed_wr": 0.0,
            "loo_cv_wr": 0.0,
            "expected_wr_gain_vs_uniform_pp": 0.0,
            "expected_wr_gain_vs_best_single_pp": 0.0,
            "loo_gain_vs_uniform_pp": 0.0,
            "loo_gain_vs_best_single_pp": 0.0,
            "beats_uniform_avg": False,
            "beats_best_single": False,
        }

    best_overall = max(names, key=lambda n: (overall_wrs[n], cap_kept_rates[n], n))
    best_single_wr = float(overall_wrs[best_overall])
    uniform_avg_wr = float(np.mean([overall_wrs[n] for n in names]))

    stratum_indices: Dict[str, List[int]] = {}
    for idx, st in enumerate(strata_by_idx):
        stratum_indices.setdefault(st, []).append(idx)

    routing_table: Dict[str, Dict[str, Any]] = {}
    routed_wins = 0
    for st in sorted(stratum_indices.keys()):
        idxs = stratum_indices[st]
        st_wrs = {n: float(np.mean(win_vecs[n][idxs])) for n in names}
        st_unif = float(np.mean(list(st_wrs.values())))
        st_best_single_on_stratum = float(st_wrs[best_overall])
        if len(idxs) >= max(1, int(min_stratum_games)):
            specialist = max(
                names,
                key=lambda n: (st_wrs[n], overall_wrs[n], cap_kept_rates[n]),
            )
        else:
            specialist = best_overall
        spec_wr = st_wrs[specialist]
        routed_wins += int(np.sum(win_vecs[specialist][idxs]))
        routing_table[st] = {
            "specialist": specialist,
            "n_seeds": len(idxs),
            "specialist_wr": round(spec_wr, 6),
            "uniform_avg_wr": round(st_unif, 6),
            "global_champion_wr": round(st_best_single_on_stratum, 6),
            "gain_vs_uniform_pp": round(100.0 * (spec_wr - st_unif), 3),
            "gain_vs_best_single_pp": round(100.0 * (spec_wr - st_best_single_on_stratum), 3),
        }

    routed_wr = float(routed_wins) / float(n_shared)

    # Leave-one-seed-out CV to verify specialist routing is not tiny-sample overfitting
    loo_wins = 0
    if cv_leave_one_out:
        for i in range(n_shared):
            st = strata_by_idx[i]
            others = [j for j in stratum_indices[st] if j != i]
            if len(others) >= max(1, int(min_stratum_games) - 1):
                chosen = max(
                    names,
                    key=lambda n: (
                        float(np.mean(win_vecs[n][others])),
                        overall_wrs[n],
                        cap_kept_rates[n],
                    ),
                )
            else:
                chosen = best_overall
            loo_wins += int(win_vecs[chosen][i])
        loo_cv_wr = float(loo_wins) / float(n_shared)
    else:
        loo_cv_wr = routed_wr

    distinct_specialists = sorted({v["specialist"] for v in routing_table.values()})
    gain_unif_pp = 100.0 * (routed_wr - uniform_avg_wr)
    gain_single_pp = 100.0 * (routed_wr - best_single_wr)
    loo_gain_unif_pp = 100.0 * (loo_cv_wr - uniform_avg_wr)
    loo_gain_single_pp = 100.0 * (loo_cv_wr - best_single_wr)

    eval_wr = loo_cv_wr if cv_leave_one_out else routed_wr
    return {
        "routing_table": routing_table,
        "distinct_specialists": distinct_specialists,
        "n_distinct_specialists": len(distinct_specialists),
        "routed_wr": round(routed_wr, 6),
        "loo_cv_wr": round(loo_cv_wr, 6),
        "expected_wr_gain_vs_uniform_pp": round(gain_unif_pp, 3),
        "expected_wr_gain_vs_best_single_pp": round(gain_single_pp, 3),
        "loo_gain_vs_uniform_pp": round(loo_gain_unif_pp, 3),
        "loo_gain_vs_best_single_pp": round(loo_gain_single_pp, 3),
        "beats_uniform_avg": bool(eval_wr > uniform_avg_wr + 1e-9),
        "beats_best_single": bool(eval_wr > best_single_wr + 1e-9),
    }


def score_behavioral_moe_routing(
    models_by_name: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    min_stratum_games: int = 2,
    cv_leave_one_out: bool = True,
) -> Dict[str, Any]:
    """Evaluate map-gated and phase-gated MoE specialist routing vs uniform `1/K` averaging.

    Prevents specialist dilution: when model A dominates Pangaea and model B dominates
    Archipelago, uniform `1/K` averaging dilutes both specialists, whereas map-gated routing
    dispatches each certified specialist directly without online search.

    Uses strict FoW-clean valid rows (`cp_leak == 0`) aligned on exact `(difficulty, seed)` keys
    and reports both in-sample and leave-one-seed-out CV expected WR gains.
    """
    names = list(models_by_name.keys())
    if not names:
        raise ValueError("models_by_name must contain at least 1 model")

    seed_rows: Dict[str, Dict[Tuple[str, int], Mapping[str, Any]]] = {}
    for name, rows in models_by_name.items():
        mp: Dict[Tuple[str, int], Mapping[str, Any]] = {}
        for r in rows:
            if not is_valid_fow_game_row(r) or "seed" not in r:
                continue
            key = (str(r.get("difficulty", "unknown")).strip().lower(), int(r["seed"]))
            mp[key] = r
        seed_rows[name] = mp

    shared_sorted = sorted(set.intersection(*(set(v.keys()) for v in seed_rows.values())))
    n_shared = len(shared_sorted)
    if n_shared == 0:
        raise ValueError("models_by_name has 0 shared valid zero-leak seeds")

    win_vecs: Dict[str, np.ndarray] = {}
    overall_wrs: Dict[str, float] = {}
    cap_kept_rates: Dict[str, float] = {}
    for name in names:
        vec = np.array([1 if _row_won(seed_rows[name][k]) else 0 for k in shared_sorted], dtype=np.int8)
        win_vecs[name] = vec
        overall_wrs[name] = float(np.mean(vec))
        cap_kept_rates[name] = float(
            np.mean([0.0 if _row_cap_lost(seed_rows[name][k]) else 1.0 for k in shared_sorted])
        )

    best_single_model = max(names, key=lambda n: (overall_wrs[n], cap_kept_rates[n], n))
    best_single_wr = float(overall_wrs[best_single_model])
    uniform_avg_wr = float(np.mean([overall_wrs[n] for n in names]))

    # Majority-vote & oracle-union reference points on aligned seeds
    stacked = np.stack([win_vecs[n] for n in names], axis=0)  # [K, N]
    k_models = len(names)
    votes = np.sum(stacked, axis=0)
    maj_thresh = k_models / 2.0
    maj_wins = np.where(
        votes > maj_thresh,
        1,
        np.where(votes < maj_thresh, 0, win_vecs[best_single_model]),
    )
    majority_vote_wr = float(np.mean(maj_wins))
    oracle_union_wr = float(np.mean(np.any(stacked > 0, axis=0)))

    # Map strata per shared seed
    map_strata: List[str] = []
    phase_strata: List[str] = []
    for k in shared_sorted:
        m_val = "unknown"
        explicit_phase: Optional[str] = None
        turns_for_seed: List[int] = []
        for n in names:
            row = seed_rows[n][k]
            if m_val == "unknown":
                raw_m = str(row.get("map", "")).strip().lower()
                if raw_m:
                    m_val = raw_m
            if explicit_phase is None and row.get("phase") is not None:
                p_str = str(row.get("phase")).strip().lower()
                if p_str in ("early", "mid", "late"):
                    explicit_phase = p_str
            tv = _row_turn_value(row)
            if tv is not None:
                turns_for_seed.append(tv)
        map_strata.append(m_val)
        if explicit_phase is not None:
            phase_strata.append(explicit_phase)
        elif turns_for_seed:
            phase_strata.append(classify_game_phase(int(round(float(np.median(turns_for_seed))))))
        else:
            phase_strata.append("mid")

    map_routing = _evaluate_stratified_routing(
        names,
        shared_sorted,
        win_vecs,
        cap_kept_rates,
        overall_wrs,
        map_strata,
        min_stratum_games=min_stratum_games,
        cv_leave_one_out=cv_leave_one_out,
    )
    phase_routing = _evaluate_stratified_routing(
        names,
        shared_sorted,
        win_vecs,
        cap_kept_rates,
        overall_wrs,
        phase_strata,
        min_stratum_games=min_stratum_games,
        cv_leave_one_out=cv_leave_one_out,
    )

    map_score = float(map_routing["loo_cv_wr"] if cv_leave_one_out else map_routing["routed_wr"])
    phase_score = float(phase_routing["loo_cv_wr"] if cv_leave_one_out else phase_routing["routed_wr"])
    best_routed_wr = max(map_score, phase_score)
    dilution_loss_pp = round(max(0.0, (best_routed_wr - uniform_avg_wr) * 100.0), 3)

    if (
        map_routing["n_distinct_specialists"] >= 2
        and map_routing["beats_uniform_avg"]
        and map_routing["beats_best_single"]
        and map_score >= phase_score
    ):
        rec_strategy = "map_gated_moe"
        rec_reason = (
            f"Map-gated MoE routing ({map_routing['n_distinct_specialists']} specialists) achieves "
            f"{100.0 * map_score:.1f}% CV WR (+{map_routing['loo_gain_vs_uniform_pp']:.1f}pp vs 1/K uniform, "
            f"+{map_routing['loo_gain_vs_best_single_pp']:.1f}pp vs best single {best_single_model})."
        )
    elif (
        phase_routing["n_distinct_specialists"] >= 2
        and phase_routing["beats_uniform_avg"]
        and phase_routing["beats_best_single"]
    ):
        rec_strategy = "phase_gated_moe"
        rec_reason = (
            f"Phase-gated MoE routing ({phase_routing['n_distinct_specialists']} specialists) achieves "
            f"{100.0 * phase_score:.1f}% CV WR (+{phase_routing['loo_gain_vs_uniform_pp']:.1f}pp vs 1/K uniform, "
            f"+{phase_routing['loo_gain_vs_best_single_pp']:.1f}pp vs best single {best_single_model})."
        )
    else:
        rec_strategy = "uniform_ensemble_or_single"
        rec_reason = (
            f"No multi-specialist routing beat both uniform average ({100.0 * uniform_avg_wr:.1f}%) "
            f"and best single {best_single_model} ({100.0 * best_single_wr:.1f}%) under LOO-CV."
        )

    return {
        "n_models": k_models,
        "models": names,
        "n_shared_seeds": n_shared,
        "individual_wr": {n: round(overall_wrs[n], 6) for n in names},
        "uniform_avg_wr": round(uniform_avg_wr, 6),
        "best_single_model": best_single_model,
        "best_single_wr": round(best_single_wr, 6),
        "majority_vote_wr": round(majority_vote_wr, 6),
        "oracle_union_wr": round(oracle_union_wr, 6),
        "dilution_loss_pp": dilution_loss_pp,
        "map_routing": map_routing,
        "phase_routing": phase_routing,
        "recommended_strategy": rec_strategy,
        "recommendation_reason": rec_reason,
    }


def select_complementary_ensemble(
    policy_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    max_k: int = 3,
    min_wr_ratio: float = 0.70,
    weight_cos_matrix: Optional[Mapping[str, Mapping[str, float]]] = None,
    max_delta_cos: float = 0.55,
    hard_cos_reject: bool = False,
    cos_soft_penalty: float = 0.01,
    error_decorr_weight: float = 0.08,
    map_comp_weight: float = 0.08,
    bd_diversity_bonus: float = 0.05,
    checkpoint_paths: Optional[Mapping[str, Path | str]] = None,
    mode: str = "prob",
) -> Dict[str, Any]:
    """Greedy submodular selector for `ensK` prioritizing behavioral complementarity first:
    discordant-win union lift, error-set Jaccard decorrelation, map/phase complementarity,
    and 6D BD novelty, subject to a hard quality floor (`wr >= min_wr_ratio * best_wr`).

    Weight-delta cosine (`cos > max_delta_cos`) defaults to a soft diagnostic warning + mild
    tie-breaker (`hard_cos_reject=False`); set `hard_cos_reject=True` for strict rejection.
    """
    comp = compute_seed_complementarity(policy_rows)
    names = comp["names"]
    n_shared = int(comp["n_shared_seeds"])
    if not names or n_shared == 0:
        raise ValueError("Need at least 1 policy with >=1 shared valid zero-leak seed")

    bds = {
        n: extract_behavioral_descriptor(
            n, policy_rows[n], checkpoint_path=(str(checkpoint_paths[n]) if checkpoint_paths and n in checkpoint_paths else None)
        )
        for n in names
    }
    indiv_wr = comp["individual_shared_wr"]
    best_wr = max(indiv_wr.values())
    wr_floor = float(min_wr_ratio) * best_wr

    def _pair_comp(a: str, b: str) -> Dict[str, Any]:
        k1 = f"{a}__vs__{b}"
        return comp["pairwise"][k1] if k1 in comp["pairwise"] else comp["pairwise"][f"{b}__vs__{a}"]

    # Reconstruct binary win vectors on exact shared seeds
    seed_wins: Dict[str, Dict[Tuple[str, int], bool]] = {}
    for n in names:
        seed_wins[n] = {
            (str(r.get("difficulty", "unknown")).strip().lower(), int(r["seed"])): _row_won(r)
            for r in policy_rows[n]
            if is_valid_fow_game_row(r) and "seed" in r
        }
    shared_sorted = sorted(set.intersection(*(set(v.keys()) for v in seed_wins.values())))
    win_vecs = {
        n: np.array([1 if seed_wins[n][k] else 0 for k in shared_sorted], dtype=np.int8)
        for n in names
    }

    # Standardized BD vectors for distance bonus
    bd_mat = np.stack([bds[n].vector() for n in names], axis=0)
    bd_std = np.std(bd_mat, axis=0)
    bd_std = np.where(bd_std > 1e-9, bd_std, 1.0)
    bd_norm = {n: (bds[n].vector() - np.mean(bd_mat, axis=0)) / bd_std for n in names}

    # Start from the highest shared-WR anchor
    selected: List[str] = [max(names, key=lambda n: (indiv_wr[n], bds[n].cap_kept_rate))]
    covered = win_vecs[selected[0]].copy()
    steps: List[Dict[str, Any]] = [
        {
            "step": 1,
            "added": selected[0],
            "union_wr": round(float(np.mean(covered)), 6),
            "marginal_union_pp": 0.0,
            "mean_error_jaccard_distance": 0.0,
            "mean_map_complementarity": 0.0,
            "mean_phase_disagreement": 0.0,
            "mean_bd_dist": 0.0,
            "cos_warning": False,
        }
    ]
    skipped: List[Dict[str, Any]] = []
    skipped_seen: set[str] = set()
    cos_warnings: List[Dict[str, Any]] = []
    cos_warn_seen: set[Tuple[str, float]] = set()

    target_k = min(int(max_k), len(names), MAX_V17_ENSEMBLE_MEMBERS)
    while len(selected) < target_k:
        best_cand: Optional[str] = None
        best_obj = -1e18
        best_meta: Dict[str, Any] = {}

        for cand in names:
            if cand in selected:
                continue
            if indiv_wr[cand] + 1e-12 < wr_floor:
                if cand not in skipped_seen:
                    skipped.append({"name": cand, "reason": f"wr {indiv_wr[cand]:.4f} < floor {wr_floor:.4f}"})
                    skipped_seen.add(cand)
                continue

            max_cos: Optional[float] = None
            cos_warn = False
            cos_pen = 0.0
            if weight_cos_matrix is not None:
                max_cos = max(float(weight_cos_matrix.get(cand, {}).get(s, 0.0)) for s in selected)
                if max_cos > float(max_delta_cos):
                    if hard_cos_reject:
                        if cand not in skipped_seen:
                            skipped.append({"name": cand, "reason": f"max_cos {max_cos:.3f} > {max_delta_cos:.3f}"})
                            skipped_seen.add(cand)
                        continue
                    cos_warn = True
                    cos_pen = float(cos_soft_penalty) * (max_cos - float(max_delta_cos))
                    wk = (cand, round(max_cos, 4))
                    if wk not in cos_warn_seen:
                        cos_warnings.append(
                            {
                                "name": cand,
                                "max_cos": round(max_cos, 5),
                                "soft_penalty": round(cos_pen, 6),
                                "warning": (
                                    f"soft weight-cosine warning: max_cos={max_cos:.3f} > "
                                    f"{max_delta_cos:.3f} (retained for behavioral complementarity)"
                                ),
                            }
                        )
                        cos_warn_seen.add(wk)

            new_cov = np.maximum(covered, win_vecs[cand])
            marg_union = float(np.mean(new_cov) - np.mean(covered))
            pair_stats = [_pair_comp(cand, s) for s in selected]
            mean_err_jaccard = float(np.mean([p["error_jaccard_distance"] for p in pair_stats]))
            mean_map_comp = float(np.mean([p["map_complementarity"] for p in pair_stats]))
            mean_phase_dis = float(np.mean([p["phase_loss_disagreement"] for p in pair_stats]))
            mean_bd_dist = float(np.mean([np.linalg.norm(bd_norm[cand] - bd_norm[s]) for s in selected]))

            # Behavioral complementarity first: discordant union lift + error decorrelation + map/phase specialization + BD novelty
            obj = (
                marg_union
                + 0.25 * indiv_wr[cand]
                + float(error_decorr_weight) * mean_err_jaccard
                + float(map_comp_weight) * mean_map_comp
                + 0.04 * mean_phase_dis
                + float(bd_diversity_bonus) * (mean_bd_dist / math.sqrt(len(BD_KEYS)))
                - cos_pen
            )
            if obj > best_obj:
                best_obj = obj
                best_cand = cand
                best_meta = {
                    "union_wr": round(float(np.mean(new_cov)), 6),
                    "marginal_union_pp": round(100.0 * marg_union, 3),
                    "mean_error_jaccard_distance": round(mean_err_jaccard, 5),
                    "mean_map_complementarity": round(mean_map_comp, 5),
                    "mean_phase_disagreement": round(mean_phase_dis, 5),
                    "mean_bd_dist": round(mean_bd_dist, 4),
                    "max_pair_cos": round(max_cos, 5) if max_cos is not None else None,
                    "cos_warning": cos_warn,
                    "objective": round(obj, 6),
                }

        if best_cand is None:
            break
        selected.append(best_cand)
        covered = np.maximum(covered, win_vecs[best_cand])
        steps.append({"step": len(selected), "added": best_cand, **best_meta})

    moe_routing = score_behavioral_moe_routing(policy_rows)
    out: Dict[str, Any] = {
        "selected_members": selected,
        "k": len(selected),
        "wr_floor": round(wr_floor, 6),
        "hard_cos_reject": bool(hard_cos_reject),
        "selection_trace": steps,
        "skipped": skipped,
        "cos_warnings": cos_warnings,
        "complementarity": comp,
        "moe_routing": moe_routing,
        "descriptors": {n: bds[n].to_dict() for n in names},
    }
    if checkpoint_paths is not None and all(m in checkpoint_paths for m in selected):
        out["v17_env"] = format_v17_ensemble_env([checkpoint_paths[m] for m in selected], mode=mode)
    return out


# ============================================================================
# 5. NSRA-ES Novelty Scorer & Persistent MAP-Elites Specialist Archive
# ============================================================================

def compute_nsra_novelty_scores(
    candidate_bds: np.ndarray,
    archive_bds: np.ndarray,
    *,
    k: int = 5,
    include_population: bool = True,
) -> np.ndarray:
    """Compute standardized k-NN behavioral novelty (Conti et al. 2018 NSRA-ES).

    - `candidate_bds`: `[M, D]` current generation candidate behavioral descriptors.
    - `archive_bds`: `[A, D]` archive of past policies/elites (may be empty `[0, D]`).
    """
    cand = np.asarray(candidate_bds, dtype=np.float64)
    if cand.ndim != 2 or cand.shape[0] == 0:
        raise ValueError(f"candidate_bds must be 2D non-empty, got shape {cand.shape}")
    arch = np.asarray(archive_bds, dtype=np.float64)
    if arch.size == 0:
        arch = np.zeros((0, cand.shape[1]), dtype=np.float64)
    elif arch.ndim != 2 or arch.shape[1] != cand.shape[1]:
        raise ValueError(f"archive_bds dim mismatch: {arch.shape} vs {cand.shape}")

    ref = np.concatenate([arch, cand], axis=0) if include_population else arch
    if ref.shape[0] == 0:
        return np.zeros(cand.shape[0], dtype=np.float64)

    mean = np.mean(ref, axis=0, keepdims=True)
    std = np.std(ref, axis=0, keepdims=True)
    std = np.where(std > 1e-9, std, 1.0)
    cand_z = (cand - mean) / std
    ref_z = (ref - mean) / std

    # Pairwise Euclidean distance matrix [M, R]
    diff = cand_z[:, None, :] - ref_z[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)

    n_arch = arch.shape[0]
    nov = np.zeros(cand.shape[0], dtype=np.float64)
    for i in range(cand.shape[0]):
        row = dists[i]
        if include_population:
            # Exclude self distance at index n_arch + i
            row = np.delete(row, n_arch + i)
        if row.size == 0:
            nov[i] = 0.0
            continue
        k_eff = max(1, min(int(k), int(row.size)))
        nearest = np.partition(row, k_eff - 1)[:k_eff]
        nov[i] = float(np.mean(nearest))
    return nov


def _centered_rank_transform(values: np.ndarray) -> np.ndarray:
    """Rank-transform values into `[-0.5, +0.5]` with average tie handling (scale-invariant)."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    n = arr.size
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and arr[order[j]] == arr[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j - 1)
        ranks[order[i:j]] = avg_r
        i = j
    return ranks / float(n - 1) - 0.5


def blend_nsra_qd_fitness(
    quality_scores: np.ndarray,
    novelty_scores: np.ndarray,
    *,
    w_novelty: float = 0.25,
) -> np.ndarray:
    """Scale-invariant NSRA-ES rank-blended fitness: `(1 - w)*rank(quality) + w*rank(novelty)`."""
    q = np.asarray(quality_scores, dtype=np.float64).reshape(-1)
    nv = np.asarray(novelty_scores, dtype=np.float64).reshape(-1)
    if q.shape != nv.shape:
        raise ValueError(f"Shape mismatch: quality {q.shape} vs novelty {nv.shape}")
    w = float(np.clip(w_novelty, 0.0, 1.0))
    return (1.0 - w) * _centered_rank_transform(q) + w * _centered_rank_transform(nv)


def adapt_nsra_novelty_weight(
    current_w: float,
    *,
    improved: bool,
    step_up: float = 0.05,
    step_down: float = 0.05,
    w_min: float = 0.05,
    w_max: float = 0.60,
) -> float:
    """Conti et al. (2018) adaptive novelty schedule: increase on stagnation, decrease on progress."""
    nxt = (float(current_w) - float(step_down)) if improved else (float(current_w) + float(step_up))
    return float(np.clip(nxt, float(w_min), float(w_max)))


class QDArchive:
    """Persistent 6-niche MAP-Elites & NSRA-ES Behavioral Archive for orthogonal specialists."""

    def __init__(
        self,
        elites: Optional[Dict[str, BehavioralDescriptor]] = None,
        history: Optional[List[BehavioralDescriptor]] = None,
        w_novelty: float = 0.20,
    ) -> None:
        self.elites: Dict[str, BehavioralDescriptor] = dict(elites or {})
        self.history: List[BehavioralDescriptor] = list(history or [])
        self.w_novelty: float = float(w_novelty)

    def add(self, bd: BehavioralDescriptor) -> Dict[str, Any]:
        """Insert a policy into history and update any MAP-Elites niches where it beats the incumbent."""
        updated_niches: List[str] = []
        for niche in NICHE_NAMES:
            new_score = float(bd.niche_scores.get(niche, 0.0))
            inc = self.elites.get(niche)
            if inc is None or new_score > float(inc.niche_scores.get(niche, -1e9)):
                self.elites[niche] = bd
                updated_niches.append(niche)

        # Deduplicate history by name while keeping latest verified entry
        self.history = [h for h in self.history if h.name != bd.name]
        self.history.append(bd)
        self.w_novelty = adapt_nsra_novelty_weight(self.w_novelty, improved=bool(updated_niches))
        return {
            "name": bd.name,
            "updated_niches": updated_niches,
            "w_novelty_after": round(self.w_novelty, 4),
        }

    def history_bd_matrix(self) -> np.ndarray:
        if not self.history:
            return np.zeros((0, len(BD_KEYS)), dtype=np.float64)
        return np.stack([h.vector() for h in self.history], axis=0)

    def recommend_diverse_elites(self, *, max_k: int = 3) -> List[BehavioralDescriptor]:
        """Return up to `max_k` distinct archive elites prioritizing generalist + most diverse niches."""
        if not self.elites:
            return []
        ordered_niches = (
            "balanced_generalist",
            "pangaea_survivor",
            "archipelago_naval",
            "science_tempo",
            "conquest_aggressor",
            "diplo_culture_flex",
        )
        picked: List[BehavioralDescriptor] = []
        seen: set[str] = set()
        for niche in ordered_niches:
            el = self.elites.get(niche)
            if el is not None and el.name not in seen:
                picked.append(el)
                seen.add(el.name)
            if len(picked) >= int(max_k):
                break
        return picked

    def to_dict(self) -> Dict[str, Any]:
        return {
            "w_novelty": round(self.w_novelty, 5),
            "elites": {k: v.to_dict() for k, v in self.elites.items()},
            "history": [h.to_dict() for h in self.history],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "QDArchive":
        elites = {
            str(k): BehavioralDescriptor.from_dict(v)
            for k, v in dict(d.get("elites", {})).items()
        }
        history = [BehavioralDescriptor.from_dict(x) for x in list(d.get("history", []))]
        return cls(elites=elites, history=history, w_novelty=float(d.get("w_novelty", 0.20)))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "QDArchive":
        if not path.is_file():
            return cls()
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


# ============================================================================
# 6. End-to-End Shard Screening Runner (Optional Live `.npz` + Value Critic)
# ============================================================================

def _parse_named_paths(items: Sequence[str]) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    for raw in items:
        if "=" in raw:
            name, p = raw.split("=", 1)
            name = name.strip()
            path = Path(p.strip())
        else:
            path = Path(raw.strip())
            name = path.stem
        if not name:
            raise ValueError(f"Empty candidate name in {raw!r}")
        out[name] = path
    return out


def screen_checkpoints_on_shards(
    named_ckpts: Mapping[str, Path],
    shard_paths: Sequence[Path],
    *,
    primary_name: str,
    anchor_path: Optional[Path] = None,
    critic_pt: Optional[Path] = None,
    critic_base_ckpt: Optional[Path] = None,
    mode: str = "prob",
    min_k: int = 2,
    max_k: int = 4,
    max_rows_per_shard: int = 4000,
    batch_size: int = 256,
    max_delta_cos: float = 0.55,
    hard_cos_reject: bool = False,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Run `$0` zero-rollout `ensK` screening across `.cvfc` models on held-out FoW `.npz` shards."""
    import fc_critic_awr_distill as critic_awr
    import fc_distill_ensemble as distill_ens
    import fc_train_value_critic as vc

    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda"

    models: Dict[str, PureCivFormer] = {}
    for name, p in named_ckpts.items():
        m = load_cvfc_binary(str(p)).to(dev).eval()
        models[name] = m

    ortho_report: Optional[Dict[str, Any]] = None
    cos_mat: Optional[Mapping[str, Mapping[str, float]]] = None
    if anchor_path is not None:
        anchor_m = load_cvfc_binary(str(anchor_path)).eval()
        ortho_report = compute_weight_orthogonality(models, anchor_m, correlated_threshold=max_delta_cos)
        cos_mat = ortho_report["cosine_matrices"]["all"]

    # Load and concatenate held-out FoW shard slices
    chunks: List[Dict[str, np.ndarray]] = []
    extra_keys = (
        "chosen_idx",
        "action_idx",
        "source_seed",
        "official_outcome",
        "episode_id",
        "turn",
        "diff_id",
        "world_len",
        "map_w",
    )
    for sp in shard_paths:
        sl = distill_ens.load_non_singleton_rows_from_shard(sp, max_rows=max_rows_per_shard)
        if not sl:
            continue
        # Also pull alignment metadata keys needed for within-opening D and critic TD
        with np.load(str(sp), allow_pickle=False) as z:
            cm = np.asarray(z["cand_mask"], dtype=bool)
            valid_idx = np.flatnonzero(cm.sum(axis=-1) >= 2)
            if max_rows_per_shard > 0 and len(valid_idx) > max_rows_per_shard:
                # Bug #242 fix: use deterministic uniform strided sampling across the full shard
                # so contiguous-episode shards preserve ALL openings and mixed win/loss pairs
                # (a contiguous head slice `[:max_rows_per_shard]` only saw 2-3 episodes -> n_mixed=0).
                sel_pos = np.linspace(0, len(valid_idx) - 1, int(max_rows_per_shard), dtype=np.int64)
                valid_idx = valid_idx[sel_pos]
                sl = {k: np.asarray(z[k][valid_idx]) for k in z.files if k in sl or k in extra_keys}
            else:
                for k in extra_keys:
                    if k in z.files:
                        sl[k] = np.asarray(z[k][valid_idx])
        chunks.append(sl)

    if not chunks:
        raise ValueError("No valid non-singleton rows loaded from shard_paths")

    # Pad world/cand dims to common max across shards
    l_max = max(int(c["world_feat"].shape[1]) for c in chunks)
    k_max = max(int(c["cand_mask"].shape[1]) for c in chunks)
    padded_chunks: List[Dict[str, np.ndarray]] = []
    for c in chunks:
        p = vc._pad_world_arrays_to_lmax(dict(c), l_max)
        cur_k = int(p["cand_mask"].shape[1])
        if cur_k < k_max:
            pad_k = k_max - cur_k
            for ck, fv in (("cand_feat", 0.0), ("cand_verb", 0), ("cand_ptr", -1), ("cand_rel_qr", 0), ("cand_mask", False)):
                if ck in p:
                    pw = [(0, 0)] * p[ck].ndim
                    pw[1] = (0, pad_k)
                    p[ck] = np.pad(p[ck], pw, mode="constant", constant_values=fv)
        padded_chunks.append(p)

    common_keys = set.intersection(*(set(c.keys()) for c in padded_chunks))
    batch = {k: np.concatenate([c[k] for c in padded_chunks], axis=0) for k in common_keys}
    n_rows = int(batch["cand_mask"].shape[0])

    # Run 1 forward pass per candidate model
    member_logits: Dict[str, torch.Tensor] = {}
    all_masks: List[torch.Tensor] = []
    with torch.no_grad():
        for name, m in models.items():
            lg_parts: List[torch.Tensor] = []
            for start in range(0, n_rows, batch_size):
                idx = np.arange(start, min(n_rows, start + batch_size), dtype=np.int64)
                lg, cm_t = distill_ens._forward_logits_batch(
                    m, batch, idx, device=dev, use_bf16=use_bf16
                )
                if lg.shape[1] < k_max:
                    lg = F.pad(lg, (0, k_max - lg.shape[1]), value=-1e9)
                    cm_t = F.pad(cm_t, (0, k_max - cm_t.shape[1]), value=False)
                lg_parts.append(lg.cpu())
                if name == primary_name:
                    all_masks.append(cm_t.cpu())
            member_logits[name] = torch.cat(lg_parts, dim=0)
    cand_mask_t = torch.cat(all_masks, dim=0)

    critic_adv: Optional[np.ndarray] = None
    if critic_pt is not None and critic_base_ckpt is not None:
        critic = critic_awr.load_frozen_value_critic(critic_pt, critic_base_ckpt, device=dev)
        win_lg, cap_lg = vc._predict_all(critic, batch, device=dev, batch_size=batch_size, use_bf16=use_bf16)
        win_p = 1.0 / (1.0 + np.exp(-np.clip(win_lg, -30.0, 30.0)))
        cap_p = 1.0 / (1.0 + np.exp(-np.clip(cap_lg, -30.0, 30.0)))
        ep_ids = batch.get("episode_id", batch["source_seed"])
        turns = batch.get("turn", np.zeros(n_rows, dtype=np.int32))
        raw_adv, _, _ = critic_awr.compute_episode_critic_advantages(
            ep_ids,
            turns,
            batch["source_seed"],
            batch["official_outcome"],
            win_p,
            cap_p,
            terminal_alpha=0.0,
            use_terminal_bootstrap=False,
        )
        critic_adv = raw_adv

    if "chosen_idx" in batch:
        action_idx_arr = batch["chosen_idx"]
    elif "action_idx" in batch:
        action_idx_arr = batch["action_idx"]
    else:
        raise KeyError("Shard batch missing both 'chosen_idx' and 'action_idx'")

    report = rank_ensemble_subsets_from_logits(
        member_logits,
        cand_mask_t,
        action_idx_arr,
        batch["source_seed"],
        batch["official_outcome"],
        primary_name=primary_name,
        mode=mode,
        min_k=min_k,
        max_k=max_k,
        sub_ids=batch.get("sub_id"),
        turns=batch.get("turn"),
        critic_advantages=critic_adv,
        weight_cos_matrix=cos_mat,
        max_delta_cos=max_delta_cos,
        hard_cos_reject=hard_cos_reject,
        member_paths=named_ckpts,
    )
    if ortho_report is not None:
        report["weight_orthogonality"] = ortho_report
    report["n_screened_rows"] = n_rows
    return report


# ============================================================================
# 7. CLI Entrypoint
# ============================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Diverse N-Model Ensemble Selector & Quality-Diversity (MAP-Elites / NSRA-ES) Archive"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ort = sub.add_parser("orthogonality", help="Scoped weight-delta orthogonality across .cvfc checkpoints")
    p_ort.add_argument("--anchor", type=Path, required=True, help="Base anchor .cvfc checkpoint")
    p_ort.add_argument("--candidates", nargs="+", required=True, help="name=path.cvfc entries")
    p_ort.add_argument("--max-cos", type=float, default=0.55)
    p_ort.add_argument("--out-json", type=Path, default=None)

    p_scr = sub.add_parser("screen-shards", help="Zero-rollout ensK screening on held-out FoW .npz shards")
    p_scr.add_argument("--primary", required=True, help="Primary member name")
    p_scr.add_argument("--candidates", nargs="+", required=True, help="name=path.cvfc entries")
    p_scr.add_argument("--shards", nargs="+", type=Path, required=True, help="Held-out FoW .npz shards")
    p_scr.add_argument("--anchor", type=Path, default=None, help="Optional anchor .cvfc for delta-cos guard")
    p_scr.add_argument("--critic-pt", type=Path, default=None, help="Optional PureCivFormerValueCritic .pt")
    p_scr.add_argument("--critic-base", type=Path, default=None, help="Base .cvfc for PureCivFormerValueCritic")
    p_scr.add_argument("--mode", choices=("prob", "logit"), default="prob")
    p_scr.add_argument("--min-k", type=int, default=2)
    p_scr.add_argument("--max-k", type=int, default=4)
    p_scr.add_argument("--max-rows-per-shard", type=int, default=4000)
    p_scr.add_argument("--max-cos", type=float, default=0.55, help="Soft weight-cosine diagnostic threshold")
    p_scr.add_argument(
        "--hard-max-cos",
        action="store_true",
        help="Opt-in strict rejection of subsets with max_pair_cos > --max-cos (default: soft warning)",
    )
    p_scr.add_argument("--out-json", type=Path, default=None)

    p_qd = sub.add_parser("qd-archive", help="Build 6D BDs, seed complementarity, MoE routing & MAP-Elites archive from eval_games.jsonl")
    p_qd.add_argument("--arms", nargs="+", required=True, help="name=eval_games.jsonl entries")
    p_qd.add_argument("--ckpts", nargs="*", default=(), help="Optional name=path.cvfc entries for v17 env export")
    p_qd.add_argument("--archive-json", type=Path, default=None, help="Optional persistent MAP-Elites archive JSON")
    p_qd.add_argument("--max-k", type=int, default=3)
    p_qd.add_argument("--min-wr-ratio", type=float, default=0.70)
    p_qd.add_argument("--max-cos", type=float, default=0.55)
    p_qd.add_argument(
        "--hard-max-cos",
        action="store_true",
        help="Opt-in strict weight-cosine rejection (default: behavioral complementarity first)",
    )
    p_qd.add_argument("--mode", choices=("prob", "logit"), default="prob")
    p_qd.add_argument("--out-json", type=Path, default=None)

    p_moe = sub.add_parser("moe-routing", help="Score map- & phase-gated behavioral MoE specialist routing vs uniform averaging")
    p_moe.add_argument("--arms", nargs="+", required=True, help="name=eval_games.jsonl entries")
    p_moe.add_argument("--min-stratum-games", type=int, default=2)
    p_moe.add_argument("--no-loo-cv", action="store_true", help="Disable leave-one-seed-out cross-validation")
    p_moe.add_argument("--out-json", type=Path, default=None)

    args = parser.parse_args(argv)
    result: Dict[str, Any]
    if args.cmd == "orthogonality":
        named = _parse_named_paths(args.candidates)
        anchor = load_cvfc_binary(str(args.anchor)).eval()
        models = {k: load_cvfc_binary(str(v)).eval() for k, v in named.items()}
        result = compute_weight_orthogonality(models, anchor, correlated_threshold=args.max_cos)
    elif args.cmd == "screen-shards":
        named = _parse_named_paths(args.candidates)
        result = screen_checkpoints_on_shards(
            named,
            args.shards,
            primary_name=args.primary,
            anchor_path=args.anchor,
            critic_pt=args.critic_pt,
            critic_base_ckpt=args.critic_base,
            mode=args.mode,
            min_k=args.min_k,
            max_k=args.max_k,
            max_rows_per_shard=args.max_rows_per_shard,
            max_delta_cos=args.max_cos,
            hard_cos_reject=bool(args.hard_max_cos),
        )
    elif args.cmd == "qd-archive":
        named_arms = _parse_named_paths(args.arms)
        named_ckpts = _parse_named_paths(args.ckpts) if args.ckpts else None
        policy_rows = {k: load_eval_games_jsonl(v) for k, v in named_arms.items()}
        result = select_complementary_ensemble(
            policy_rows,
            max_k=args.max_k,
            min_wr_ratio=args.min_wr_ratio,
            max_delta_cos=args.max_cos,
            hard_cos_reject=bool(args.hard_max_cos),
            checkpoint_paths=named_ckpts,
            mode=args.mode,
        )
        if args.archive_json is not None:
            arch = QDArchive.load(args.archive_json)
            updates = []
            for n, bd_d in result["descriptors"].items():
                updates.append(arch.add(BehavioralDescriptor.from_dict(bd_d)))
            arch.save(args.archive_json)
            result["archive_updates"] = updates
            result["archive_recommended_elites"] = [e.name for e in arch.recommend_diverse_elites(max_k=args.max_k)]
    elif args.cmd == "moe-routing":
        named_arms = _parse_named_paths(args.arms)
        policy_rows = {k: load_eval_games_jsonl(v) for k, v in named_arms.items()}
        result = score_behavioral_moe_routing(
            policy_rows,
            min_stratum_games=args.min_stratum_games,
            cv_leave_one_out=(not args.no_loo_cv),
        )
    else:
        raise AssertionError(f"Unhandled cmd {args.cmd}")

    text = json.dumps(result, indent=2, sort_keys=True)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
