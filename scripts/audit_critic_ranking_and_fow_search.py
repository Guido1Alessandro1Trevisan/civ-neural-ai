#!/usr/bin/env python3
"""Critic Counterfactual-Ranking & Fog-of-War Search Integrity Auditor.

Provides reusable empirical diagnostics and hard promotion gates for:
  1. **Critic Counterfactual-Ranking Audit** (`audit_vgs_directory`,
     `audit_multi_vgs_directories`, `audit_online_rl_critic_metrics`):
     - Separates *cross-position survival/score correlation* (which makes
       `val_explained_variance` and `val_cap_risk_auroc` look strong) from
       *within-position counterfactual action ranking* (what tree/beam search
       actually needs to choose winning actions from the same state).
     - Computes exact pairwise counterfactual ranking accuracy (beams-only and
       beams+baseline), NDCG@1, NDCG@k, Top-1 precision, within-position vs
       cross-position Spearman rank correlations, ordinary-baseline win share,
       and **win-lift per dollar** (`official_win_flips_per_usd` &
       `non_time_win_flips_per_usd`).
  2. **Strict Fog-of-War Search Leak Audit** (`audit_fow_search_source`,
     `audit_vgs_fow_integrity`):
     - Audits `scripts/fc_value_guided_search.py` (or any search script/report)
       for hidden-state determinization leaks: fixed `--seed` / `--load-save`
       omniscient forks, policy-only RNG perturbation (`CIV5_FC_SEED` without
       belief/rival-RNG resampling), silent `model=None` Stage-1 fallbacks,
       hindsight turning-point leakage, and post-divergence CF-DPO group
       pollution.
  3. **Search Allocation Gate** (`evaluate_critic_search_gate`):
     - Hard quantitative GO / BLOCK verdict required before spending any of
       the `$180` FoW-safe search allocation.

Zero network/VM mutations; 100% read-only local analysis.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


# ============================================================================
# 1. Core Ranking & Statistical Primitives (Tie-Aware, Analytical)
# ============================================================================

def compute_spearman_rank_corr(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    """Compute exact tie-aware Spearman rank correlation in [-1, 1], or None if degenerate."""
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    pairs = [
        (float(x), float(y))
        for x, y in zip(xs, ys)
        if math.isfinite(float(x)) and math.isfinite(float(y))
    ]
    n = len(pairs)
    if n < 2:
        return None

    def _avg_ranks(vals: Sequence[float]) -> List[float]:
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        ranks = [0.0] * len(vals)
        i = 0
        while i < len(vals):
            j = i
            while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg_r
            i = j + 1
        return ranks

    rx = _avg_ranks([p[0] for p in pairs])
    ry = _avg_ranks([p[1] for p in pairs])
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx <= 1e-12 or dy <= 1e-12:
        return None
    return float(num / (dx * dy))


def compute_pairwise_ranking_accuracy(
    pred_scores: Sequence[float],
    true_outcomes: Sequence[float],
    *,
    outcome_tie_tol: float = 1e-9,
    pred_tie_tol: float = 1e-9,
) -> Dict[str, Any]:
    """Compute tie-aware pairwise counterfactual ranking accuracy within one decision state.

    Every pair `(i, j)` with `|true[i] - true[j]| > outcome_tie_tol` contributes:
      - `1.0` if `pred` strictly orders `(i, j)` in the same direction as `true`,
      - `0.5` if `pred` ties within `pred_tie_tol`,
      - `0.0` if `pred` strictly inverts `true`.
    """
    if len(pred_scores) != len(true_outcomes):
        raise ValueError(
            f"pred_scores len ({len(pred_scores)}) != true_outcomes len ({len(true_outcomes)})"
        )
    n = len(pred_scores)
    correct = 0.0
    strict_correct = 0
    pred_ties = 0
    outcome_ties = 0
    total_non_tie = 0

    for i in range(n):
        pi, ti = float(pred_scores[i]), float(true_outcomes[i])
        if not (math.isfinite(pi) and math.isfinite(ti)):
            continue
        for j in range(i + 1, n):
            pj, tj = float(pred_scores[j]), float(true_outcomes[j])
            if not (math.isfinite(pj) and math.isfinite(tj)):
                continue
            if abs(ti - tj) <= outcome_tie_tol:
                outcome_ties += 1
                continue
            total_non_tie += 1
            if abs(pi - pj) <= pred_tie_tol:
                correct += 0.5
                pred_ties += 1
            elif (pi > pj and ti > tj) or (pi < pj and ti < tj):
                correct += 1.0
                strict_correct += 1

    acc = (correct / total_non_tie) if total_non_tie > 0 else None
    return {
        "correct": correct,
        "strict_correct": strict_correct,
        "pred_ties": pred_ties,
        "outcome_ties": outcome_ties,
        "total_pairs": total_non_tie,
        "accuracy": round(float(acc), 6) if acc is not None else None,
    }


def compute_ndcg_at_k(
    pred_scores: Sequence[float],
    true_outcomes: Sequence[float],
    *,
    k: int = 1,
    tie_mode: str = "average",
) -> Optional[float]:
    """Compute normalized discounted cumulative gain `NDCG@k` on shifted non-negative gains.

    Shifts `true_outcomes` by `-min(true_outcomes)` so gains are non-negative even when
    returns/scores can be negative (e.g., `deity_v4_monotone` or `[-1, 3.3]` returns).
    When all outcomes in the state are identical (`max == min`), returns `None` (undefined).
    With `tie_mode="average"`, tied predicted top-scores average over tied candidates
    instead of arbitrarily favoring input order.
    """
    if len(pred_scores) != len(true_outcomes) or len(pred_scores) == 0 or int(k) < 1:
        return None
    clean = [
        (float(p), float(t))
        for p, t in zip(pred_scores, true_outcomes)
        if math.isfinite(float(p)) and math.isfinite(float(t))
    ]
    n = len(clean)
    if n < 2:
        return None
    t_vals = [c[1] for c in clean]
    t_min = min(t_vals)
    t_max = max(t_vals)
    if t_max - t_min <= 1e-12:
        return None

    gains = [t - t_min for t in t_vals]
    eff_k = min(int(k), n)

    # Ideal DCG@k
    ideal_gains = sorted(gains, reverse=True)[:eff_k]
    idcg = sum(g / math.log2(rank + 1.0) for rank, g in enumerate(ideal_gains, start=1))
    if idcg <= 1e-12:
        return None

    # Predicted ranking DCG@k (tie-averaged by exact predicted score groups)
    if tie_mode == "average":
        groups: Dict[float, List[float]] = {}
        for (p, _), g in zip(clean, gains):
            groups.setdefault(round(p, 12), []).append(g)
        ranked_gains: List[float] = []
        for p_key in sorted(groups.keys(), reverse=True):
            grp = groups[p_key]
            avg_g = sum(grp) / len(grp)
            ranked_gains.extend([avg_g] * len(grp))
    else:
        order = sorted(range(n), key=lambda i: (-clean[i][0], i))
        ranked_gains = [gains[i] for i in order]

    dcg = sum(
        g / math.log2(rank + 1.0)
        for rank, g in enumerate(ranked_gains[:eff_k], start=1)
    )
    return float(max(0.0, min(1.0, dcg / idcg)))


# ============================================================================
# 2. VGS / CF Artifact Counterfactual-Ranking Audit
# ============================================================================

def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _extract_vgs_spend_usd(report: Mapping[str, Any]) -> float:
    comp = report.get("compute") or {}
    for key in ("total_est_usd", "this_wave_est_usd", "actual_usd", "est_usd"):
        v = _safe_float(comp.get(key) if isinstance(comp, Mapping) else None)
        if v is not None and v > 0.0:
            return v
    for key in ("actual_usd", "total_est_usd", "est_usd"):
        v = _safe_float(report.get(key))
        if v is not None and v > 0.0:
            return v
    return 0.0


def audit_vgs_directory(artifact_dir: Union[str, Path]) -> Dict[str, Any]:
    """Audit one VGS / CF artifact directory (`report.json` + optional `cf_dpo_pairs.jsonl`).

    Separates:
      - Cross-position Stage-1 vs Stage-2 Spearman correlation (survival/difficulty illusion)
      - Within-position counterfactual delta Spearman (`ΔStage1` vs `ΔStage2 vs baseline`)
      - Pairwise ranking accuracy (beams-only and beams+baseline)
      - NDCG@1 & NDCG@2 over Stage-2 evaluated candidates (including baseline)
      - Official win flips, non-time win flips, capital rescue flips, and lift per USD
    """
    d = Path(artifact_dir)
    if not d.exists():
        raise FileNotFoundError(f"VGS artifact directory not found: {d}")

    report_path = d / "report.json"
    deity_summary_path = d / "vgs_deity_summary.json"
    pairs_path = d / "cf_dpo_pairs.jsonl"

    report: Dict[str, Any] = {}
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
    elif deity_summary_path.is_file():
        report = json.loads(deity_summary_path.read_text(encoding="utf-8"))
    else:
        raise FileNotFoundError(f"Neither report.json nor vgs_deity_summary.json found in {d}")

    search_cfg = report.get("search_config") or report.get("config") or {}
    lambda_risk = float(search_cfg.get("lambda_risk", 1.0))
    results = report.get("results") or []
    spend_usd = _extract_vgs_spend_usd(report)
    ss = report.get("search_summary") or {}

    n_positions = len(results)
    pair_beams_correct = 0.0
    pair_beams_total = 0
    pair_with_base_correct = 0.0
    pair_with_base_total = 0

    ndcg1_with_base_vals: List[float] = []
    ndcg2_with_base_vals: List[float] = []
    ndcg1_beams_vals: List[float] = []
    per_pos_spearman_vals: List[float] = []

    cross_s1_comp: List[float] = []
    cross_s1_v: List[float] = []
    cross_s2_score: List[float] = []
    delta_s1_comp: List[float] = []
    delta_s1_v: List[float] = []
    delta_s2_vs_base: List[float] = []

    top1_beats_base = 0
    top1_confirmed = 0
    top1_repeatable = 0
    any_beam_beats_base = 0
    stage2_beam_runs = 0
    stage2_beams_beat_base = 0
    stage2_beams_worse_than_base = 0

    pos_beam_official_win_flips = 0
    pos_beam_nt_win_flips = 0
    pos_beam_cap_rescues = 0
    pos_any_stage2_win = 0
    pos_base_stage2_win = 0

    for pos in results:
        cands = pos.get("candidates") or []
        base_s1_v = _safe_float(pos.get("baseline_stage1_v_end"))
        base_s1_cr = _safe_float(pos.get("baseline_stage1_cap_risk_end"))
        base_s1_comp = (
            (base_s1_v - lambda_risk * base_s1_cr)
            if (base_s1_v is not None and base_s1_cr is not None)
            else None
        )
        base_s2 = _safe_float(pos.get("baseline_stage2_mean_score"))

        s2_any_w = int(pos.get("stage2_any_wins", 0) or 0)
        s2_base_w = int(pos.get("stage2_baseline_wins", 0) or 0)
        s2_any_nt = int(pos.get("stage2_any_nt_wins", 0) or 0)
        s2_base_nt = int(pos.get("stage2_baseline_nt_wins", 0) or 0)
        if s2_any_w > 0:
            pos_any_stage2_win += 1
        if s2_base_w > 0:
            pos_base_stage2_win += 1
        if s2_any_w > s2_base_w:
            pos_beam_official_win_flips += 1
        if s2_any_nt > s2_base_nt:
            pos_beam_nt_win_flips += 1
        if bool(pos.get("stage2_any_beam_cap_rescue", False)):
            pos_beam_cap_rescues += 1

        s2_cands = [c for c in cands if c.get("stage2_run")]
        s2_cands.sort(key=lambda c: int(c.get("stage1_rank", 999999)))

        if s2_cands:
            c1 = s2_cands[0]
            d1 = _safe_float(c1.get("stage2_mean_delta_vs_baseline"))
            if d1 is not None and d1 > 0.0:
                top1_beats_base += 1
            if bool(c1.get("confirmed_beats_baseline", False)):
                top1_confirmed += 1
            if bool(c1.get("repeatable_on_disjoint_rng", False)):
                top1_repeatable += 1
            if any((_safe_float(c.get("stage2_mean_delta_vs_baseline")) or 0.0) > 0.0 for c in s2_cands):
                any_beam_beats_base += 1

        # Beams-only pairwise + NDCG@1
        b_preds = [_safe_float(c.get("stage1_composite_score")) for c in s2_cands]
        b_trues = [_safe_float(c.get("stage2_mean_score")) for c in s2_cands]
        b_clean = [(p, t) for p, t in zip(b_preds, b_trues) if p is not None and t is not None]
        if len(b_clean) >= 2:
            pr = compute_pairwise_ranking_accuracy([x[0] for x in b_clean], [x[1] for x in b_clean])
            pair_beams_correct += float(pr["correct"])
            pair_beams_total += int(pr["total_pairs"])
            n1 = compute_ndcg_at_k([x[0] for x in b_clean], [x[1] for x in b_clean], k=1)
            if n1 is not None:
                ndcg1_beams_vals.append(n1)

        # Beams + baseline pairwise + NDCG@1/2 + within-position Spearman
        all_items: List[Tuple[float, float]] = list(b_clean)
        if base_s1_comp is not None and base_s2 is not None:
            all_items.append((base_s1_comp, base_s2))
        if len(all_items) >= 2:
            ap_vals = [x[0] for x in all_items]
            at_vals = [x[1] for x in all_items]
            pr_all = compute_pairwise_ranking_accuracy(ap_vals, at_vals)
            pair_with_base_correct += float(pr_all["correct"])
            pair_with_base_total += int(pr_all["total_pairs"])
            n1_all = compute_ndcg_at_k(ap_vals, at_vals, k=1)
            if n1_all is not None:
                ndcg1_with_base_vals.append(n1_all)
            n2_all = compute_ndcg_at_k(ap_vals, at_vals, k=2)
            if n2_all is not None:
                ndcg2_with_base_vals.append(n2_all)
            if len(all_items) >= 3:
                sp_pos = compute_spearman_rank_corr(ap_vals, at_vals)
                if sp_pos is not None:
                    per_pos_spearman_vals.append(sp_pos)

        for c in s2_cands:
            stage2_beam_runs += 1
            s1_c = _safe_float(c.get("stage1_composite_score"))
            s1_v = _safe_float(c.get("stage1_v_end"))
            s2_s = _safe_float(c.get("stage2_mean_score"))
            s2_d = _safe_float(c.get("stage2_mean_delta_vs_baseline"))
            if s2_d is not None:
                if s2_d > 0.0:
                    stage2_beams_beat_base += 1
                elif s2_d < 0.0:
                    stage2_beams_worse_than_base += 1
                if base_s1_comp is not None and s1_c is not None:
                    delta_s1_comp.append(s1_c - base_s1_comp)
                    delta_s2_vs_base.append(s2_d)
                if base_s1_v is not None and s1_v is not None:
                    delta_s1_v.append(s1_v - base_s1_v)
            if s1_c is not None and s2_s is not None:
                cross_s1_comp.append(s1_c)
                cross_s2_score.append(s2_s)
            if s1_v is not None and s2_s is not None:
                cross_s1_v.append(s1_v)

    # Parse cf_dpo_pairs.jsonl if present
    dpo_stats: Dict[str, Any] = {
        "present": False,
        "n_pairs": 0,
        "ordinary_won_pairs": 0,
        "ordinary_won_frac": None,
        "winner_official_win_pairs": 0,
        "winner_non_time_win_pairs": 0,
        "loser_official_win_pairs": 0,
        "survival_flipped_pairs": 0,
        "cp_leak_sum": 0,
        "fow_violations_sum": 0,
    }
    if pairs_path.is_file():
        lines = [ln for ln in pairs_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        pairs = [json.loads(ln) for ln in lines]
        n_p = len(pairs)
        ord_w = sum(1 for x in pairs if str(x.get("winner_plan_key", "")) == "ordinary")
        w_win = sum(1 for x in pairs if bool(x.get("winner_won", False)))
        w_nt = sum(1 for x in pairs if bool(x.get("winner_non_time_win", False)))
        l_win = sum(1 for x in pairs if bool(x.get("loser_won", False)))
        surv_flip = sum(
            1 for x in pairs if bool(x.get("winner_alive", False)) != bool(x.get("loser_alive", False))
        )
        dpo_stats = {
            "present": True,
            "n_pairs": n_p,
            "ordinary_won_pairs": ord_w,
            "ordinary_won_frac": round(ord_w / n_p, 4) if n_p > 0 else None,
            "winner_official_win_pairs": w_win,
            "winner_non_time_win_pairs": w_nt,
            "loser_official_win_pairs": l_win,
            "survival_flipped_pairs": surv_flip,
            "cp_leak_sum": sum(int(x.get("cp_leak", 0) or 0) for x in pairs),
            "fow_violations_sum": sum(int(x.get("fow_violations", 0) or 0) for x in pairs),
        }

    # Special support for track4_vgs_deity schema if `results` list is absent
    if n_positions == 0 and "overall" in report:
        ov = report.get("overall") or {}
        n_positions = int(ov.get("n_positions", ov.get("n_seeds", 0)) or 0)
        pos_beam_official_win_flips = int(ov.get("official_win_flips_any", 0) or 0)
        pos_beam_nt_win_flips = int(ov.get("non_time_win_flips_any", 0) or 0)
        pos_beam_cap_rescues = int(ov.get("cap_saved_flips_any", 0) or 0)

    pw_beams_acc = (pair_beams_correct / pair_beams_total) if pair_beams_total > 0 else None
    pw_all_acc = (pair_with_base_correct / pair_with_base_total) if pair_with_base_total > 0 else None
    ndcg1_all = float(np.mean(ndcg1_with_base_vals)) if ndcg1_with_base_vals else None
    ndcg2_all = float(np.mean(ndcg2_with_base_vals)) if ndcg2_with_base_vals else None
    ndcg1_beams = float(np.mean(ndcg1_beams_vals)) if ndcg1_beams_vals else None
    mean_per_pos_sp = float(np.mean(per_pos_spearman_vals)) if per_pos_spearman_vals else None

    sp_cross_comp = compute_spearman_rank_corr(cross_s1_comp, cross_s2_score)
    sp_cross_v = compute_spearman_rank_corr(cross_s1_v, cross_s2_score[: len(cross_s1_v)])
    sp_delta_comp = compute_spearman_rank_corr(delta_s1_comp, delta_s2_vs_base)
    sp_delta_v = compute_spearman_rank_corr(delta_s1_v, delta_s2_vs_base[: len(delta_s1_v)])

    win_flips_per_usd = (pos_beam_official_win_flips / spend_usd) if spend_usd > 0 else None
    nt_win_flips_per_usd = (pos_beam_nt_win_flips / spend_usd) if spend_usd > 0 else None
    cap_rescues_per_usd = (pos_beam_cap_rescues / spend_usd) if spend_usd > 0 else None
    repeatable_per_usd = (top1_repeatable / spend_usd) if spend_usd > 0 else None

    return {
        "track": str(report.get("track", d.name)),
        "artifact_dir": str(d),
        "scoring_mode": str(report.get("scoring_mode", "unknown")),
        "n_positions": n_positions,
        "stage2_beam_runs": stage2_beam_runs,
        "spend_usd": round(spend_usd, 4),
        "pairwise_ranking": {
            "beams_only_correct": round(pair_beams_correct, 2),
            "beams_only_total": pair_beams_total,
            "beams_only_accuracy": round(pw_beams_acc, 4) if pw_beams_acc is not None else None,
            "beams_plus_baseline_correct": round(pair_with_base_correct, 2),
            "beams_plus_baseline_total": pair_with_base_total,
            "beams_plus_baseline_accuracy": round(pw_all_acc, 4) if pw_all_acc is not None else None,
        },
        "ndcg": {
            "ndcg_at_1_beams_plus_baseline": round(ndcg1_all, 4) if ndcg1_all is not None else None,
            "ndcg_at_2_beams_plus_baseline": round(ndcg2_all, 4) if ndcg2_all is not None else None,
            "ndcg_at_1_beams_only": round(ndcg1_beams, 4) if ndcg1_beams is not None else None,
            "n_positions_scored": len(ndcg1_with_base_vals),
        },
        "top1_precision": {
            "top1_beats_baseline_n": top1_beats_base,
            "top1_beats_baseline_rate": round(top1_beats_base / n_positions, 4) if n_positions > 0 else None,
            "top1_confirmed_n": top1_confirmed,
            "top1_repeatable_n": top1_repeatable,
            "top1_repeatable_rate": round(top1_repeatable / n_positions, 4) if n_positions > 0 else None,
            "any_beam_beats_baseline_n": any_beam_beats_base,
            "stage2_beams_beat_baseline_rate": (
                round(stage2_beams_beat_base / stage2_beam_runs, 4) if stage2_beam_runs > 0 else None
            ),
            "stage2_beams_worse_than_baseline_n": stage2_beams_worse_than_base,
        },
        "correlations": {
            "cross_position_spearman_s1_comp_vs_s2_score": (
                round(sp_cross_comp, 4) if sp_cross_comp is not None else None
            ),
            "cross_position_spearman_s1_v_vs_s2_score": (
                round(sp_cross_v, 4) if sp_cross_v is not None else None
            ),
            "within_position_spearman_delta_comp_vs_delta_s2": (
                round(sp_delta_comp, 4) if sp_delta_comp is not None else None
            ),
            "within_position_spearman_delta_v_vs_delta_s2": (
                round(sp_delta_v, 4) if sp_delta_v is not None else None
            ),
            "mean_per_position_spearman": (
                round(mean_per_pos_sp, 4) if mean_per_pos_sp is not None else None
            ),
        },
        "outcome_and_dollar_efficiency": {
            "pos_any_stage2_win": pos_any_stage2_win,
            "pos_base_stage2_win": pos_base_stage2_win,
            "beam_official_win_flips": pos_beam_official_win_flips,
            "beam_non_time_win_flips": pos_beam_nt_win_flips,
            "beam_cap_rescues": pos_beam_cap_rescues,
            "official_win_flips_per_usd": round(win_flips_per_usd, 4) if win_flips_per_usd is not None else None,
            "non_time_win_flips_per_usd": round(nt_win_flips_per_usd, 4) if nt_win_flips_per_usd is not None else None,
            "cap_rescues_per_usd": round(cap_rescues_per_usd, 4) if cap_rescues_per_usd is not None else None,
            "repeatable_top1_beats_per_usd": round(repeatable_per_usd, 4) if repeatable_per_usd is not None else None,
            "reported_win_flipped_pairs": ss.get("win_flipped_pairs"),
            "reported_non_time_win_flipped_pairs": ss.get("non_time_win_flipped_pairs"),
        },
        "cf_dpo_pairs": dpo_stats,
    }


def audit_multi_vgs_directories(artifact_dirs: Sequence[Union[str, Path]]) -> Dict[str, Any]:
    """Pool counterfactual-ranking & win-lift-per-dollar statistics across multiple VGS runs."""
    per_run = [audit_vgs_directory(p) for p in artifact_dirs]
    tot_pos = sum(r["n_positions"] for r in per_run)
    tot_s2_runs = sum(r["stage2_beam_runs"] for r in per_run)
    tot_spend = sum(r["spend_usd"] for r in per_run)

    b_corr = sum(r["pairwise_ranking"]["beams_only_correct"] for r in per_run)
    b_tot = sum(r["pairwise_ranking"]["beams_only_total"] for r in per_run)
    a_corr = sum(r["pairwise_ranking"]["beams_plus_baseline_correct"] for r in per_run)
    a_tot = sum(r["pairwise_ranking"]["beams_plus_baseline_total"] for r in per_run)

    w_ndcg1_num = 0.0
    w_ndcg1_den = 0
    for r in per_run:
        n_sc = int(r["ndcg"]["n_positions_scored"] or 0)
        v_n1 = r["ndcg"]["ndcg_at_1_beams_plus_baseline"]
        if n_sc > 0 and v_n1 is not None:
            w_ndcg1_num += float(v_n1) * n_sc
            w_ndcg1_den += n_sc

    top1_b = sum(r["top1_precision"]["top1_beats_baseline_n"] for r in per_run)
    top1_rep = sum(r["top1_precision"]["top1_repeatable_n"] for r in per_run)
    tot_win_flips = sum(r["outcome_and_dollar_efficiency"]["beam_official_win_flips"] for r in per_run)
    tot_nt_flips = sum(r["outcome_and_dollar_efficiency"]["beam_non_time_win_flips"] for r in per_run)
    tot_cap_resc = sum(r["outcome_and_dollar_efficiency"]["beam_cap_rescues"] for r in per_run)

    tot_pairs = sum(r["cf_dpo_pairs"]["n_pairs"] for r in per_run)
    tot_ord_w = sum(r["cf_dpo_pairs"]["ordinary_won_pairs"] for r in per_run)

    delta_sps = [
        r["correlations"]["within_position_spearman_delta_comp_vs_delta_s2"]
        for r in per_run
        if r["correlations"]["within_position_spearman_delta_comp_vs_delta_s2"] is not None
    ]
    cross_sps = [
        r["correlations"]["cross_position_spearman_s1_comp_vs_s2_score"]
        for r in per_run
        if r["correlations"]["cross_position_spearman_s1_comp_vs_s2_score"] is not None
    ]

    return {
        "n_runs": len(per_run),
        "total_positions": tot_pos,
        "total_stage2_beam_runs": tot_s2_runs,
        "total_spend_usd": round(tot_spend, 4),
        "pooled_pairwise_beams_only_accuracy": round(b_corr / b_tot, 4) if b_tot > 0 else None,
        "pooled_pairwise_beams_plus_baseline_accuracy": round(a_corr / a_tot, 4) if a_tot > 0 else None,
        "pooled_pairwise_beams_only_counts": [round(b_corr, 2), b_tot],
        "pooled_pairwise_beams_plus_baseline_counts": [round(a_corr, 2), a_tot],
        "pooled_ndcg_at_1": round(w_ndcg1_num / w_ndcg1_den, 4) if w_ndcg1_den > 0 else None,
        "pooled_top1_beats_baseline_rate": round(top1_b / tot_pos, 4) if tot_pos > 0 else None,
        "pooled_top1_repeatable_rate": round(top1_rep / tot_pos, 4) if tot_pos > 0 else None,
        "mean_cross_position_spearman": round(float(np.mean(cross_sps)), 4) if cross_sps else None,
        "mean_within_position_delta_spearman": round(float(np.mean(delta_sps)), 4) if delta_sps else None,
        "total_beam_official_win_flips": tot_win_flips,
        "total_beam_non_time_win_flips": tot_nt_flips,
        "total_beam_cap_rescues": tot_cap_resc,
        "official_win_flips_per_usd": round(tot_win_flips / tot_spend, 4) if tot_spend > 0 else None,
        "non_time_win_flips_per_usd": round(tot_nt_flips / tot_spend, 4) if tot_spend > 0 else None,
        "total_cf_dpo_pairs": tot_pairs,
        "ordinary_won_pair_frac": round(tot_ord_w / tot_pairs, 4) if tot_pairs > 0 else None,
        "per_run": per_run,
    }


# ============================================================================
# 3. Online RL Critic Validation Metric Dissection (`metrics.json` + `.npz`)
# ============================================================================

def audit_online_rl_critic_metrics(
    metrics_json_path: Union[str, Path],
    *,
    batch_npz_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Dissect what `val_EV`, `val_cap_risk_auroc`, and `val_win_brier` actually measure.

    Exposes blind spots where high cross-episode survival/difficulty metrics mask
    completely unmeasured counterfactual action ranking (`val_cf_rank_loss=None`)
    or near-zero non-time victory signal.
    """
    mp = Path(metrics_json_path)
    data = json.loads(mp.read_text(encoding="utf-8"))
    ov = data.get("offline_val") or {}

    val_ev = _safe_float(ov.get("val_explained_variance", data.get("val_explained_variance")))
    val_v_loss = _safe_float(ov.get("val_v_loss", data.get("val_v_loss")))
    val_brier = _safe_float(ov.get("val_win_brier", data.get("val_win_brier")))
    val_thresh = _safe_float(ov.get("val_win_prob_thresh"))
    val_auroc = _safe_float(ov.get("val_cap_risk_auroc", data.get("val_cap_risk_auroc")))
    val_cf_loss = ov.get("val_cf_rank_loss")
    val_cf_active = ov.get("val_cf_active_mb_frac")

    warnings: List[str] = []
    if val_cf_loss is None or val_cf_active is None:
        warnings.append(
            "UNMEASURED_COUNTERFACTUAL_RANKING: val_cf_rank_loss and val_cf_active_mb_frac are null; "
            "held-out critic evaluation never tests within-state counterfactual action ordering."
        )
    if val_ev is not None and val_ev > 0.30:
        warnings.append(
            "CROSS_EPISODE_VARIANCE_CONFOUND: val_explained_variance is computed over unpaired states "
            "across heterogeneous games/difficulties against shaped `deity_v4_monotone` returns "
            "(survival + empire + time-win score), NOT within-fork counterfactual victory delta."
        )
    if val_auroc is not None and val_auroc > 0.85:
        warnings.append(
            "IMMINENT_CRISIS_DETECTOR_NOT_ACTION_RANKER: val_cap_risk_auroc measures binary 20-turn "
            "capital-loss detection (high when enemy siege is already visible), not which decision "
            "20-60 turns earlier converts a game into an official victory."
        )

    batch_audit: Optional[Dict[str, Any]] = None
    if batch_npz_path is not None and Path(batch_npz_path).is_file():
        with np.load(batch_npz_path, allow_pickle=False) as z:
            ret = z["returns"].astype(np.float64)
            tot_var = float(np.var(ret)) if ret.size > 0 else 0.0
            oo = z["official_outcome"] if "official_outcome" in z.files else None
            diff = z["diff_id"] if "diff_id" in z.files else None
            ep = z["episode_id"] if "episode_id" in z.files else None

            r2_outcome = None
            r2_diff = None
            brier_base = None
            brier_skill = None
            ep_outcome_counts: Dict[str, int] = {}
            non_time_win_ep_frac = None

            if oo is not None and tot_var > 1e-12:
                cls_means = np.zeros_like(ret)
                for ov_code in np.unique(oo):
                    m = oo == ov_code
                    cls_means[m] = float(np.mean(ret[m]))
                r2_outcome = float(np.var(cls_means) / tot_var)
                p_win = float(np.mean(oo > 0))
                brier_base = p_win * (1.0 - p_win)
                if val_brier is not None and brier_base > 1e-9:
                    brier_skill = 1.0 - (val_brier / brier_base)
                if ep is not None:
                    ep_o: Dict[int, int] = {}
                    for e_i, o_i in zip(ep.tolist(), oo.tolist()):
                        ep_o[int(e_i)] = int(o_i)
                    for o_i in ep_o.values():
                        k_str = str(o_i)
                        ep_outcome_counts[k_str] = ep_outcome_counts.get(k_str, 0) + 1
                    n_ep = len(ep_o)
                    nt_eps = sum(1 for v in ep_o.values() if v >= 2)
                    non_time_win_ep_frac = (nt_eps / n_ep) if n_ep > 0 else 0.0
                    if non_time_win_ep_frac < 0.05:
                        warnings.append(
                            f"NON_TIME_WIN_SCARCITY: only {nt_eps}/{n_ep} ({100.0 * non_time_win_ep_frac:.1f}%) "
                            "episodes are official non-time wins; win_brier is dominated by Prince TIME wins."
                        )

            if diff is not None and tot_var > 1e-12:
                d_means = np.zeros_like(ret)
                for dv in np.unique(diff):
                    m = diff == dv
                    d_means[m] = float(np.mean(ret[m]))
                r2_diff = float(np.var(d_means) / tot_var)

            batch_audit = {
                "n_samples": int(ret.size),
                "returns_mean": round(float(np.mean(ret)), 4) if ret.size else None,
                "returns_std": round(float(np.std(ret)), 4) if ret.size else None,
                "r2_explained_by_4class_outcome": round(r2_outcome, 4) if r2_outcome is not None else None,
                "r2_explained_by_difficulty": round(r2_diff, 4) if r2_diff is not None else None,
                "constant_base_rate_brier": round(brier_base, 5) if brier_base is not None else None,
                "win_brier_skill_score": round(brier_skill, 4) if brier_skill is not None else None,
                "episode_outcome_counts": ep_outcome_counts,
                "non_time_win_episode_frac": (
                    round(non_time_win_ep_frac, 4) if non_time_win_ep_frac is not None else None
                ),
            }

    return {
        "metrics_path": str(mp),
        "val_explained_variance": val_ev,
        "val_v_loss": val_v_loss,
        "val_win_brier": val_brier,
        "val_win_prob_thresh": val_thresh,
        "val_cap_risk_auroc": val_auroc,
        "val_cf_rank_loss": val_cf_loss,
        "val_cf_active_mb_frac": val_cf_active,
        "counterfactual_ranking_measured": (val_cf_loss is not None and val_cf_active is not None),
        "batch_decomposition": batch_audit,
        "diagnostic_warnings": warnings,
    }


# ============================================================================
# 4. Strict Fog-of-War Search Leak Auditor (Static + Runtime)
# ============================================================================

@dataclasses.dataclass(frozen=True)
class FoWFinding:
    """One concrete Fog-of-War leakage or search integrity finding."""

    code: str
    severity: str  # "CRITICAL" | "HIGH" | "MEDIUM"
    summary: str
    evidence_lines: Tuple[int, ...]
    remediation: str

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def audit_fow_search_source(source_text: str, *, source_name: str = "fc_value_guided_search.py") -> Dict[str, Any]:
    """Audit a VGS Python source file for Fog-of-War hidden-state leakage vectors.

    Detects:
      1. `GROUND_TRUTH_SEED_FORK_LEAK`: Fixed `--seed` / `--load-save` rollout
         without hidden-state belief / unrevealed-tile resampling.
      2. `POLICY_ONLY_RNG_PERTURBATION`: `rng_seed` only perturbs Seat-0
         `CIV5_FC_SEED` while rival AI & hidden map RNG stay fixed to ground truth.
      3. `MISSING_BELIEF_RESAMPLING`: No belief-particle resampling over unseen
         tiles, hidden rival units, or opponent strategies.
      4. `SILENT_MODEL_NONE_FALLBACK`: Stage-1 probe silently falls back to
         truncated episode score when `model is None` (or `--use-value-model`
         defaults to False).
      5. `CLAIRVOYANT_SINGLE_WORLD_SELECTION`: Pairwise CF-DPO extraction ranks
         branches by ground-truth outcome on the single true hidden state rather
         than expectation over resampled FoW-consistent belief worlds.
      6. `POST_DIVERGENCE_CF_GROUP_POLLUTION`: `cf_group_id` groups full
         trajectories by 5-turn buckets across diverged world states rather than
         restricting distillation targets to the shared fork window.
    """
    lines = source_text.splitlines()

    def _find_lines(pattern: str) -> Tuple[int, ...]:
        rx = re.compile(pattern)
        return tuple(idx for idx, ln in enumerate(lines, start=1) if rx.search(ln))

    findings: List[FoWFinding] = []

    has_belief_resampling = bool(
        _find_lines(
            r"(resample_fow_belief|belief_particle|sample_hidden_world|fow_belief_seeds|"
            r"rival_rng_seed|CIV5_HIDDEN_STATE_RESAMPLE|CIV5_OPPONENT_RNG_SEED)"
        )
    )

    fixed_seed_lines = _find_lines(r'"--seed"\s*,|str\(int\(pos\.seed\)\)')
    load_save_lines = _find_lines(r'"--load-save"')
    fc_seed_lines = _find_lines(r'CIV5_FC_SEED')

    # 1. Ground-truth world seed / save fork without belief resampling
    if (fixed_seed_lines or load_save_lines) and not has_belief_resampling:
        findings.append(
            FoWFinding(
                code="GROUND_TRUTH_SEED_FORK_LEAK",
                severity="CRITICAL",
                summary=(
                    "Search forks run directly on the exact ground-truth map/save (`--seed pos.seed` / "
                    "`--load-save`) containing every unseen enemy unit, hidden military buildup, unrevealed "
                    "terrain, and rival AI RNG state. Even with `cp_leak == 0` on Seat-0 observations, "
                    "evaluating candidate plans on the true hidden world leaks clairvoyant information "
                    "(determinization / strategy-fusion cheating)."
                ),
                evidence_lines=(fixed_seed_lines + load_save_lines)[:10],
                remediation=(
                    "Resample M >= 4 FoW-consistent belief particles (perturbing unrevealed tiles, "
                    "hidden rival builds/positions, and rival AI RNG seeds independently from Seat-0 "
                    "policy RNG) and rank candidate plans strictly by expected return across particles."
                ),
            )
        )

    # 2. Policy-only RNG perturbation
    if fc_seed_lines and not has_belief_resampling:
        findings.append(
            FoWFinding(
                code="POLICY_ONLY_RNG_PERTURBATION",
                severity="CRITICAL",
                summary=(
                    "`probe_rng_seeds` / `confirm_rng_seeds` only vary Seat-0's `CIV5_FC_SEED` "
                    "(action sampling seed), leaving the game-engine world seed (`--seed`) and hidden "
                    "opponent trajectories fixed to the exact ground truth. Disjoint `CIV5_FC_SEED` "
                    "checks policy-sampling repeatability, NOT hidden-state FoW generalization."
                ),
                evidence_lines=fc_seed_lines[:10],
                remediation=(
                    "Separate Seat-0 policy RNG from world/opponent hidden-state belief seeds; require "
                    "Stage-2 confirmation across strictly disjoint hidden-world belief realizations."
                ),
            )
        )

    # 3. Missing belief/particle resampling anywhere in search loop
    search_loop_lines = _find_lines(r"class ValueGuidedBeamSearch|def search\(")
    if search_loop_lines and not has_belief_resampling:
        findings.append(
            FoWFinding(
                code="MISSING_BELIEF_RESAMPLING",
                severity="HIGH",
                summary=(
                    "ValueGuidedBeamSearch has no belief-state particle sampler or marginalization "
                    "operator over unrevealed fog-of-war state."
                ),
                evidence_lines=search_loop_lines[:6],
                remediation=(
                    "Add explicit `belief_particle_seeds` to `BeamSearchConfig`, marginalize Stage-1 "
                    "and Stage-2 returns across belief particles, and log inter-particle variance."
                ),
            )
        )

    # 4. Silent model=None fallback in Stage-1 probe scoring
    fallback_lines = _find_lines(
        r"if model is None|if model_scores is not None|action=\"store_true\".*use-value-model|"
        r"--use-value-model"
    )
    if fallback_lines:
        findings.append(
            FoWFinding(
                code="SILENT_MODEL_NONE_FALLBACK",
                severity="HIGH",
                summary=(
                    "Stage-1 probe executor silently falls back to truncated `deity_v4_monotone` "
                    "episode reward + binary `capital_saved` whenever `model is None` (and CLI "
                    "`--use-value-model` defaults to False). Live runs (`track4M/L/K/H`) omitted "
                    "`model=`, so Stage 1 did not even evaluate the neural PureCivFormer critic."
                ),
                evidence_lines=fallback_lines[:10],
                remediation=(
                    "Require an explicit `--stage1-scorer {neural_critic,heuristic_proxy}` flag and "
                    "fail loudly if `neural_critic` is selected without a verified critic sidecar."
                ),
            )
        )

    # 5. Clairvoyant single-world CF-DPO selection
    cf_pair_lines = _find_lines(
        r"def extract_cf_dpo_pairs_from_search_results|by_rng\.setdefault\(int\(fr\.rng_seed\)"
    )
    if cf_pair_lines and not has_belief_resampling:
        findings.append(
            FoWFinding(
                code="CLAIRVOYANT_SINGLE_WORLD_SELECTION",
                severity="HIGH",
                summary=(
                    "CF-DPO pair extraction labels `(winner, loser)` from outcomes on the single true "
                    "hidden world state. Distilling `argmax_a Outcome(s_true_hidden, a)` into a "
                    "FoW-only policy `pi(a | o_FoW)` teaches Bayes-inconsistent clairvoyant gambles."
                ),
                evidence_lines=cf_pair_lines[:8],
                remediation=(
                    "Only emit distillation pairs when a plan beats baseline in *expected* value "
                    "across M >= 4 FoW-consistent belief particles (or unseen-map T0 validation)."
                ),
            )
        )

    # 6. Post-divergence cf_group_id pollution across full trajectory
    cf_group_lines = _find_lines(r't_bucket\s*=\s*max\(0,\s*int\(rec_copy\["turn"\]\)\)\s*//\s*5|rec_copy\["cf_group_id"\]')
    if cf_group_lines:
        findings.append(
            FoWFinding(
                code="POST_DIVERGENCE_CF_GROUP_POLLUTION",
                severity="MEDIUM",
                summary=(
                    "`package_cf_dpo_pairs_to_npz` assigns shared `cf_group_id` by 5-turn buckets "
                    "across the entire 0..360T trajectory (including pre-fork turns before `fork_t` "
                    "and post-divergence states 100+ turns later), attributing branch-level outcomes "
                    "to non-comparable states."
                ),
                evidence_lines=cf_group_lines[:8],
                remediation=(
                    "Restrict CF-DPO / distillation loss masks strictly to the fork decision window "
                    "`[fork_t, fork_t + plan_window]` where competing branches share the same FoW root."
                ),
            )
        )

    n_critical = sum(1 for f in findings if f.severity == "CRITICAL")
    n_high = sum(1 for f in findings if f.severity == "HIGH")
    n_medium = sum(1 for f in findings if f.severity == "MEDIUM")
    fow_clean = (n_critical == 0 and n_high == 0)

    return {
        "source_name": source_name,
        "n_lines": len(lines),
        "has_belief_resampling": has_belief_resampling,
        "fow_clean": fow_clean,
        "severity_counts": {
            "CRITICAL": n_critical,
            "HIGH": n_high,
            "MEDIUM": n_medium,
        },
        "finding_codes": [f.code for f in findings],
        "findings": [f.to_dict() for f in findings],
    }


def audit_fow_search_file(path: Union[str, Path]) -> Dict[str, Any]:
    p = Path(path)
    return audit_fow_search_source(p.read_text(encoding="utf-8"), source_name=str(p))


# ============================================================================
# 5. Hard Pre-Search Allocation Gate ($180 Search Budget Gate S0)
# ============================================================================

@dataclasses.dataclass(frozen=True)
class SearchGateThresholds:
    """Quantitative thresholds required before unlocking the $180 search budget."""

    min_pairwise_acc_beams_plus_base: float = 0.62
    min_ndcg_at_1: float = 0.70
    min_within_pos_delta_spearman: float = 0.25
    min_non_time_win_flips_per_usd: float = 0.25
    require_fow_clean: bool = True
    require_cf_ranking_measured: bool = True


def evaluate_critic_search_gate(
    vgs_audit: Mapping[str, Any],
    fow_audit: Mapping[str, Any],
    *,
    rl_critic_audit: Optional[Mapping[str, Any]] = None,
    thresholds: SearchGateThresholds = SearchGateThresholds(),
) -> Dict[str, Any]:
    """Evaluate hard GO / BLOCK gate before spending any of the $180 search allocation."""
    reasons: List[str] = []

    pw_acc = vgs_audit.get("pooled_pairwise_beams_plus_baseline_accuracy")
    if pw_acc is None:
        pw_acc = (vgs_audit.get("pairwise_ranking") or {}).get("beams_plus_baseline_accuracy")
    if pw_acc is None or float(pw_acc) < thresholds.min_pairwise_acc_beams_plus_base:
        reasons.append(
            f"FAIL pairwise_acc={pw_acc} < {thresholds.min_pairwise_acc_beams_plus_base:.2f}"
        )

    ndcg1 = vgs_audit.get("pooled_ndcg_at_1")
    if ndcg1 is None:
        ndcg1 = (vgs_audit.get("ndcg") or {}).get("ndcg_at_1_beams_plus_baseline")
    if ndcg1 is None or float(ndcg1) < thresholds.min_ndcg_at_1:
        reasons.append(f"FAIL ndcg_at_1={ndcg1} < {thresholds.min_ndcg_at_1:.2f}")

    within_sp = vgs_audit.get("mean_within_position_delta_spearman")
    if within_sp is None:
        within_sp = (vgs_audit.get("correlations") or {}).get(
            "within_position_spearman_delta_comp_vs_delta_s2"
        )
    if within_sp is None or float(within_sp) < thresholds.min_within_pos_delta_spearman:
        reasons.append(
            f"FAIL within_pos_delta_spearman={within_sp} < {thresholds.min_within_pos_delta_spearman:.2f}"
        )

    nt_per_usd = vgs_audit.get("non_time_win_flips_per_usd")
    if nt_per_usd is None:
        nt_per_usd = (vgs_audit.get("outcome_and_dollar_efficiency") or {}).get(
            "non_time_win_flips_per_usd"
        )
    if nt_per_usd is None or float(nt_per_usd) < thresholds.min_non_time_win_flips_per_usd:
        reasons.append(
            f"FAIL non_time_win_flips_per_usd={nt_per_usd} < {thresholds.min_non_time_win_flips_per_usd:.2f}"
        )

    if thresholds.require_fow_clean and not bool(fow_audit.get("fow_clean", False)):
        reasons.append(
            f"FAIL fow_clean=False (findings={fow_audit.get('finding_codes', [])})"
        )

    if thresholds.require_cf_ranking_measured and rl_critic_audit is not None:
        if not bool(rl_critic_audit.get("counterfactual_ranking_measured", False)):
            reasons.append("FAIL online_rl val_cf_rank_loss is null (counterfactual ranking unmeasured)")

    verdict = "GO" if not reasons else "BLOCK"
    return {
        "verdict": verdict,
        "approved_for_search_spend": (verdict == "GO"),
        "n_failed_checks": len(reasons),
        "failed_checks": reasons,
        "thresholds": dataclasses.asdict(thresholds),
    }


def render_audit_markdown(payload: Mapping[str, Any]) -> str:
    """Render concise Markdown audit report for terminal or doc inclusion."""
    lines = ["# Critic Counterfactual-Ranking & FoW-Safe Search Audit", ""]
    if "gate" in payload:
        g = payload["gate"]
        lines.append(f"**Pre-Search Gate Verdict (`$180` Search Allocation):** `{g['verdict']}`")
        if g.get("failed_checks"):
            for r in g["failed_checks"]:
                lines.append(f"- {r}")
        lines.append("")

    if "vgs_audit" in payload:
        va = payload["vgs_audit"]
        lines.append("## 1. VGS Counterfactual Ranking & Win-Lift per Dollar")
        if "per_run" in va:
            lines.append(
                f"- Pooled runs: `{va['n_runs']}`, positions: `{va['total_positions']}`, "
                f"spend: `${va['total_spend_usd']:.4f}`"
            )
            lines.append(
                f"- Pairwise ranking accuracy: beams-only=`{va['pooled_pairwise_beams_only_accuracy']}`, "
                f"beams+baseline=`{va['pooled_pairwise_beams_plus_baseline_accuracy']}`"
            )
            lines.append(f"- Pooled NDCG@1: `{va['pooled_ndcg_at_1']}`")
            lines.append(
                f"- Cross-position vs Within-position Spearman: "
                f"cross=`{va['mean_cross_position_spearman']}` vs "
                f"within-pos Δ=`{va['mean_within_position_delta_spearman']}`"
            )
            lines.append(
                f"- Official win flips: `{va['total_beam_official_win_flips']}` "
                f"(non-time: `{va['total_beam_non_time_win_flips']}`), "
                f"win-lift/$=`{va['official_win_flips_per_usd']}`, "
                f"non-time win-lift/$=`{va['non_time_win_flips_per_usd']}`"
            )
        else:
            pw = va["pairwise_ranking"]
            lines.append(
                f"- Track `{va['track']}`: positions=`{va['n_positions']}`, spend=`${va['spend_usd']:.4f}`, "
                f"pairwise(beams+base)=`{pw['beams_plus_baseline_accuracy']}`, "
                f"NDCG@1=`{va['ndcg']['ndcg_at_1_beams_plus_baseline']}`"
            )
        lines.append("")

    if "fow_audit" in payload:
        fa = payload["fow_audit"]
        lines.append("## 2. Fog-of-War Search Leak Audit")
        lines.append(
            f"- Source: `{fa['source_name']}` (`{fa['n_lines']}` lines), "
            f"`fow_clean={fa['fow_clean']}`, severities=`{fa['severity_counts']}`"
        )
        for f in fa.get("findings", []):
            lines.append(f"- **[{f['severity']}] `{f['code']}`** (lines {f['evidence_lines']}): {f['summary']}")
        lines.append("")

    return "\n".join(lines)


# ============================================================================
# 6. CLI Entrypoint
# ============================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Audit Critic Counterfactual-Ranking & Fog-of-War Search Integrity"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    c_p = sub.add_parser("critic-audit", help="Compute pairwise ranking accuracy, NDCG@1, and win-lift/$ on VGS dirs")
    c_p.add_argument("--vgs-dirs", nargs="+", required=True, help="One or more VGS artifact directories")
    c_p.add_argument("--rl-metrics", default="", help="Optional online RL metrics.json to dissect")
    c_p.add_argument("--rl-npz", default="", help="Optional online RL batch.npz for return variance decomposition")
    c_p.add_argument("--out-json", default="")
    c_p.add_argument("--out-md", default="")

    f_p = sub.add_parser("fow-audit", help="Static Fog-of-War leak audit of a VGS Python source file")
    f_p.add_argument("--source", required=True, help="Path to fc_value_guided_search.py")
    f_p.add_argument("--out-json", default="")

    full_p = sub.add_parser("full-audit", help="Run critic ranking audit + FoW leak audit + $180 search gate verdict")
    full_p.add_argument("--vgs-dirs", nargs="+", required=True)
    full_p.add_argument("--source", required=True)
    full_p.add_argument("--rl-metrics", default="")
    full_p.add_argument("--rl-npz", default="")
    full_p.add_argument("--out-json", default="")
    full_p.add_argument("--out-md", default="")

    args = ap.parse_args(argv)
    payload: Dict[str, Any] = {}

    if args.cmd == "critic-audit":
        payload["vgs_audit"] = (
            audit_vgs_directory(args.vgs_dirs[0])
            if len(args.vgs_dirs) == 1
            else audit_multi_vgs_directories(args.vgs_dirs)
        )
        if args.rl_metrics:
            payload["rl_critic_audit"] = audit_online_rl_critic_metrics(
                args.rl_metrics, batch_npz_path=args.rl_npz or None
            )
    elif args.cmd == "fow-audit":
        payload["fow_audit"] = audit_fow_search_file(args.source)
    else:
        va = (
            audit_vgs_directory(args.vgs_dirs[0])
            if len(args.vgs_dirs) == 1
            else audit_multi_vgs_directories(args.vgs_dirs)
        )
        fa = audit_fow_search_file(args.source)
        ra = (
            audit_online_rl_critic_metrics(args.rl_metrics, batch_npz_path=args.rl_npz or None)
            if args.rl_metrics
            else None
        )
        gate = evaluate_critic_search_gate(va, fa, rl_critic_audit=ra)
        payload = {
            "vgs_audit": va,
            "fow_audit": fa,
            "rl_critic_audit": ra,
            "gate": gate,
        }

    if getattr(args, "out_json", ""):
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if getattr(args, "out_md", ""):
        md_p = Path(args.out_md)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(render_audit_markdown(payload), encoding="utf-8")

    print(json.dumps(payload, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
