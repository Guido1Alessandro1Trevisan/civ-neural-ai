#!/usr/bin/env python3
"""Two Independent Cross-Model Councils (Bug-Hunting + Scientific Research) & Batch Distribution Auditor.

Implements adversarial 3-stage scientific governance with zero infra bloat:
  - Stage 1 (Independent parallel investigation): Two cross-model agents (`claude` and `codex`,
    with `agy` fallback) investigate in parallel WITHOUT seeing each other's conclusions.
    Models rotate roles on every cycle (`cycle_idx % 2`) so neither model's blind spots ossify.
  - Stage 2 (Adversarial cross-examination): Both agents exchange Stage 1 reports and attempt
    to disprove, stress-test, or refine each other's claims.
  - Stage 3 (Empirical arbitration): Handed as a structured JSON dossier to the single exclusive
    Cloud Research Director (`fc_director_supervisor.py`), which MUST reproduce bugs via code/tests
    before classifying them as CONFIRMED_BUG and enforces all release gates.

Zero-torch control-plane safe (imports only stdlib + numpy).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fc_lab_coord import write_json_atomic  # noqa: E402
import fc_lab_memory as lab_mem  # noqa: E402

BUG_AUDIT_SURFACES: Tuple[str, ...] = (
    "RL mathematics (PPO/CISPO/GRPO, GAE, importance sampling, discounting, losses)",
    "Neural architecture (dead heads, gradient starvation, feature scaling, BPTT memory)",
    "Observation integrity (stale caches, coordinates, threat features, Fog-of-War leakage)",
    "Action-space integrity (missing legal actions, queue lock-ins, phantom moves, truncation)",
    "Reward integrity (missing events, credit timing, shaping dominance, reward hacking)",
    "Engine integrity (vanilla BNW parity, combat mechanics, production, diplomacy, resources)",
    "Distributed infrastructure (data loss, compression, worker stalls, quotas, storage)",
    "Scientific validity (paired controls, pooled metrics, holdout discipline, selection bias)",
    "Wildcard unknown failure classes (outside all 8 standard categories above)",
)

EVIDENCE_TAXONOMY_RULES = (
    "CLASSIFY EVERY FINDING STRICTLY AS ONE OF:\n"
    "  - CONFIRMED_BUG: ONLY if accompanied by exact file:line AND a concrete executable reproducer command.\n"
    "  - SUSPECTED_BUG: Concrete code/data evidence requiring reproduction by the Verification Authority.\n"
    "  - METHODOLOGICAL_WEAKNESS: Controlled experiment or mathematical argument (NOT a simple code bug).\n"
    "  - OPTIMIZATION_OPPORTUNITY: Measured compute/throughput/memory bottleneck.\n"
    "  - RESEARCH_HYPOTHESIS: Falsifiable prediction + proposed matched experiment.\n"
    "READ-ONLY ADVISORY MODE: Do NOT edit files, commit, push, or launch cloud VMs. "
    "Keep file/grep tool calls concise (<=8 targeted reads) so you always emit a final written report within turn and time limits. "
    "Never invent bugs; returning 'NO_NEW_HIGH_SEVERITY_FINDINGS' is rewarded over speculation."
)

# Match the actor and learner wire IDs without importing the training stack.
DIFF_NAMES = {0: "prince", 1: "king", 2: "emperor", 3: "immortal", 4: "deity", 5: "selfplay"}

METHOD_ROI_FAMILIES: Tuple[str, ...] = (
    "es",
    "guided_es",
    "rl_ppo_awr",
    "ensemble",
    "critic_search",
    "causal_triage",
    "distill_dagger",
    "deity_curriculum",
)

HYPERBAND_RUNG_PROTOCOL = (
    "HYPERBAND RUNGS (Multi-Fidelity Escalation):\n"
    "  - Rung 0 ($0 shard screen / causal loss triage): FoW cert, holdout shard screen, `scripts/fc_causal_loss_triage.py` (ONCE per new champion, not every turn).\n"
    "  - Rung 1 ($0.45 GPU or 180-360g smoke): cheap GPU burst (w/ shuffled-reward null check) or 180-360g paired Spot CPU screen.\n"
    "  - Rung 2 (720-1080g paired confirm w/ anytime-valid futility stop): `fc_eval_fleet.py --sequential-futility --min-futility-pairs 180` (halt only on `cs_upper_pp < 0`).\n"
    "  - Rung 3 (2,160g+ promotion w/ multiple-testing audit): full promotion + sealed Deity w/ `--n-hypotheses K`.\n"
    "RETIRE-CONFIG-NOT-FAMILY RULE: Retire failed configs on evidence, NEVER permanently ban an algorithm family "
    "(e.g., Guided ES rescued `trunk_lora`; Pure-Critic Tight-KL AWR rescued offline AWR)."
)

V17_ENGINE_CAPABILITY_TRUTH_TABLE: str = (
    "COMPILED v17 ENGINE CAPABILITY TRUTH TABLE (Verify Against Real C++ Before Proposing Any Env Flag or Victory Track):\n"
    "  (a) CIV5_FC_PLAN_BIAS ONLY accepts: none | buy_defender | reposition_units | buy_and_reposition "
    "(wave17-tactsearch/CivFullControlCore.h:2079-2093 — ANY other string silently parses to PLAN_BIAS_NONE=0 no-op! "
    "CIV5_FC_PATH2_WAR_PORTFOLIO is NOT compiled in v17-tactsearch-avx2; CIV5_FC_MACRO_EPS silently clamps at 0.25).\n"
    "  (b) CIV5_FC_PLAN_SUB_MASK != 0xFFFFFFFF unlocks logged CIV5_FC_MACRO_EPS exploration on "
    "SUB 12 (DIPLO_DECLARE_WAR / CS gifts), SUB 10 (MILITARY_OP), and SUB 13 (ESPIONAGE/WC) with zero C++ rebuild.\n"
    "  (c) v17 Culture/Tourism Victory is STRUCTURALLY BLOCKED in C++ (GetTourism() called 0 times — "
    "NEVER spend budget on Culture/Tourism Victory in v17).\n"
    "  (d) Diplomacy CS gold-gifts are hard-masked when a rival leads by > 2*iGain "
    "(CivFullControlDiplo.h:2452-2459 — account for this hard mask in Diplomatic Victory plans).\n"
    "MANDATORY LAB SELF-AUDIT CHECKLIST (Every Council Turn):\n"
    "  1. Verify all planned CIV5_FC_* env flags/values/turn windows against compiled C++ reality above (reject silent no-ops).\n"
    "  2. Audit any new fitness/reward function for proxy reward-hacking, survival-vs-win mismatch, or gradient/action masking.\n"
    "  3. Inspect win_modes, non_space%, dows_init/g, and cap_cities/g (cities_captured) for victory-mode collapse (e.g., 98% Science / 0% DOW lock-in)."
)


def format_engine_reality_and_meta_audit_block(
    *,
    is_critic_seat: bool = False,
    repo_dir: Optional[Path] = None,
) -> str:
    """Format the permanent Engine Reality & Lab Meta-Audit Lens for Scientific Research Council Stage-1 seats."""
    root = Path(repo_dir) if repo_dir is not None else Path(__file__).resolve().parents[1]
    v18_staged = (root / "cpp" / "path2_staged" / "wave18-multi-victory").is_dir()
    v18_bins = list((root / "runs" / "bin").glob("v18*")) if (root / "runs" / "bin").is_dir() else []
    lines = [
        "=== ENGINE REALITY & LAB META-AUDIT LENS (COMPILED v17 TRUTH TABLE) ===",
        V17_ENGINE_CAPABILITY_TRUTH_TABLE,
    ]
    if v18_bins or v18_staged:
        bin_note = f"compiled binary ready ({v18_bins[0].name})" if v18_bins else "staged in cpp/path2_staged/wave18-multi-victory"
        lines.append(
            f"  (e) DYNAMIC ENGINE UPDATE — v18 MULTI-VICTORY AVAILABLE ({bin_note}): "
            "v18 unlocks d_world_in=32 FoW-legal Culture/Tourism observations + uncapped City-State gold gifts + Concert Tour fix. "
            "The v17 Culture/Tourism ban applies ONLY to v17 binaries — DO NOT block v18 Culture/Diplomacy LEAP islands."
        )
    if is_critic_seat:
        lines.append(
            "SEAT-2 CRITIC ENFORCEMENT: Explicitly reject any proposal that uses uncompiled/no-op CIV5_FC_* strings, "
            "targets C++-blocked Culture/Tourism in v17, introduces a gameable/gradient-masked fitness or reward proxy, "
            "or fails to address win_modes / dows_init / cities_captured mode collapse."
        )
    return "\n".join(lines)


def classify_method_family(tag: str, hypothesis: str = "") -> str:
    """Classify a prediction tag (and optional hypothesis) into one of the 8 empirical ROI method families."""
    t = str(tag or "").strip().lower()
    h = str(hypothesis or "").strip().lower()
    blob = f"{t} {h}".strip()
    has_exit_tok = bool(re.search(r"(?:^|[_\-\s])exit(?:[_\-\d]|$)", t))
    has_moe_tok = bool(re.search(r"(?:^|[_\-\s])moe(?:[_\-\d]|$)", t))
    has_es_tok = bool(re.search(r"(?:^|[_\-\s])es(?:[_\-\d]|$)", t))
    if (
        any(tok in t for tok in ("guided_es", "guided-es", "ges_", "surrogate_es", "critic_guided_es", "grad_guided_es", "guided_lora", "guided_trunk"))
        or ("guided" in t and not has_exit_tok and not any(tok in t for tok in ("search", "mcts", "receding")))
        or "guided es" in h
    ):
        return "guided_es"
    if any(tok in blob for tok in ("causal_triage", "loss_triage", "causal_loss_triage", "failure_triage", "forensic_triage")):
        return "causal_triage"
    if any(tok in blob for tok in ("deity_curriculum", "backwards_curriculum", "deity_curr", "deity_bridge", "deity_stage", "curriculum")):
        return "deity_curriculum"
    if any(tok in t for tok in ("distill", "dagger", "behavior_cloning", "bc_", "surgical", "kickstart")) and not (
        has_es_tok or any(tok in t for tok in ("_es", "crn_es", "lm_ma_es", "1wave_es", "head_v", "trunk_lora"))
    ):
        return "distill_dagger"
    if has_moe_tok or any(tok in blob for tok in ("ens2", "ens3", "ens4", "ensemble", "soup", "qd_ens", "diverse_ens", "quality_diversity")):
        return "ensemble"
    if has_exit_tok or any(tok in blob for tok in ("ismcts", "mcts", "value_critic", "critic_search", "counterfactual", "tactsearch", "lookahead", "tree_search", "receding", "portfolio", "expert_iter")):
        return "critic_search"
    if any(tok in blob for tok in ("ppo", "cppo", "cispo", "awr", "grpo", "bptt", "online_rl", "pure_critic_awr", "tight_kl", "option_preference")):
        return "rl_ppo_awr"
    if has_es_tok or any(tok in t for tok in ("_es", "crn_es", "lmmes", "lm_ma_es", "cma_es", "trunk_lora", "bridge_v", "head_v", "1wave_es", "policy_opt", "es_climb")):
        return "es"
    if any(tok in t for tok in ("distill", "dagger", "surgical", "kickstart")):
        return "distill_dagger"
    return "other"


def _is_offline_proxy_only_event(record: Mapping[str, Any]) -> bool:
    """Return True when a prediction resolution reflects an offline proxy / screen-only check rather than live playing strength."""
    if record.get("promoted") is True or record.get("live_promoted") is True:
        return False
    blob = " ".join(
        str(record.get(k) or "")
        for k in ("observed_metric", "lesson", "tag", "verdict", "outcome")
    ).lower()
    return any(tok in blob for tok in ("no-promote", "no_promote", "screen only", "offline", "holdout", "causal_gate", "proxy"))


def _is_live_promotion_event(record: Mapping[str, Any]) -> bool:
    """Only affirmative decisions count. Tags, plans and lessons are not verdicts."""
    flags = (record.get("live_promoted"), record.get("promoted"))
    if (record.get("confounded") or record.get("succeeded") is False
            or record.get("live_eval") is False or any(f is False for f in flags)):
        return False
    verdicts = [str(record[k]).strip().upper() for k in ("verdict", "outcome") if record.get(k)]
    observed = str(record.get("observed_metric") or "").strip().upper()
    positive = {"PROMOTE", "PROMOTED", "NEW CHAMPION"}
    if any(v not in positive for v in verdicts):
        return False
    if re.search(r"\b(?:NO|NOT|NEVER|DIDN'T)[ _-]+(?:PROMOT|NEW CHAMPION)", observed):
        return False
    if any(f is True for f in flags):
        return True
    if record.get("succeeded") is not True:
        return False
    if record.get("live_eval") is not True and _is_offline_proxy_only_event(record):
        return False
    # Older RESOLVE rows carry only an observed_metric, without a verdict field.
    return bool(verdicts) or observed in positive


def compute_method_roi_ledger(runs_dir: Path, *, discount_gamma: float = 0.85) -> Dict[str, Any]:
    """Compute per-method-family empirical ROI & Discounted UCB (gamma=0.85) priority metrics
    from `runs/research_predictions.jsonl` and `runs/predictions.jsonl`.

    Uses exponential recency discounting (non-stationary Discounted UCB) and weights real live
    closed-loop promotions strictly above offline proxy passes, while never permanently banning
    an algorithm family (`ucb_priority_score >= 0.05` always).
    """
    predicts: Dict[str, Dict[str, Any]] = {}
    resolves: List[Dict[str, Any]] = []
    seen_resolve_ids: set[str] = set()
    rdir = Path(runs_dir)
    for fname in ("research_predictions.jsonl", "predictions.jsonl"):
        p = rdir / fname
        if not p.is_file():
            continue
        try:
            lines = p.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for ln in lines:
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            ev = str(obj.get("event") or "").upper()
            pid = str(obj.get("pred_id") or "").strip()
            if not pid:
                continue
            if ev == "PREDICT":
                predicts[pid] = obj
            elif ev == "RESOLVE":
                if pid not in seen_resolve_ids:
                    seen_resolve_ids.add(pid)
                    resolves.append(obj)

    gamma = max(0.5, min(1.0, float(discount_gamma)))
    acc: Dict[str, Dict[str, Any]] = {
        fam: {
            "n_runs": 0,
            "n_succeeded": 0,
            "n_falsified": 0,
            "n_confounded": 0,
            "live_promotions": 0,
            "total_spend_usd": 0.0,
            "disc_runs": 0.0,
            "disc_promotions": 0.0,
            "disc_clean": 0.0,
            "disc_reward": 0.0,
            "disc_fals": 0.0,
            "disc_spend": 0.0,
        }
        for fam in METHOD_ROI_FAMILIES
    }
    total_spend_all = unclassified_spend = 0.0
    n_res_total = len(resolves)
    for idx, r in enumerate(resolves):
        pid = str(r.get("pred_id") or "")
        pred = predicts.get(pid) or {}
        tag = str(r.get("tag") or pred.get("tag") or "")
        hyp = str(pred.get("hypothesis") or r.get("hypothesis") or "")
        fam = classify_method_family(tag, hyp)
        cost = max(0.0, float(r.get("actual_cost_usd") or 0.0))
        total_spend_all += cost
        if fam not in acc:
            unclassified_spend += cost
            continue
        bucket = acc[fam]
        age = max(0, (n_res_total - 1) - idx)
        w = gamma ** age
        bucket["n_runs"] += 1
        bucket["disc_runs"] += w
        bucket["total_spend_usd"] += cost
        bucket["disc_spend"] += w * cost
        if r.get("confounded") is True:
            bucket["n_confounded"] += 1
        elif r.get("succeeded") is True:
            bucket["n_succeeded"] += 1
            bucket["disc_clean"] += w
            if _is_live_promotion_event(r):
                bucket["live_promotions"] += 1
                bucket["disc_promotions"] += w
                bucket["disc_reward"] += w * 1.15
            elif _is_offline_proxy_only_event(r):
                # Offline proxy / screen-only passes get heavily discounted credit so they
                # never dominate genuine live playing-strength wins.
                bucket["disc_reward"] += w * 0.30
            else:
                bucket["disc_reward"] += w * 1.0
        else:
            bucket["n_falsified"] += 1
            bucket["disc_clean"] += w
            bucket["disc_fals"] += w

    total_disc_runs = max(1.0, sum(float(b["disc_clean"]) for b in acc.values()))
    families_out: Dict[str, Dict[str, Any]] = {}
    for fam in METHOD_ROI_FAMILIES:
        b = acc[fam]
        n_runs = int(b["n_runs"])
        n_succ = int(b["n_succeeded"])
        n_fals = int(b["n_falsified"])
        n_conf = int(b["n_confounded"])
        n_live_promo = int(b["live_promotions"])
        n_clean = n_succ + n_fals
        tot_spend = round(float(b["total_spend_usd"]), 2)
        success_rate = round(float(n_succ) / float(n_clean), 4) if n_clean > 0 else 0.0
        avg_cost = round(float(tot_spend) / float(n_runs), 2) if n_runs > 0 else 0.0

        # Non-stationary Discounted UCB (gamma=0.85):
        #   - Recency-weighted empirical reward (full credit on live PROMOTE, 0.45x on non-promo pass)
        #   - Mild cost normalization (avoid biasing toward tiny $0.50 dead-end tweaks)
        #   - Discounted UCB exploration bonus sqrt(ln(N_disc + e) / (n_disc + 1))
        #   - Saturating penalty for recent clean duds, floored at >= 0.05 (never permanently bans)
        d_clean = float(b["disc_clean"])
        d_rew = float(b["disc_reward"])
        d_fals = float(b["disc_fals"])
        d_spend = float(b["disc_spend"])
        # Spend includes confounded attempts, so its denominator must include them too.
        d_runs = float(b["disc_runs"])
        d_promo = float(b["disc_promotions"])
        eff_cost = d_spend / d_runs if d_runs else 5.0
        mu = float(d_rew + 0.75) / float(d_clean + 2.5)
        cost_norm = 1.0 / (1.0 + 0.5 * math.log(1.0 + max(0.0, eff_cost) / 8.0))
        roi_term = mu * cost_norm + 0.30 * min(1.0, (d_promo + 0.35 * d_rew) / max(1.0, d_spend / 6.0))
        explore_term = 0.35 * math.sqrt(math.log(total_disc_runs + math.e) / (d_clean + 1.0))
        dud_penalty = (
            0.35
            * (1.0 - math.exp(-(d_fals * max(0.5, eff_cost / 10.0)) / 4.0))
            * (1.0 - mu)
        )
        ucb_score = round(max(0.05, roi_term + explore_term - dud_penalty), 4)

        if n_clean == 0:
            status_hint = "unexplored"
        elif (d_promo >= 0.5 or (d_clean and 1 - d_fals / d_clean >= 0.35)) and eff_cost <= 12.0:
            status_hint = "high_roi"
        elif n_fals >= 3 and d_clean and 1 - d_fals / d_clean < 0.20 and eff_cost >= 8.0:
            status_hint = "diminishing_returns_retire_failed_configs"
        else:
            status_hint = "active"

        families_out[fam] = {
            "family": fam,
            "n_runs": n_runs,
            "n_clean": n_clean,
            "n_succeeded": n_succ,
            "n_falsified": n_fals,
            "n_confounded": n_conf,
            "live_promotions": n_live_promo,
            "discounted_n_clean": round(d_clean, 3),
            "discounted_live_promotions": round(d_promo, 6),
            "discounted_avg_cost_usd": round(eff_cost, 4) if d_runs else 0.0,
            "total_spend_usd": tot_spend,
            "success_rate": success_rate,
            "avg_cost_usd": avg_cost,
            "ucb_priority_score": ucb_score,
            "status_hint": status_hint,
        }

    ranked = sorted(
        METHOD_ROI_FAMILIES,
        key=lambda f: (-families_out[f]["ucb_priority_score"], families_out[f]["discounted_avg_cost_usd"], f),
    )
    return {
        "total_resolved": len(resolves),
        "total_spend_usd": round(total_spend_all, 2),
        "unclassified_spend_usd": round(unclassified_spend, 2),
        "families": families_out,
        "ranked_families": ranked,
        "top_recommended_families": ranked[:3],
    }


def format_method_roi_and_hyperband_block(
    roi_ledger: Mapping[str, Any],
    *,
    plateau_pivot_required: bool = False,
) -> str:
    """Format the canonical EMPIRICAL METHOD-ROI ALLOCATOR & HYPERBAND RUNG PROTOCOL block."""
    fams = roi_ledger.get("families") or {}
    ranked = list(roi_ledger.get("ranked_families") or METHOD_ROI_FAMILIES)
    lines = [
        "=== EMPIRICAL METHOD-ROI ALLOCATOR & HYPERBAND RUNG PROTOCOL ===",
        f"Ledger: n={roi_ledger.get('total_resolved', 0)}, spend=${roi_ledger.get('total_spend_usd', 0.0)}, "
        f"unclassified=${roi_ledger.get('unclassified_spend_usd', 0.0)}, top_ucb={list(roi_ledger.get('top_recommended_families') or ranked[:3])}",
    ]
    for fam in ranked:
        m = fams.get(fam)
        if not isinstance(m, Mapping):
            continue
        lines.append(
            f"  - {fam}: ucb={float(m.get('ucb_priority_score', 0.0)):.3f} "
            f"n={int(m.get('n_runs', 0))}({int(m.get('n_succeeded', 0))}ok/{int(m.get('n_falsified', 0))}f/{int(m.get('n_confounded', 0))}c) "
            f"${float(m.get('total_spend_usd', 0.0)):.0f}(avg ${float(m.get('avg_cost_usd', 0.0)):.1f}) [{m.get('status_hint', 'active')}]"
        )
    lines.append(HYPERBAND_RUNG_PROTOCOL)
    if plateau_pivot_required:
        lines.append(
            "!!! MANDATORY PLATEAU CAUSAL TRIAGE GATE (plateau_pivot_required=True): "
            "Run `scripts/fc_causal_loss_triage.py` (Rung 0) ONCE per new champion before blind sweeps, then target highest-UCB families."
        )
    return "\n".join(lines)


def audit_batch_distribution(npz_path: Path) -> Dict[str, Any]:
    """Audit actual consumed PPO training distribution across difficulty, stage, subsystem, length & outcome."""
    p = Path(npz_path)
    if not p.is_file():
        return {"ok": False, "error": f"missing_batch:{p}"}
    try:
        with np.load(p, allow_pickle=False) as z:
            keys = set(z.files)
            n = int(z["decision_id"].shape[0]) if "decision_id" in keys else (
                int(z["diff_id"].shape[0]) if "diff_id" in keys else 0
            )
            if n <= 0:
                return {"ok": False, "error": "empty_batch", "path": str(p)}
            out: Dict[str, Any] = {"ok": True, "path": str(p), "n_rows": n}
            if "diff_id" in keys:
                d_arr = np.asarray(z["diff_id"], dtype=np.int64)
                vals, cnts = np.unique(d_arr, return_counts=True)
                out["diff_row_share"] = {
                    DIFF_NAMES.get(int(v), f"diff_{int(v)}"): round(float(c) / n, 4) for v, c in zip(vals, cnts)
                }
            if "turn" in keys:
                t_arr = np.asarray(z["turn"], dtype=np.int64)
                out["game_stage_share"] = {
                    "early_t0_99": round(float(np.mean(t_arr < 100)), 4),
                    "mid_t100_199": round(float(np.mean((t_arr >= 100) & (t_arr < 200))), 4),
                    "late_t200_plus": round(float(np.mean(t_arr >= 200)), 4),
                }
            if "sub_id" in keys:
                s_arr = np.asarray(z["sub_id"], dtype=np.int64)
                vals, cnts = np.unique(s_arr, return_counts=True)
                ranked = sorted(zip(vals, cnts), key=lambda kv: -int(kv[1]))
                out["top_subsystem_share"] = {f"sub_{int(v)}": round(float(c) / n, 4) for v, c in ranked[:6]}
                out["n_active_subsystems"] = len(vals)
            if "world_len" in keys:
                w_arr = np.asarray(z["world_len"], dtype=np.int64)
                vals, cnts = np.unique(w_arr, return_counts=True)
                out["world_len_share"] = {str(int(v)): round(float(c) / n, 4) for v, c in zip(vals, cnts)}
            if "episode_id" in keys:
                e_arr = np.asarray(z["episode_id"], dtype=np.int64)
                u_eps, e_idx, e_cnts = np.unique(e_arr, return_index=True, return_counts=True)
                out["n_episodes"] = int(len(u_eps))
                out["ep_len_mean"] = round(float(np.mean(e_cnts)), 1)
                out["ep_len_p90"] = round(float(np.percentile(e_cnts, 90)), 1)
                if "diff_id" in keys:
                    ep_diffs = d_arr[e_idx]
                    ep_len_by_diff: Dict[str, float] = {}
                    episodes_by_diff: Dict[str, int] = {}
                    for dv in np.unique(ep_diffs):
                        mask = ep_diffs == dv
                        name = DIFF_NAMES.get(int(dv), f"diff_{int(dv)}")
                        episodes_by_diff[name] = int(mask.sum())
                        ep_len_by_diff[name] = round(float(np.mean(e_cnts[mask])), 1)
                    out["episodes_by_diff"] = episodes_by_diff
                    out["ep_len_mean_by_diff"] = ep_len_by_diff
            if "official_outcome" in keys:
                o_arr = np.asarray(z["official_outcome"], dtype=np.int64)
                out["positive_outcome_row_share"] = round(float(np.mean(o_arr > 0)), 4)
                if "episode_id" in keys:
                    # Actors repeat the official outcome on every decision of the episode.
                    out["positive_outcome_episode_share"] = round(float(np.mean(o_arr[e_idx] > 0)), 4)

            # Enrich with sibling metrics.json (effective per-subsystem gradient contribution) & manifest.json (lag/retention)
            iteration = training_iteration_dir(p)
            met_p = iteration / "metrics.json"
            if met_p.is_file():
                try:
                    met = json.loads(met_p.read_text(encoding="utf-8"))
                    for mk in ("sub_grad_norm_by_sub", "mem_gru_grad_norm", "val_sub_effective_sample_count", "val_max_sub_kl"):
                        if mk in met:
                            out[mk] = met[mk]
                except Exception:
                    pass
            man_p = iteration.parent / "manifest.json"
            if man_p.is_file():
                try:
                    man = json.loads(man_p.read_text(encoding="utf-8"))
                    hist = man.get("history") or []
                    number = iteration.name.removeprefix("iter_")
                    if number.isdecimal():
                        hist = [h for h in hist if str(h.get("iteration")) == str(int(number))]
                    if hist:
                        ex = (hist[-1].get("telemetry") or {}).get("extra") or {}
                        for ek in (
                            "max_policy_lag_observed",
                            "stale_chunks_dropped",
                            "unit_order_retention_rate",
                            "unit_order_war_retention_rate",
                            "unit_order_peace_retention_rate",
                        ):
                            if ek in ex:
                                out[ek] = ex[ek]
                except Exception:
                    pass
            return out
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}:{exc}", "path": str(p)}


def training_iteration_dir(batch: Path) -> Path:
    """Resolve the original iteration of an archived learner batch, including numbered arms."""
    if batch.parent.name == "audit":
        matches = []
        for iteration in batch.parent.parent.glob("rl_*/iter_*"):
            number = iteration.name.removeprefix("iter_")
            if number.isdecimal() and batch.name == f"{iteration.parent.name[3:]}{int(number)}.npz":
                matches.append(iteration)
        if len(matches) == 1:
            return matches[0]
    return batch.parent


def find_latest_training_batch(runs_dir: Path) -> Optional[Path]:
    """Include live arb*/rl and archived learner batches, excluding shuffled/dry/derived audit datasets."""
    excluded_tokens = ("shuffled", "perm_null", "dry_", "smoke")
    def _is_eligible(p: Path) -> bool:
        if not p.is_file():
            return False
        rel = str(p).lower()
        return not any(tok in rel for tok in excluded_tokens)

    cands: List[Path] = []
    for pat in (
        "arb*/rl/iter_*/batch.npz",
        "arb*/*/iter_*/batch.npz",
        "online_rl/*/iter_*/batch.npz",
    ):
        for p in runs_dir.glob(pat):
            if _is_eligible(p):
                cands.append(p)
    for iteration in runs_dir.glob("v*_*/rl_*/iter_*"):
        number = iteration.name.removeprefix("iter_")
        if not number.isdecimal():
            continue
        arm = iteration.parent
        batch = iteration / "batch.npz"
        archived = arm.parent / "audit" / f"{arm.name[3:]}{int(number)}.npz"
        chosen = batch if batch.is_file() else archived
        if _is_eligible(chosen):
            cands.append(chosen)
    return max(cands, key=lambda p: p.stat().st_mtime_ns, default=None)


def select_rotated_pair(
    cycle_idx: int,
    primary_pair: Tuple[str, str] = ("claude", "codex"),
) -> Tuple[str, str]:
    """Rotate provider seat assignments across cycles so model blind spots never ossify."""
    a, b = primary_pair
    return (a, b) if (int(cycle_idx) % 2 == 0) else (b, a)


COUNCIL_QUOTA_OR_ERROR_MARKERS: Tuple[str, ...] = (
    "you've hit your",
    "hit your fable limit",
    "quota reached",
    "quota exceeded",
    "rate limit",
    "too many requests",
    "credit balance is too low",
    "authentication required",
    "not logged in",
    "please log in",
    "invalid api key",
    "overloaded_error",
)


def _text_looks_like_provider_error(text: str) -> Optional[str]:
    low = str(text or "").strip().lower()
    if not low:
        return "empty_output"
    for marker in COUNCIL_QUOTA_OR_ERROR_MARKERS:
        if marker in low and len(low) < 600:
            return marker
    return None


def _resolve_readonly_cmd(provider: str, prompt: str, *, timeout_sec: int) -> Optional[List[str]]:
    p = provider.strip().lower()
    if p == "claude":
        exe = shutil.which("claude")
        return [exe, "-p", prompt, "--max-turns", "24", "--permission-mode", "plan", "--allowedTools", "Read,Grep,Glob"] if exe else None
    if p == "claude:sonnet":
        exe = shutil.which("claude")
        return [exe, "-p", prompt, "--model", "sonnet", "--max-turns", "24", "--permission-mode", "plan", "--allowedTools", "Read,Grep,Glob"] if exe else None
    if p == "codex":
        exe = shutil.which("codex")
        return [
            exe,
            "exec",
            "--ephemeral",
            "-c",
            'model_reasoning_effort="medium"',
            "--sandbox",
            "read-only",
            "--skip-git-repo-check",
            prompt,
        ] if exe else None
    if p == "agy":
        exe = shutil.which("agy") or shutil.which(str(Path.home() / ".local/bin/agy"))
        return [exe, "-p", prompt, "--mode", "plan", "--effort", "medium", "--sandbox", "--output-format", "json", "--print-timeout", f"{int(timeout_sec)}s"] if exe else None
    return None


def default_council_agent_runner(
    provider: str,
    prompt: str,
    cwd: Path,
    timeout_sec: int,
) -> Tuple[bool, str, str]:
    """Execute one bounded read-only advisory council agent with a single shared wall-clock deadline
    across provider fallbacks (prevents 360s+360s+360s timeout multiplication before Director launch)."""
    base_order = [provider]
    if provider == "claude":
        base_order.append("claude:sonnet")
    fallbacks = base_order + [p for p in ("codex", "agy", "claude", "claude:sonnet") if p not in base_order]
    err_trace: List[str] = []
    env = dict(os.environ)
    local_bin = str(Path.home() / ".local" / "bin")
    if local_bin not in env.get("PATH", ""):
        env["PATH"] = f"{local_bin}:{env.get('PATH', '/usr/local/bin:/usr/bin:/bin')}"

    deadline = time.monotonic() + timeout_sec
    for idx, cand in enumerate(fallbacks):
        rem_total = deadline - time.monotonic()
        if rem_total < 1.0:
            break
        # Reserve a quarter for a short independent fallback. Charge process
        # startup and every retry to the same deadline, even for tiny budgets.
        per_try = max(1, int(min(rem_total, timeout_sec * .75 if idx == 0 else rem_total)))
        brief = ("Use the supplied evidence only, no tool calls. Respond in <=250 words."
                 if idx or "Stage-2 Cross-Examiner" in prompt else
                 "Use the inline digest. Limit additional checks to two targeted reads. Respond in <=450 words.")
        cmd = _resolve_readonly_cmd(cand, prompt + "\n" + brief, timeout_sec=per_try)
        if not cmd:
            err_trace.append(f"missing:{cand}")
            continue
        proc = None
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(cwd),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            out, err = proc.communicate(timeout=max(0., min(per_try, deadline - time.monotonic())))
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            if proc is not None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
                try:
                    proc.communicate(timeout=max(0., min(5., deadline - time.monotonic())))
                except subprocess.TimeoutExpired:
                    proc.wait()
            err_trace.append(f"timeout:{cand}:{per_try}s")
            continue
        except OSError as exc:
            err_trace.append(f"os_error:{cand}:{exc}")
            continue
        text = (out or "").strip()
        if cand == "agy" and rc == 0 and text:
            try:
                result = json.loads(text)
            except json.JSONDecodeError:
                result = None
            if not isinstance(result, dict) or result.get("status") != "SUCCESS":
                err_trace.append("provider_error:agy:invalid_or_failed_result")
                continue
            response = result.get("response")
            text = response.strip() if isinstance(response, str) else ""
        err_marker = _text_looks_like_provider_error(text)
        if rc == 0 and text and err_marker is None:
            return True, cand, text[:12000]
        if rc == 0 and err_marker is not None:
            err_trace.append(f"provider_error:{cand}:{err_marker}:{text[:120]}")
        else:
            err_trace.append(f"rc={rc}:{cand}:{(err or out or '').strip()[:160]}")
    joined = " | ".join(err_trace) if err_trace else "no_providers_attempted"
    return False, provider, f"COUNCIL_AGENT_FAILED: {joined[:480]}"


def build_inline_research_critic_digest(
    repo_dir: Path,
    runs_dir: Path,
    *,
    max_predictions: int = 8,
) -> str:
    """Build a compact inline research-history digest in Python so Council critics never fly blind
    even if a read-only CLI sandbox cannot execute local shell commands."""
    parts: List[str] = []
    pred_path = runs_dir / "research_predictions.jsonl"
    if pred_path.is_file():
        try:
            resolved: List[Dict[str, Any]] = []
            for raw in pred_path.read_text(encoding="utf-8").splitlines():
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    ev = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if str(ev.get("event") or "").upper() == "RESOLVE":
                    resolved.append(ev)
            recent = resolved[-max_predictions:]
            if recent:
                consec_fail = 0
                for ev in reversed(resolved):
                    if not bool(ev.get("succeeded")):
                        consec_fail += 1
                    else:
                        break
                lines = [
                    f"RECENT RESOLVED EXPERIMENTS (last {len(recent)} of {len(resolved)}; consecutive_failed={consec_fail}):"
                ]
                for ev in recent:
                    tag = str(ev.get("tag") or ev.get("pred_id") or "?")
                    ok_s = "PASS" if ev.get("succeeded") else "FAIL"
                    cost = ev.get("actual_cost_usd")
                    obs = str(ev.get("observed_metric") or "")[:220]
                    lesson = str(ev.get("lesson_learned") or "")[:180]
                    lines.append(f"  - [{ok_s} ${cost}] {tag}: {obs} | lesson: {lesson}")
                parts.append("\n".join(lines))
        except OSError:
            pass

    handoff_path = runs_dir / "HANDOFF.md"
    if handoff_path.is_file():
        try:
            text = handoff_path.read_text(encoding="utf-8")
            idx = text.find("\n## State ")
            snippet = text[idx + 1 : idx + 1201] if idx >= 0 else text[:1200]
            if snippet.strip():
                parts.append(f"LATEST HANDOFF EXCERPT:\n{snippet.strip()}")
        except OSError:
            pass

    lab_book_path = repo_dir / "docs" / "LAB_BOOK.md"
    if lab_book_path.is_file():
        try:
            tail = lab_book_path.read_text(encoding="utf-8")[-1200:].strip()
            if tail:
                parts.append(f"LATEST LAB_BOOK TAIL:\n{tail}")
        except OSError:
            pass

    return "\n\n".join(parts)


def _build_stage1_prompts(
    kind: str,
    *,
    surface: str,
    context_summary: str,
    batch_audit: Mapping[str, Any],
    inline_critic_digest: str = "",
    method_roi_block: str = "",
    engine_reality_block: str = "",
) -> Tuple[Tuple[str, str], Tuple[str, str]]:
    """Return `((seat1_role, seat1_prompt), (seat2_role, seat2_prompt))` with strict Stage-1 isolation."""
    audit_json = json.dumps(batch_audit, sort_keys=True)
    digest_block = f"\nINLINE EMPIRICAL RESEARCH DIGEST (read-only snapshot):\n{inline_critic_digest}\n" if inline_critic_digest else ""
    roi_block = f"\n{method_roi_block}\n" if method_roi_block else ""
    if kind == "bug_hunting":
        role1 = "Engine / Observation / Action-Space / FoW Auditor"
        role2 = "RL Math / Data Distribution / Reward / Eval / Infra Auditor"
        p1 = (
            f"You are Stage-1 Seat 1 ({role1}) of the CivRL Bug-Hunting Council.\n"
            f"PRIORITY AUDIT SURFACE (least recently audited): {surface}\n"
            f"LIVE CONTEXT:\n{context_summary}\n"
            f"{digest_block}"
            f"LATEST CONSUMED BATCH DISTRIBUTION AUDIT:\n{audit_json}\n\n"
            f"Inspect the repo independently (without consulting Seat 2) for real defects on the priority surface "
            f"and adjacent C++/engine/observation/action-space/FoW invariants. Report max 5 concrete findings.\n"
            f"{EVIDENCE_TAXONOMY_RULES}"
        )
        p2 = (
            f"You are Stage-1 Seat 2 ({role2}) of the CivRL Bug-Hunting Council.\n"
            f"PRIORITY AUDIT SURFACE (least recently audited): {surface}\n"
            f"LIVE CONTEXT:\n{context_summary}\n"
            f"{digest_block}"
            f"LATEST CONSUMED BATCH DISTRIBUTION AUDIT:\n{audit_json}\n\n"
            f"Inspect the repo independently (without consulting Seat 1) for real defects in RL math, data sampling/skew "
            f"(difficulty, map, stage, subsystem, episode length, policy lag), reward shaping, evaluation metrics, or distributed infra. "
            f"Report max 5 concrete findings.\n"
            f"{EVIDENCE_TAXONOMY_RULES}"
        )
        return (role1, p1), (role2, p2)

    role1 = "Paradigm, Portfolio & Expert-Iteration Strategist"
    role2 = "Independent Research Critic & Paradigm Challenger"
    eng_block_s1 = (
        f"\n{engine_reality_block}\n"
        if engine_reality_block
        else f"\n{format_engine_reality_and_meta_audit_block(is_critic_seat=False)}\n"
    )
    eng_block_s2 = (
        f"\n{engine_reality_block}\n"
        if engine_reality_block
        else f"\n{format_engine_reality_and_meta_audit_block(is_critic_seat=True)}\n"
    )
    p1 = (
        f"You are Stage-1 Seat 1 ({role1}) of the CivRL Scientific Research Council.\n"
        f"LIVE CONTEXT:\n{context_summary}\n"
        f"{digest_block}"
        f"{roi_block}"
        f"{eng_block_s1}"
        f"LATEST CONSUMED BATCH DISTRIBUTION AUDIT:\n{audit_json}\n\n"
        f"Read docs/RESEARCH_TASTE.md, docs/STRATEGY_REGISTRY.jsonl, and docs/LAB_BOOK.md (or use the inline empirical digest above if shell reads are restricted) before proposing.\n"
        f"OBJECTIVE: Build the strongest possible legitimate vanilla-BNW Civ V AI capable of consistently beating Deity under strict FoW constraints. "
        f"Track TWO separate benchmarks: (1) strongest unrestricted legitimate agent (hybrid, planning, search, evolution, RL, neural all authorized) "
        f"and (2) strongest search-free neural agent (PureCivFormer). All methodological choices are open and evidence-driven:\n"
        f"  1. Design concrete, falsifiable experiments that DISCOVER stronger strategies rather than only tuning thresholds or copying a weak teacher "
        f"     (e.g., Continuous Expert Iteration: bootstrap via BC/DAgger, portfolio of diverse specialist teachers, FoW-safe counterfactual search "
        f"     over winning & losing failure-curriculum states with independent fresh-RNG retests, hybrid strategic search, or novel RL/architectural paradigms).\n"
        f"  2. Target context-dependent decision making (WHEN to expand, fight, trade, or push science) rather than global one-size-fits-all switches.\n"
        f"  3. Propose matched-seed, power-sized controlled comparisons mapped to an explicit Hyperband Rung (Rung 0 -> Rung 1 -> Rung 2 -> Rung 3) with explicit p_success, falsification bars, and estimated $ cost. "
        f"     Apply the Retire-Config-Not-Family Rule, consult the Empirical Method-ROI Allocator, and pass the Engine Reality & Lab Meta-Audit Lens above.\n"
        f"{EVIDENCE_TAXONOMY_RULES}"
    )
    p2 = (
        f"You are Stage-1 Seat 2 ({role2}) of the CivRL Scientific Research Council — the lab's LEVEL-2 INDEPENDENT RESEARCH CRITIC.\n"
        f"LIVE CONTEXT:\n{context_summary}\n"
        f"{digest_block}"
        f"{roi_block}"
        f"{eng_block_s2}"
        f"LATEST CONSUMED BATCH DISTRIBUTION AUDIT:\n{audit_json}\n\n"
        f"Read docs/RESEARCH_TASTE.md, docs/STRATEGY_REGISTRY.jsonl, and docs/LAB_BOOK.md (or use the inline empirical digest above if shell reads are restricted) before critiquing.\n"
        f"Your primary job is to CHALLENGE THE DIRECTOR'S RESEARCH STRATEGY AND ASSUMPTIONS — NOT just inspect code bugs:\n"
        f"  1. Call out stagnant directions & sunk-cost loops immediately (e.g., 'Why are we still optimizing this governor/algorithm after consecutive flat or failed runs just because each run is cheap?'). "
        f"     Enforce the Retire-Config-Not-Family Rule (retire failing configs without dogmatically outlawing an entire family when a repaired variant like Guided ES or Pure-Critic Tight-KL AWR can rescue it).\n"
        f"  2. Challenge hidden assumptions: Is our teacher actually strong enough? Are we optimizing intermediate metrics that do not convert into unseen full-game victories? "
        f"     Are we rejecting potentially useful conditional ideas prematurely on underpowered panels (confusing 'inconclusive' with 'harmful')?\n"
        f"  3. Audit experimental validity, engine reality & calibration: verify ALL planned CIV5_FC_* env flags against the compiled v17 Truth Table above (catch silent no-ops like bad CIV5_FC_PLAN_BIAS strings or uncompiled flags), "
        f"     audit any new fitness/reward function for proxy reward-hacking or gradient masking, inspect win_modes / dows_init / cities_captured for victory-mode collapse, "
        f"     and check confounded arms, un-reseeded RNG selection bias, hidden-information leakage, dev-set reuse, multiple-testing inflation, overconfident predictions, and Hyperband Rung discipline (Rung 0 causal triage before Rung 1/2/3 spend).\n"
        f"  4. Propose AT LEAST ONE fundamentally different, higher-leverage research paradigm or competing experiment the Director has not considered, with a clean control, Hyperband Rung, p_success, and falsification bar.\n"
        f"{EVIDENCE_TAXONOMY_RULES}"
    )
    return (role1, p1), (role2, p2)


def _build_stage2_cross_exam_prompt(
    *,
    kind: str,
    my_role: str,
    peer_role: str,
    my_report: str,
    peer_report: str,
) -> str:
    return (
        f"You are Stage-2 Cross-Examiner ({my_role}) in the CivRL {kind.replace('_', ' ').title()} Council.\n"
        f"Below is your independent Stage-1 report AND the independent Stage-1 report from {peer_role}.\n"
        f"Attempt to DISPROVE weak claims, separate confirmed bugs from unverified hypotheses, identify blind spots "
        f"or confounders in the peer's report, and rank the top 3 concrete empirical tests/experiments the Cloud Director "
        f"must run to arbitrate.\n\n"
        f"=== YOUR STAGE-1 REPORT ===\n{my_report[:4500]}\n\n"
        f"=== PEER STAGE-1 REPORT ({peer_role}) ===\n{peer_report[:4500]}\n\n"
        f"{EVIDENCE_TAXONOMY_RULES}"
    )


def run_two_stage_council(
    *,
    kind: str,
    repo_dir: Path,
    runs_dir: Path,
    registry_db: Path,
    cycle_idx: int,
    context_summary: str,
    surface: Optional[str] = None,
    stage1_timeout_sec: int = 240,
    stage2_timeout_sec: int = 150,
    agent_runner: Optional[Callable[[str, str, Path, int], Tuple[bool, str, str]]] = None,
    method_roi_ledger: Optional[Mapping[str, Any]] = None,
    plateau_pivot_required: Optional[bool] = None,
) -> Dict[str, Any]:
    """Run independent Stage-1 parallel investigation + Stage-2 adversarial cross-examination and save JSON dossier."""
    if kind not in ("bug_hunting", "scientific_research"):
        raise ValueError(f"Unsupported council kind: {kind}")

    eff_surface = surface
    coverage_snapshot: Dict[str, str] = {}
    if kind == "bug_hunting" and not eff_surface:
        eff_surface, coverage_snapshot = lab_mem.pick_least_audited_surface(
            BUG_AUDIT_SURFACES, council_kind="bug_hunting", db_path=registry_db
        )
    elif not eff_surface:
        eff_surface = "next_wave_methodology_and_compute_allocation"

    latest_batch = find_latest_training_batch(runs_dir)
    batch_audit = audit_batch_distribution(latest_batch) if latest_batch else {"ok": False, "error": "no_batch_found"}
    inline_critic_digest = build_inline_research_critic_digest(repo_dir, runs_dir)
    eff_roi = dict(method_roi_ledger) if method_roi_ledger is not None else compute_method_roi_ledger(runs_dir)
    if plateau_pivot_required is None:
        eff_plateau = '"plateau_pivot_required": true' in str(context_summary or "").lower()
    else:
        eff_plateau = bool(plateau_pivot_required)
    method_roi_block = (
        format_method_roi_and_hyperband_block(eff_roi, plateau_pivot_required=eff_plateau)
        if kind == "scientific_research"
        else ""
    )

    prov1, prov2 = select_rotated_pair(cycle_idx)
    (role1, prompt1), (role2, prompt2) = _build_stage1_prompts(
        kind,
        surface=eff_surface,
        context_summary=context_summary,
        batch_audit=batch_audit,
        inline_critic_digest=inline_critic_digest,
        method_roi_block=method_roi_block,
    )
    runner = agent_runner or default_council_agent_runner

    t0 = time.time()
    # Stage 1: strictly independent parallel execution
    with ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(runner, prov1, prompt1, repo_dir, stage1_timeout_sec)
        f2 = ex.submit(runner, prov2, prompt2, repo_dir, stage1_timeout_sec)
        ok1, used1, rep1 = f1.result()
        ok2, used2, rep2 = f2.result()

    # A single report still warrants adversarial review. Never treat a failure as evidence.
    x1 = x2 = ""
    x_ok1 = x_ok2 = False
    cross1 = cross2 = None
    if ok1 or ok2:
        missing = "No report available. Critique the sole available report and flag missing evidence."
        xp1 = _build_stage2_cross_exam_prompt(
            kind=kind, my_role=role1, peer_role=role2, my_report=rep1 if ok1 else missing, peer_report=rep2 if ok2 else missing
        )
        xp2 = _build_stage2_cross_exam_prompt(
            kind=kind, my_role=role2, peer_role=role1, my_report=rep2 if ok2 else missing, peer_report=rep1 if ok1 else missing
        )
        with ThreadPoolExecutor(max_workers=2) as ex:
            fx1 = ex.submit(runner, used1, xp1, repo_dir, stage2_timeout_sec)
            fx2 = ex.submit(runner, used2, xp2, repo_dir, stage2_timeout_sec)
            x_ok1, cross1, x1 = fx1.result()
            x_ok2, cross2, x2 = fx2.result()

    out_dir = runs_dir / "council_reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time())
    report_path = out_dir / f"{ts}_{kind}.json"
    seats_ok = int(bool(ok1)) + int(bool(ok2))
    failed_providers = []
    if not ok1:
        failed_providers.append(f"seat1:{prov1}:{str(rep1)[:120]}")
    if not ok2:
        failed_providers.append(f"seat2:{prov2}:{str(rep2)[:120]}")
    if ok1 or ok2:
        if not x_ok1:
            failed_providers.append(f"seat1:stage2:{used1}:{str(x1)[:120]}")
        if not x_ok2:
            failed_providers.append(f"seat2:stage2:{used2}:{str(x2)[:120]}")
    council_health = {
        "seats_ok": seats_ok,
        "cross_exams_ok": int(x_ok1) + int(x_ok2),
        "degraded": bool(failed_providers),
        "failed_providers": failed_providers,
    }
    dossier = {
        "ts": ts,
        "kind": kind,
        "cycle_idx": int(cycle_idx),
        "surface": eff_surface,
        "coverage_before": coverage_snapshot,
        "batch_distribution_audit": batch_audit,
        "method_roi_ledger": eff_roi,
        "council_health": council_health,
        "wall_s": round(time.time() - t0, 1),
        "seats": [
            {"seat": 1, "role": role1, "requested_provider": prov1, "used_provider": used1, "stage1_ok": ok1, "stage2_ok": x_ok1, "stage2_provider": cross1},
            {"seat": 2, "role": role2, "requested_provider": prov2, "used_provider": used2, "stage1_ok": ok2, "stage2_ok": x_ok2, "stage2_provider": cross2},
        ],
        "stage1_reports": {role1: rep1, role2: rep2},
        "stage2_cross_exam": {role1: x1, role2: x2},
        "report_path": str(report_path),
    }
    write_json_atomic(report_path, dossier)

    if ok1 or ok2:
        lab_mem.record_audit_coverage(
            surface=eff_surface,
            council_kind=kind,
            providers=f"{used1},{used2}",
            report_path=str(report_path),
            summary=f"cycle={cycle_idx} ok=({ok1},{ok2}) x=({x_ok1},{x_ok2})",
            db_path=registry_db,
        )
    return dossier
