#!/usr/bin/env python3
"""Code-enforced Research Taste Compounding Engine for Civ5-Controller.

Designed unanimously by the 3-Agent Taste Council (Claude + Codex + SOTA Scout)
to replace decaying prose rules with an automatic, stdlib-only closed loop:

  1. Pre-registered predictions (`mechanism_tag`, `pred_p_pass`, `pred_delta_elo`,
     `predicted_effect`) are frozen on enqueue in `runs/candidates.jsonl`.
  2. Every terminal or gate-stage transition (`queued_rep2`, `promoted`, `rejected`)
     automatically calls `record_outcome()` into `runs/taste_outcomes.jsonl`
     (deduplicated by `(candidate_id, stage, seed_panel)`, ignoring stale requeues
     and infra errors).
  3. Computes empirical per-mechanism scorecards (`n`, `passes`, smoothed rate
     `(passes+1)/(n+2)`, UCB score, mean ΔElo/Δwins), Brier calibration &
     Brier Skill Score (`BSS`), and Top-3 biggest prediction surprises.
  4. Automatically writes a `DEAD_END` row into `experiments/hypotheses.jsonl`
     when a `mechanism_tag` records 0 passes across >= `auto_dead_end_min_n` (3)
     completed virgin gates — mechanically enforced by `fc_lab_coord.enqueue_candidate`.
  5. Ranks queued promotion candidates (`queued_rep2` first, then UCB-ranked
     `queued_virgin`) and builds a compact `format_taste_digest()` injected into
     BOTH ordinary watchdog dispatches AND 3-model (Claude+Codex+Gemini) critiques.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

DEFAULT_OUTCOMES_PATH = Path("/home/guido/civ/runs/taste_outcomes.jsonl")
DEFAULT_HYPOTHESES_PATH = Path("/home/guido/civ/experiments/hypotheses.jsonl")
DEFAULT_LEDGER_PATH = Path("/home/guido/civ/runs/lab_velocity_ledger.jsonl")
AUTO_DEAD_END_MIN_N = 3
AUTO_DEAD_END_PARADIGM_MIN_N = 5

CANONICAL_PARADIGM_FAMILIES: Tuple[str, ...] = (
    "online_moving_prev",
    "online_dual_anchor",
    "offline_smdp_vgs",
    "reward_shaping",
    "model_merge",
    "engine_tactical_fix",
    "architecture_rep",
    "curriculum_bank",
)

_CANONICAL_PARADIGM_SET = frozenset(CANONICAL_PARADIGM_FAMILIES)

_LEGACY_FAMILY_MAP: Dict[str, str] = {
    "online_moving_anchor": "online_moving_prev",
    "dual_anchor_online_rl": "online_dual_anchor",
    "offline_1step_frozen_ref": "offline_smdp_vgs",
    "offline_moving_anchor": "offline_smdp_vgs",
    "weight_merge_soup": "model_merge",
    "backwards_curriculum": "curriculum_bank",
    "engine_interface_change": "engine_tactical_fix",
    "other_experiment": "offline_smdp_vgs",
}

_EXPLICIT_GATE_TYPES = {"virgin_gate", "replication_gate"}
_NON_GATE_TYPES = {"fast_screen", "screen", "gpu_triage", "diagnostic", "harvest", "ablation", "causal_cf"}


def normalize_paradigm_family(
    raw_family: str = "",
    *,
    mechanism_tag: str = "",
    anchor_mode: str = "",
    candidate_id: str = "",
) -> str:
    """Deterministically map any explicit family, legacy family, or free-text mechanism_tag
    onto the fixed enum of <=8 canonical coarse families (`CANONICAL_PARADIGM_FAMILIES`).

    Returns `""` only when all inputs carry no usable signal.
    """
    raw = str(raw_family or "").strip().lower()
    if raw in _CANONICAL_PARADIGM_SET:
        return raw
    if raw in _LEGACY_FAMILY_MAP:
        return _LEGACY_FAMILY_MAP[raw]

    mech = str(mechanism_tag or "").strip().lower()
    anchor = str(anchor_mode or "").strip().lower()
    cand = str(candidate_id or "").strip().lower()
    text = f"{raw} {mech} {cand}".strip()

    if "dual_anchor" in anchor or "dual_anchor" in text or ("online" in text and "dual" in text):
        return "online_dual_anchor"
    if (
        "online" in anchor
        or "online_rl" in text
        or "online_ppo" in text
        or "online_moving" in text
        or "ties70_online" in text
        or "movingprev" in text and "online" in text
    ):
        return "online_moving_prev"
    if any(tok in text for tok in ("soup", "ties", "tsvm", "merge", "task_arith")):
        return "model_merge"
    if any(
        tok in text
        for tok in (
            "envfix",
            "rebaseline",
            "measurement_integrity",
            "interface_change",
            "engine_fix",
            "tactical_fix",
            "v25_env",
            "v22_pgo",
            "engine_tactical",
        )
    ):
        return "engine_tactical_fix"
    if any(
        tok in text
        for tok in (
            "backwards",
            "curriculum",
            "space_bank",
            "safespace",
            "landexp",
            "deity_opening",
            "stage_e",
            "stage_m",
            "stage_o",
        )
    ):
        return "curriculum_bank"
    if any(tok in text for tok in ("32plan", "plan08", "hl_gauss", "value_head", "arch_", "architecture", "multipos")):
        return "architecture_rep"
    if any(tok in text for tok in ("reward", "shaping", "solvency", "rationalism", "suicide")) and not any(
        tok in text for tok in ("smdp", "vgs", "cfdpo", "cispo", "movprev", "moving_prev", "sub12lock")
    ):
        return "reward_shaping"
    if (
        "frozen_ref" in anchor
        or "moving_prev" in anchor
        or anchor == "arm_d"
        or any(
            tok in text
            for tok in (
                "smdp",
                "vgs",
                "cfdpo",
                "cispo",
                "movprev",
                "moving_prev",
                "escape_armd_basin",
                "monotone_v4",
                "warp",
                "armd_direct",
                "armd_v2",
                "frozen_ref",
                "tightkl",
                "sub12lock",
                "cleanbank",
                "offline",
                "ppo",
                "wave4",
                "wave5",
                "track",
                "pilot",
                "c12_",
            )
        )
    ):
        return "offline_smdp_vgs"
    if text and text != "untagged":
        return "offline_smdp_vgs"
    return ""


def infer_paradigm_family(
    mechanism_tag: str = "",
    *,
    anchor_mode: str = "",
    candidate_id: str = "",
    raw_family: str = "",
) -> str:
    """Infer a canonical coarse `paradigm_family` from `CANONICAL_PARADIGM_FAMILIES`."""
    return normalize_paradigm_family(
        raw_family,
        mechanism_tag=mechanism_tag,
        anchor_mode=anchor_mode,
        candidate_id=candidate_id,
    )


def default_pred_p_pass_prior(
    outcomes_path: Optional[Path] = None,
    *,
    n_outcomes: Optional[int] = None,
    n_passes: Optional[int] = None,
) -> float:
    """Anchor default `pred_p_pass` prior to empirical base rate (`<= 0.10` when passes == 0).

    Prevents overconfident `0.25` / `0.55` defaults when empirical virgin pass rate is 0%.
    """
    if n_outcomes is None or n_passes is None:
        rows = load_dedup_outcomes(outcomes_path) if (outcomes_path is not None and outcomes_path.exists()) else []
        n_outcomes = len(rows)
        n_passes = sum(int(r.get("passed", 0) or 0) for r in rows)
    n = max(0, int(n_outcomes))
    p = max(0, int(n_passes))
    if n == 0:
        return 0.10
    if p == 0:
        # Shrink smoothly from 0.10 down toward 0.02 as 0/n grows — strictly <= 0.10!
        return round(min(0.10, max(0.02, 1.0 / (n + 10.0))), 4)
    return round(min(0.90, max(0.05, (p + 0.5) / (n + 5.0))), 4)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out: List[Dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                out.append(obj)
        except json.JSONDecodeError:
            continue
    return out


def _append_jsonl(path: Path, rec: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


def _infer_stage_and_passed(prev_state: str, new_state: str, gate_metrics: Optional[Dict[str, Any]]) -> Optional[Tuple[str, int]]:
    """Map a candidate state transition into `(stage, passed_0_or_1)`, or None if non-verdict."""
    gm = gate_metrics or {}
    if bool(gm.get("infra_error")) or bool(gm.get("stale_requeue")):
        return None
    if new_state == "queued_rep2":
        return ("virgin", 1)
    if new_state == "promoted":
        stage = "rep2" if prev_state in ("running_rep2", "queued_rep2") else "virgin"
        return (stage, 1)
    if new_state == "rejected":
        stage = "rep2" if prev_state in ("running_rep2", "queued_rep2") else "virgin"
        return (stage, 0)
    return None


def load_dedup_outcomes(outcomes_path: Path) -> List[Dict[str, Any]]:
    """Load outcomes deduplicated by `(candidate_id, stage, seed_panel)` (first-write wins)."""
    seen: set[Tuple[str, str, str]] = set()
    out: List[Dict[str, Any]] = []
    for rec in _read_jsonl(outcomes_path):
        if bool(rec.get("infra_error")):
            continue
        key = (
            str(rec.get("candidate_id", "")),
            str(rec.get("stage", "")),
            str(rec.get("seed_panel", "")),
        )
        if not key[0] or key in seen:
            continue
        seen.add(key)
        out.append(rec)
    return out


def record_outcome(
    outcomes_path: Path,
    hypotheses_path: Optional[Path],
    *,
    candidate_rec: Dict[str, Any],
    prev_state: str,
    new_state: str,
    gate_metrics: Optional[Dict[str, Any]] = None,
    paradigm_family: str = "",
    auto_dead_end_min_n: int = AUTO_DEAD_END_MIN_N,
    auto_dead_end_paradigm_min_n: int = AUTO_DEAD_END_PARADIGM_MIN_N,
    now_ts: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Automatically log a deduplicated gate verdict and promote 0/3 mechanisms or 0/5 paradigm families to DEAD_END."""
    verdict = _infer_stage_and_passed(prev_state, new_state, gate_metrics)
    if verdict is None:
        return None

    stage, passed = verdict
    now_ts = time.time() if now_ts is None else now_ts
    cid = str(candidate_rec.get("candidate_id", "")).strip()
    panel = str(candidate_rec.get("seed_panel", "")).strip()
    if not cid:
        return None

    existing = load_dedup_outcomes(outcomes_path)
    key = (cid, stage, panel)
    for r in existing:
        if (str(r.get("candidate_id", "")), str(r.get("stage", "")), str(r.get("seed_panel", ""))) == key:
            return None  # Idempotent: never double-count restarts or retries

    gm = gate_metrics or {}
    mech = str(candidate_rec.get("mechanism_tag", "") or "untagged").strip()
    anchor_mode = str(gm.get("anchor_mode", candidate_rec.get("anchor_mode", "")) or "").strip()
    raw_pfam = str(paradigm_family or candidate_rec.get("paradigm_family", "") or "").strip()
    pfam = normalize_paradigm_family(
        raw_pfam,
        mechanism_tag=mech,
        anchor_mode=anchor_mode,
        candidate_id=cid,
    )

    raw_val_kl = gm.get(
        "val_mean_sub_kl",
        gm.get("mean_sub_kl", candidate_rec.get("val_mean_sub_kl")),
    )
    try:
        val_kl_f = float(raw_val_kl) if raw_val_kl is not None else None
    except (TypeError, ValueError):
        val_kl_f = None

    emp_prior = default_pred_p_pass_prior(
        n_outcomes=len(existing),
        n_passes=sum(int(r.get("passed", 0) or 0) for r in existing),
    )
    pred_p = candidate_rec.get("pred_p_pass")
    try:
        pred_p_f = max(0.0, min(1.0, float(pred_p))) if pred_p is not None else emp_prior
    except (TypeError, ValueError):
        pred_p_f = emp_prior

    pred_elo = candidate_rec.get("pred_delta_elo")
    try:
        pred_elo_f = float(pred_elo) if pred_elo is not None else None
    except (TypeError, ValueError):
        pred_elo_f = None

    actual_elo = gm.get("delta_elo", gm.get("elo_delta"))
    try:
        actual_elo_f = float(actual_elo) if actual_elo is not None else None
    except (TypeError, ValueError):
        actual_elo_f = None

    actual_net_wins = gm.get("net_wins", gm.get("net_additional_wins"))
    try:
        actual_net_wins_f = float(actual_net_wins) if actual_net_wins is not None else None
    except (TypeError, ValueError):
        actual_net_wins_f = None

    brier = (pred_p_f - float(passed)) ** 2
    surprise = abs(pred_p_f - float(passed))

    rec = {
        "ts": now_ts,
        "candidate_id": cid,
        "mechanism_tag": mech,
        "paradigm_family": pfam,
        "anchor_mode": anchor_mode,
        "val_mean_sub_kl": val_kl_f,
        "engine_sha256": str(candidate_rec.get("engine_sha256", "")),
        "baseline_id": str(candidate_rec.get("baseline_id", "")),
        "seed_panel": panel,
        "stage": stage,
        "passed": int(passed),
        "pred_p_pass": round(pred_p_f, 4),
        "pred_delta_elo": pred_elo_f,
        "predicted_effect": str(candidate_rec.get("predicted_effect", "")),
        "actual_delta_elo": actual_elo_f,
        "actual_net_wins": actual_net_wins_f,
        "failed_criterion": str(gm.get("failed_criterion", candidate_rec.get("note", ""))),
        "elapsed_sec": float(gm.get("elapsed_sec", 0.0) or 0.0),
        "brier": round(brier, 4),
        "surprise": round(surprise, 4),
    }
    _append_jsonl(outcomes_path, rec)

    # Auto-DEAD_END rules:
    #   (1) mechanism_tag with 0 passes across >= auto_dead_end_min_n (3) virgin gates.
    #   (2) paradigm_family with 0 passes across >= auto_dead_end_paradigm_min_n (5) virgin gates
    #       so per-wave mechanism_tag renaming cannot evade auto-retirement.
    if hypotheses_path is not None and stage == "virgin" and passed == 0:
        all_rows = existing + [rec]
        existing_hyps: Optional[List[Dict[str, Any]]] = None

        if mech != "untagged":
            mech_virgin = [r for r in all_rows if r.get("mechanism_tag") == mech and r.get("stage") == "virgin"]
            if len(mech_virgin) >= auto_dead_end_min_n and sum(int(r.get("passed", 0)) for r in mech_virgin) == 0:
                existing_hyps = _read_jsonl(hypotheses_path)
                already_dead = any(
                    h.get("verdict") == "DEAD_END" and h.get("mechanism_tag") == mech
                    for h in existing_hyps
                )
                if not already_dead:
                    cands = [str(r.get("candidate_id")) for r in mech_virgin[-5:]]
                    dead_row = {
                        "id": f"auto_dead_{mech}_{int(now_ts)}",
                        "kind": "DEAD_END",
                        "mechanism_tag": mech,
                        "verdict": "DEAD_END",
                        "summary": (
                            f"Auto-retired after 0/{len(mech_virgin)} virgin gate passes "
                            f"(candidates={cands}). Requires a genuine structural change to retry."
                        ),
                        "evidence": f"{outcomes_path.name} ({len(mech_virgin)} virgin failures)",
                        "retry_requires": "Cite concrete structural/data/engine change via --override-reason",
                    }
                    _append_jsonl(hypotheses_path, dead_row)
                    existing_hyps.append(dead_row)

        if pfam:
            pfam_virgin = [
                r for r in all_rows
                if str(r.get("paradigm_family", "")).strip() == pfam and r.get("stage") == "virgin"
            ]
            if len(pfam_virgin) >= auto_dead_end_paradigm_min_n and sum(int(r.get("passed", 0)) for r in pfam_virgin) == 0:
                if existing_hyps is None:
                    existing_hyps = _read_jsonl(hypotheses_path)
                already_dead_pfam = any(
                    h.get("verdict") == "DEAD_END" and str(h.get("paradigm_family", "")).strip() == pfam
                    for h in existing_hyps
                )
                if not already_dead_pfam:
                    cands = [str(r.get("candidate_id")) for r in pfam_virgin[-5:]]
                    mechs = sorted({str(r.get("mechanism_tag", "")) for r in pfam_virgin if r.get("mechanism_tag")})
                    dead_pfam_row = {
                        "id": f"auto_dead_family_{pfam}_{int(now_ts)}",
                        "kind": "DEAD_END",
                        "mechanism_tag": f"paradigm_family:{pfam}",
                        "paradigm_family": pfam,
                        "verdict": "DEAD_END",
                        "summary": (
                            f"Auto-retired paradigm_family={pfam!r} after 0/{len(pfam_virgin)} virgin gate passes "
                            f"(mechanisms={mechs}, candidates={cands}). Per-wave tag renaming cannot evade auto-retirement."
                        ),
                        "evidence": f"{outcomes_path.name} ({len(pfam_virgin)} virgin failures in paradigm_family={pfam})",
                        "retry_requires": "Switch paradigm family or cite concrete structural shift via --override-reason",
                    }
                    _append_jsonl(hypotheses_path, dead_pfam_row)
    return rec


record_taste_outcome = record_outcome


def _aggregate_group_stats(grouped: Dict[str, List[Dict[str, Any]]], n_total: int) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for key, mrows in sorted(grouped.items()):
        m_n = len(mrows)
        m_pass = sum(int(r.get("passed", 0)) for r in mrows)
        smoothed = (m_pass + 1.0) / (m_n + 2.0)
        ucb = smoothed + 0.35 * math.sqrt(math.log(n_total + 2.0) / (m_n + 1.0))
        elos = [float(r["actual_delta_elo"]) for r in mrows if r.get("actual_delta_elo") is not None]
        wins = [float(r["actual_net_wins"]) for r in mrows if r.get("actual_net_wins") is not None]
        gate_hrs = sum(float(r.get("elapsed_sec", 0.0) or 0.0) for r in mrows) / 3600.0
        out[key] = {
            "n": m_n,
            "passes": m_pass,
            "smoothed_rate": round(smoothed, 4),
            "ucb_score": round(ucb, 4),
            "mean_delta_elo": round(sum(elos) / len(elos), 1) if elos else None,
            "mean_net_wins": round(sum(wins) / len(wins), 2) if wins else None,
            "gate_hours": round(gate_hrs, 3),
        }
    return out


def compute_taste_stats(outcomes_path: Path) -> Dict[str, Any]:
    """Compute empirical per-mechanism and per-paradigm-family scorecard, Brier Skill Score, and top surprises."""
    rows = load_dedup_outcomes(outcomes_path)
    if not rows:
        return {
            "n_outcomes": 0,
            "base_pass_rate": 0.0,
            "mean_brier": None,
            "brier_skill_score": None,
            "mean_calibration_err": None,
            "mechanisms": {},
            "paradigm_families": {},
            "top_surprises": [],
        }

    n_total = len(rows)
    ys = [float(r.get("passed", 0)) for r in rows]
    emp_prior = default_pred_p_pass_prior(n_outcomes=n_total, n_passes=int(sum(ys)))
    ps = [float(r.get("pred_p_pass", emp_prior)) for r in rows]
    base_rate = sum(ys) / n_total
    mean_brier = sum((p - y) ** 2 for p, y in zip(ps, ys)) / n_total
    ref_brier = base_rate * (1.0 - base_rate)
    bss = round(1.0 - (mean_brier / ref_brier), 4) if ref_brier > 1e-9 else None
    mean_cal_err = round(sum(p - y for p, y in zip(ps, ys)) / n_total, 4)

    by_mech: Dict[str, List[Dict[str, Any]]] = {}
    by_pfam: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        mech = str(r.get("mechanism_tag") or "untagged")
        by_mech.setdefault(mech, []).append(r)
        pfam = normalize_paradigm_family(
            str(r.get("paradigm_family", "") or ""),
            mechanism_tag=mech,
            anchor_mode=str(r.get("anchor_mode", "") or ""),
            candidate_id=str(r.get("candidate_id", "") or ""),
        )
        if pfam:
            by_pfam.setdefault(pfam, []).append(r)

    mechanisms = _aggregate_group_stats(by_mech, n_total)
    paradigm_families = _aggregate_group_stats(by_pfam, n_total)

    surprises = sorted(rows, key=lambda r: float(r.get("surprise", 0.0)), reverse=True)[:3]
    top_surprises = [
        {
            "candidate_id": r.get("candidate_id"),
            "mechanism_tag": r.get("mechanism_tag"),
            "paradigm_family": r.get("paradigm_family", ""),
            "stage": r.get("stage"),
            "pred_p_pass": r.get("pred_p_pass"),
            "passed": r.get("passed"),
            "surprise": r.get("surprise"),
            "note": str(r.get("failed_criterion", ""))[:80],
        }
        for r in surprises
    ]

    return {
        "n_outcomes": n_total,
        "base_pass_rate": round(base_rate, 4),
        "mean_brier": round(mean_brier, 4),
        "brier_skill_score": bss,
        "mean_calibration_err": mean_cal_err,
        "mechanisms": mechanisms,
        "paradigm_families": paradigm_families,
        "top_surprises": top_surprises,
    }


def rank_queued_candidates(
    queued: Sequence[Dict[str, Any]],
    outcomes_path: Path,
) -> List[Dict[str, Any]]:
    """Order queued promotion candidates: rep2 first, then UCB-ranked virgin mechanisms.

    Untried mechanisms receive the maximum UCB exploration bonus so every ~4th-5th
    slot explores fresh ideas while working mechanisms get priority on freed VMs.
    """
    if not queued:
        return []
    stats = compute_taste_stats(outcomes_path)
    mechs = stats["mechanisms"]
    n_total = max(1, int(stats["n_outcomes"]))
    untried_ucb = 0.5 + 0.35 * math.sqrt(math.log(n_total + 2.0))

    emp_prior = default_pred_p_pass_prior(
        n_outcomes=int(stats["n_outcomes"]),
        n_passes=int(round(float(stats["base_pass_rate"]) * int(stats["n_outcomes"]))),
    )

    def _sort_key(rec: Dict[str, Any]) -> Tuple[int, float, float]:
        is_rep2 = 0 if rec.get("state") == "queued_rep2" else 1
        mech = str(rec.get("mechanism_tag") or "untagged")
        if mech in mechs:
            score = float(mechs[mech]["ucb_score"])
        else:
            # Blend untried exploration bonus slightly with pre-registered pred_p_pass
            try:
                raw_p = rec.get("pred_p_pass")
                p = max(0.0, min(1.0, float(raw_p))) if raw_p is not None else emp_prior
            except (TypeError, ValueError):
                p = emp_prior
            score = untried_ucb + 0.05 * p
        return (is_rep2, -score, float(rec.get("updated_ts", 0.0)))

    return sorted(queued, key=_sort_key)


def format_taste_digest(
    outcomes_path: Path,
    hypotheses_path: Optional[Path] = None,
    max_mechs: int = 5,
    stats: Optional[Dict[str, Any]] = None,
) -> str:
    """Compact one-line empirical taste scorecard + surprises + dead ends for dispatches & councils."""
    stats = compute_taste_stats(outcomes_path) if stats is None else stats
    parts: List[str] = []
    if stats["n_outcomes"] > 0:
        bss = stats["brier_skill_score"]
        bss_str = f"{bss:+.2f}" if bss is not None else "n/a"
        parts.append(
            f"TASTE(n={stats['n_outcomes']}, pass={stats['base_pass_rate']*100:.0f}%, "
            f"Brier={stats['mean_brier']:.2f}, BSS={bss_str}, cal_err={stats['mean_calibration_err']:+.2f})"
        )
        ranked_mechs = sorted(
            stats["mechanisms"].items(),
            key=lambda kv: (-kv[1]["smoothed_rate"], -kv[1]["n"]),
        )[:max_mechs]
        mech_str = ", ".join(
            f"{m}:{v['passes']}/{v['n']}(ucb={v['ucb_score']:.2f})" for m, v in ranked_mechs
        )
        if mech_str:
            parts.append(f"MECHS[{mech_str}]")
        if stats["top_surprises"]:
            s_str = "; ".join(
                f"{s['candidate_id']}({s['mechanism_tag']},pred={s['pred_p_pass']:.2f}->y={s['passed']})"
                for s in stats["top_surprises"][:2]
            )
            parts.append(f"SURPRISES[{s_str}]")

    if hypotheses_path is not None and hypotheses_path.exists():
        hyps = _read_jsonl(hypotheses_path)
        dead_tags = [str(h.get("mechanism_tag")) for h in hyps if h.get("verdict") == "DEAD_END"][-6:]
        if dead_tags:
            parts.append(f"DEAD_ENDS[{','.join(dead_tags)}]")
    return " | ".join(parts)


def write_taste_scorecard_md(
    outcomes_path: Path,
    hypotheses_path: Optional[Path],
    out_md_path: Path,
    stats: Optional[Dict[str, Any]] = None,
) -> Path:
    """Render a compact (<20-line) stateless Taste Scorecard markdown file for agents & councils."""
    stats = compute_taste_stats(outcomes_path) if stats is None else stats
    bss = stats["brier_skill_score"]
    bss_s = f"{bss:+.3f}" if bss is not None else "n/a"
    brier_s = f"{stats['mean_brier']:.3f}" if stats["mean_brier"] is not None else "n/a"
    cal_s = f"{stats['mean_calibration_err']:+.3f}" if stats["mean_calibration_err"] is not None else "n/a"
    emp_prior = default_pred_p_pass_prior(
        n_outcomes=int(stats["n_outcomes"]),
        n_passes=int(round(float(stats["base_pass_rate"]) * int(stats["n_outcomes"]))),
    )
    lines = [
        "# Live Research Taste Scorecard (Auto-Generated)",
        f"- Outcomes: `{stats['n_outcomes']}` | Pass rate: `{stats['base_pass_rate']*100:.1f}%` | Default prior: `{emp_prior:.3f}` | Brier: `{brier_s}` | **Brier Skill Score: `{bss_s}`** | Cal err (`pred-y`): `{cal_s}`",
        "",
        "## Paradigm Families (Canonical <=8 Enum)",
        "| Paradigm Family | Passes / N | Smoothed Rate | UCB Score | Mean ΔElo | Mean Net Wins | Gate Hrs |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    ranked_pfams = sorted(
        stats.get("paradigm_families", {}).items(),
        key=lambda kv: (-kv[1]["n"], -kv[1]["ucb_score"], kv[0]),
    )
    if ranked_pfams:
        for pf, v in ranked_pfams:
            elo_s = f"{v['mean_delta_elo']:+.1f}" if v["mean_delta_elo"] is not None else "-"
            win_s = f"{v['mean_net_wins']:+.2f}" if v["mean_net_wins"] is not None else "-"
            lines.append(f"| `{pf}` | {v['passes']}/{v['n']} | {v['smoothed_rate']:.2f} | {v['ucb_score']:.2f} | {elo_s} | {win_s} | {v['gate_hours']:.2f} |")
    else:
        lines.append("| _(none yet)_ | 0/0 | - | - | - | - | 0.00 |")

    lines.extend([
        "",
        "## Top Mechanism Tags",
        "| Mechanism Tag | Passes / N | Smoothed Rate | UCB Score | Mean ΔElo | Mean Net Wins | Gate Hrs |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    ranked = sorted(stats["mechanisms"].items(), key=lambda kv: (-kv[1]["ucb_score"], -kv[1]["n"]))[:8]
    for m, v in ranked:
        elo_s = f"{v['mean_delta_elo']:+.1f}" if v["mean_delta_elo"] is not None else "-"
        win_s = f"{v['mean_net_wins']:+.2f}" if v["mean_net_wins"] is not None else "-"
        lines.append(f"| `{m}` | {v['passes']}/{v['n']} | {v['smoothed_rate']:.2f} | {v['ucb_score']:.2f} | {elo_s} | {win_s} | {v['gate_hours']:.2f} |")
    if stats["top_surprises"]:
        lines.append("")
        lines.append("**Top Surprises (`|pred - actual|`):** " + " ; ".join(
            f"`{s['candidate_id']}` ({s['mechanism_tag']}, pred={s['pred_p_pass']:.2f}→y={s['passed']})"
            for s in stats["top_surprises"][:3]
        ))
    if hypotheses_path is not None and hypotheses_path.exists():
        dead = [str(h.get("mechanism_tag")) for h in _read_jsonl(hypotheses_path) if h.get("verdict") == "DEAD_END"]
        if dead:
            lines.append(f"**Blocked Dead Ends ({len(dead)}):** " + ", ".join(f"`{t}`" for t in dead[-8:]))
    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(out_md_path.parent),
            prefix=f".{out_md_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_name = fh.name
            fh.write("\n".join(lines) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, str(out_md_path))
    except Exception:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise
    return out_md_path


def _classify_ledger_gate_row(rec: Dict[str, Any]) -> str:
    kind = str(rec.get("record_type", rec.get("kind", ""))).strip().lower()
    if kind in _EXPLICIT_GATE_TYPES:
        return kind
    if kind in _NON_GATE_TYPES:
        return kind
    wid = str(rec.get("wave_id", "")).strip().lower()
    panel = str(rec.get("panel_id", "")).strip().lower()
    if bool(rec.get("is_fast_screen")) or wid.startswith(("fs", "s0", "fast_", "screen_")):
        return "fast_screen"
    if "triage" in wid or "ablation" in wid:
        return "gpu_triage"
    if panel.startswith("virgin_") or wid.startswith(("virgin_gate_", "phasec12_", "wave3_", "wave4_", "wave5_")):
        return "virgin_gate"
    return "diagnostic"


def _panel_tokens(panel_str: str) -> str:
    digits = "".join(ch if ch.isdigit() else " " for ch in str(panel_str or "")).split()
    seeds = [d for d in digits if len(d) >= 5]
    if seeds:
        return "_".join(seeds[:2])
    return "_".join(digits[:2]) if digits else str(panel_str or "").strip().lower()


def _gate_matches_outcome(gate: Dict[str, Any], outcome: Dict[str, Any]) -> bool:
    g_cand = str(gate.get("candidate", "") or "").strip().lower()
    o_cand = str(outcome.get("candidate_id", "") or "").strip().lower()
    if not g_cand or not o_cand:
        return False
    cand_match = (g_cand == o_cand) or (g_cand in o_cand) or (o_cand in g_cand)
    if not cand_match:
        return False
    g_panel = _panel_tokens(str(gate.get("panel_id", gate.get("seed_panel", "")) or ""))
    o_panel = _panel_tokens(str(outcome.get("seed_panel", "") or ""))
    if g_panel and o_panel:
        return g_panel == o_panel
    return True


def reconcile_ledger_and_taste(
    ledger_path: Path,
    outcomes_path: Path,
) -> Dict[str, Any]:
    """Read-only reconciliation between ledger virgin/replication gates and `taste_outcomes.jsonl`.

    Never mutates any file on disk; reports pre-`fc_taste` unmatched gates, inferred paradigm
    families, and missing telemetry fields (`val_mean_sub_kl`, `anchor_mode`, `paradigm_family`,
    `eval_waste_frac`).
    """
    dedup_gates: Dict[Tuple[str, str], Dict[str, Any]] = {}
    gate_order: List[Tuple[str, str]] = []
    for rec in _read_jsonl(ledger_path):
        cls = _classify_ledger_gate_row(rec)
        if cls in _EXPLICIT_GATE_TYPES:
            key = (str(rec.get("candidate", "")), str(rec.get("wave_id", "")))
            if key not in dedup_gates:
                gate_order.append(key)
            dedup_gates[key] = rec

    virgin_gates = [dedup_gates[k] for k in gate_order]
    outcomes = load_dedup_outcomes(outcomes_path)

    matched_gates: List[Dict[str, Any]] = []
    unmatched_gates: List[Dict[str, Any]] = []
    used_outcome_indices: set[int] = set()
    pfam_counts: Dict[str, int] = {}
    missing_telemetry = {
        "val_mean_sub_kl": 0,
        "anchor_mode": 0,
        "paradigm_family": 0,
        "eval_waste_frac": 0,
    }

    for g in virgin_gates:
        explicit_pfam = str(g.get("paradigm_family", "") or "").strip()
        explicit_anchor = str(g.get("anchor_mode", "") or "").strip()
        vkl = g.get("val_mean_sub_kl", g.get("mean_sub_kl"))
        wfrac = g.get("eval_waste_frac", g.get("overhead_frac"))
        if wfrac is None and isinstance(g.get("fleet_overhead"), dict):
            wfrac = g["fleet_overhead"].get("waste_frac")

        if vkl is None:
            missing_telemetry["val_mean_sub_kl"] += 1
        if not explicit_anchor:
            missing_telemetry["anchor_mode"] += 1
        if not explicit_pfam:
            missing_telemetry["paradigm_family"] += 1
        if wfrac is None:
            missing_telemetry["eval_waste_frac"] += 1

        inferred_pfam = normalize_paradigm_family(
            explicit_pfam,
            mechanism_tag=str(g.get("mechanism_tag", "") or ""),
            anchor_mode=explicit_anchor,
            candidate_id=str(g.get("candidate", "") or g.get("wave_id", "") or ""),
        )
        pfam_key = inferred_pfam or "unclassified"
        pfam_counts[pfam_key] = pfam_counts.get(pfam_key, 0) + 1

        # Strict 1-to-1 matching: each taste outcome can satisfy at most ONE ledger gate
        matched_out = None
        for o_idx, o in enumerate(outcomes):
            if o_idx in used_outcome_indices:
                continue
            if _gate_matches_outcome(g, o):
                matched_out = o
                used_outcome_indices.add(o_idx)
                break
        summary = {
            "wave_id": str(g.get("wave_id", "")),
            "candidate": str(g.get("candidate", "")),
            "panel_id": str(g.get("panel_id", g.get("seed_panel", ""))),
            "promoted": bool(g.get("confirmed_improvement") or g.get("promoted")),
            "paradigm_family": explicit_pfam,
            "inferred_paradigm_family": inferred_pfam,
            "anchor_mode": explicit_anchor,
            "val_mean_sub_kl": vkl,
            "eval_waste_frac": wfrac,
        }
        if matched_out is not None:
            summary["matched_outcome_id"] = str(matched_out.get("candidate_id", ""))
            matched_gates.append(summary)
        else:
            unmatched_gates.append(summary)

    return {
        "ledger_virgin_gates": len(virgin_gates),
        "taste_outcomes": len(outcomes),
        "reconciliation_gap": len(virgin_gates) - len(outcomes),
        "matched_count": len(matched_gates),
        "unmatched_count": len(unmatched_gates),
        "paradigm_family_counts": dict(sorted(pfam_counts.items())),
        "missing_telemetry_counts": missing_telemetry,
        "unmatched_gates": unmatched_gates,
    }


def format_reconcile_report(report: Dict[str, Any]) -> str:
    """Render a compact read-only reconciliation summary for CLI / operators."""
    lines = [
        f"Ledger virgin/rep gates: {report['ledger_virgin_gates']} | "
        f"Taste outcomes: {report['taste_outcomes']} | "
        f"Gap: {report['reconciliation_gap']:+d} "
        f"(matched={report['matched_count']}, unmatched={report['unmatched_count']})",
        f"Inferred paradigm families: {report['paradigm_family_counts']}",
        f"Missing telemetry on ledger gates: {report['missing_telemetry_counts']}",
    ]
    if report["unmatched_gates"]:
        lines.append("Unmatched (pre-fc_taste) ledger gates:")
        for g in report["unmatched_gates"]:
            lines.append(
                f"  - {g['wave_id']} | cand={g['candidate']} | panel={g['panel_id']} | "
                f"pfam={g['inferred_paradigm_family'] or 'unclassified'} | promoted={g['promoted']}"
            )
    return "\n".join(lines)


def backfill_missing_virgin_outcomes(
    ledger_path: Path,
    outcomes_path: Path,
    *,
    queue_path: Optional[Path] = None,
    hypotheses_path: Optional[Path] = None,
    scorecard_md_path: Optional[Path] = None,
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    """One-time / idempotent backfill closing any missing virgin/rep2 ledger gates in `taste_outcomes.jsonl`.

    Uses the empirical base-rate prior (`<= 0.10` when passes==0) and strictly maps every
    `paradigm_family` onto `CANONICAL_PARADIGM_FAMILIES`.
    """
    now_ts = time.time() if now_ts is None else float(now_ts)
    cand_meta: Dict[str, Dict[str, Any]] = {}
    if queue_path is not None and queue_path.exists():
        for rec in _read_jsonl(queue_path):
            cid = str(rec.get("candidate_id", "") or "").strip()
            if cid:
                cand_meta[cid] = rec

    # Index full raw ledger rows for unmatched gates so we can recover net_wins / wall_s / ts
    dedup_gates: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for rec in _read_jsonl(ledger_path):
        cls = _classify_ledger_gate_row(rec)
        if cls in _EXPLICIT_GATE_TYPES:
            key = (str(rec.get("candidate", "")), str(rec.get("wave_id", "")))
            dedup_gates[key] = rec

    before = reconcile_ledger_and_taste(ledger_path, outcomes_path)
    existing = load_dedup_outcomes(outcomes_path)
    emp_prior = default_pred_p_pass_prior(
        n_outcomes=len(existing),
        n_passes=sum(int(r.get("passed", 0) or 0) for r in existing),
    )

    added: List[Dict[str, Any]] = []
    for ug in before["unmatched_gates"]:
        cand = str(ug.get("candidate", "") or "").strip()
        wid = str(ug.get("wave_id", "") or "").strip()
        if not cand:
            continue
        raw_g = dedup_gates.get((cand, wid), {})
        cm = cand_meta.get(cand, {})
        panel = str(ug.get("panel_id", "") or raw_g.get("panel_id") or raw_g.get("seed_panel") or wid).strip()
        cls = _classify_ledger_gate_row(raw_g)
        stage = "rep2" if (cls == "replication_gate" or "rep2" in wid.lower() or "rep2" in panel.lower()) else "virgin"
        passed = 1 if bool(ug.get("promoted")) else 0
        mech = str(raw_g.get("mechanism_tag") or cm.get("mechanism_tag") or cand).strip()
        anchor_mode = str(raw_g.get("anchor_mode") or cm.get("anchor_mode") or "").strip()
        pfam = normalize_paradigm_family(
            str(raw_g.get("paradigm_family") or cm.get("paradigm_family") or ""),
            mechanism_tag=mech,
            anchor_mode=anchor_mode,
            candidate_id=cand,
        )
        vkl = raw_g.get("val_mean_sub_kl", raw_g.get("mean_sub_kl", cm.get("val_mean_sub_kl")))
        try:
            vkl_f = float(vkl) if vkl is not None else None
        except (TypeError, ValueError):
            vkl_f = None
        net_w = raw_g.get("net_wins", raw_g.get("net_additional_wins"))
        if net_w is None and isinstance(raw_g.get("counts"), dict):
            c_d = raw_g["counts"]
            if "official_wins_gained" in c_d and "official_wins_lost" in c_d:
                net_w = float(c_d["official_wins_gained"]) - float(c_d["official_wins_lost"])
        try:
            net_w_f = float(net_w) if net_w is not None else None
        except (TypeError, ValueError):
            net_w_f = None
        wall_sec = 0.0
        if raw_g.get("wall_s") is not None:
            wall_sec = float(raw_g["wall_s"] or 0.0)
        elif raw_g.get("wall_minutes") is not None:
            wall_sec = float(raw_g["wall_minutes"] or 0.0) * 60.0

        brier = (emp_prior - float(passed)) ** 2
        surprise = abs(emp_prior - float(passed))
        rec = {
            "ts": now_ts,
            "candidate_id": cand,
            "mechanism_tag": mech,
            "paradigm_family": pfam,
            "anchor_mode": anchor_mode,
            "val_mean_sub_kl": vkl_f,
            "engine_sha256": str(raw_g.get("binary_sha256", cm.get("engine_sha256", ""))),
            "baseline_id": str(raw_g.get("parent_champion", cm.get("baseline_id", ""))),
            "seed_panel": panel,
            "stage": stage,
            "passed": passed,
            "pred_p_pass": round(emp_prior, 4),
            "pred_delta_elo": None,
            "predicted_effect": f"backfilled from ledger wave {wid}",
            "actual_delta_elo": None,
            "actual_net_wins": net_w_f,
            "failed_criterion": str(raw_g.get("verdict_reason") or raw_g.get("notes") or f"ledger_backfill:{wid}")[:160],
            "elapsed_sec": round(wall_sec, 2),
            "brier": round(brier, 4),
            "surprise": round(surprise, 4),
            "backfilled": True,
        }
        _append_jsonl(outcomes_path, rec)
        added.append(rec)

    after = reconcile_ledger_and_taste(ledger_path, outcomes_path)
    if scorecard_md_path is not None:
        write_taste_scorecard_md(outcomes_path, hypotheses_path, scorecard_md_path)
    return {
        "before_gap": before["reconciliation_gap"],
        "after_gap": after["reconciliation_gap"],
        "backfilled_count": len(added),
        "backfilled_candidates": [r["candidate_id"] for r in added],
        "after_outcomes": after["taste_outcomes"],
        "ledger_virgin_gates": after["ledger_virgin_gates"],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Research Taste Scorecard, Ledger Reconciliation & Backfill CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_rec = sub.add_parser("reconcile", help="Read-only diff between ledger virgin gates and taste_outcomes.jsonl")
    p_rec.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER_PATH)
    p_rec.add_argument("--outcomes", type=Path, default=DEFAULT_OUTCOMES_PATH)
    p_rec.add_argument("--json", action="store_true", dest="as_json")

    p_st = sub.add_parser("stats", help="Print computed empirical taste stats")
    p_st.add_argument("--outcomes", type=Path, default=DEFAULT_OUTCOMES_PATH)
    p_st.add_argument("--json", action="store_true", dest="as_json")

    p_bf = sub.add_parser("backfill", help="Idempotently backfill missing ledger virgin gates into taste_outcomes.jsonl")
    p_bf.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER_PATH)
    p_bf.add_argument("--outcomes", type=Path, default=DEFAULT_OUTCOMES_PATH)
    p_bf.add_argument("--queue", type=Path, default=DEFAULT_OUTCOMES_PATH.parent / "candidates.jsonl")
    p_bf.add_argument("--hypotheses", type=Path, default=DEFAULT_HYPOTHESES_PATH)
    p_bf.add_argument("--scorecard-md", type=Path, default=DEFAULT_OUTCOMES_PATH.parent / "taste_scorecard.md")
    p_bf.add_argument("--json", action="store_true", dest="as_json")

    args = ap.parse_args(argv)
    if args.cmd == "reconcile":
        rep = reconcile_ledger_and_taste(args.ledger, args.outcomes)
        if args.as_json:
            print(json.dumps(rep, indent=2))
        else:
            print(format_reconcile_report(rep))
        return 0
    if args.cmd == "stats":
        st = compute_taste_stats(args.outcomes)
        if args.as_json:
            print(json.dumps(st, indent=2))
        else:
            print(format_taste_digest(args.outcomes, stats=st))
        return 0
    if args.cmd == "backfill":
        res = backfill_missing_virgin_outcomes(
            args.ledger,
            args.outcomes,
            queue_path=args.queue,
            hypotheses_path=args.hypotheses,
            scorecard_md_path=args.scorecard_md,
        )
        if args.as_json:
            print(json.dumps(res, indent=2))
        else:
            print(
                f"Backfilled {res['backfilled_count']} missing virgin/rep2 gates: "
                f"gap {res['before_gap']:+d} -> {res['after_gap']:+d} "
                f"(outcomes={res['after_outcomes']}/{res['ledger_virgin_gates']})"
            )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
