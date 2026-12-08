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

import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

DEFAULT_OUTCOMES_PATH = Path("/home/guido/civ/runs/taste_outcomes.jsonl")
DEFAULT_HYPOTHESES_PATH = Path("/home/guido/civ/experiments/hypotheses.jsonl")
AUTO_DEAD_END_MIN_N = 3
AUTO_DEAD_END_PARADIGM_MIN_N = 5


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
    pfam = str(paradigm_family or candidate_rec.get("paradigm_family", "") or "").strip()
    pred_p = candidate_rec.get("pred_p_pass")
    try:
        pred_p_f = max(0.0, min(1.0, float(pred_p))) if pred_p is not None else 0.25
    except (TypeError, ValueError):
        pred_p_f = 0.25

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
    ps = [float(r.get("pred_p_pass", 0.25)) for r in rows]
    base_rate = sum(ys) / n_total
    mean_brier = sum((p - y) ** 2 for p, y in zip(ps, ys)) / n_total
    ref_brier = base_rate * (1.0 - base_rate)
    bss = round(1.0 - (mean_brier / ref_brier), 4) if ref_brier > 1e-9 else None
    mean_cal_err = round(sum(p - y for p, y in zip(ps, ys)) / n_total, 4)

    by_mech: Dict[str, List[Dict[str, Any]]] = {}
    by_pfam: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_mech.setdefault(str(r.get("mechanism_tag") or "untagged"), []).append(r)
        pfam = str(r.get("paradigm_family", "") or "").strip()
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

    def _sort_key(rec: Dict[str, Any]) -> Tuple[int, float, float]:
        is_rep2 = 0 if rec.get("state") == "queued_rep2" else 1
        mech = str(rec.get("mechanism_tag") or "untagged")
        if mech in mechs:
            score = float(mechs[mech]["ucb_score"])
        else:
            # Blend untried exploration bonus slightly with pre-registered pred_p_pass
            try:
                p = max(0.0, min(1.0, float(rec.get("pred_p_pass", 0.25))))
            except (TypeError, ValueError):
                p = 0.25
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
    lines = [
        "# Live Research Taste Scorecard (Auto-Generated)",
        f"- Outcomes: `{stats['n_outcomes']}` | Pass rate: `{stats['base_pass_rate']*100:.1f}%` | Brier: `{brier_s}` | **Brier Skill Score: `{bss_s}`** | Cal err (`pred-y`): `{cal_s}`",
        "",
        "| Mechanism Tag | Passes / N | Smoothed Rate | UCB Score | Mean ΔElo | Mean Net Wins | Gate Hrs |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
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
