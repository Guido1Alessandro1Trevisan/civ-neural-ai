#!/usr/bin/env python3
"""On-Demand X-Ray Loss Summarizer & Pull-Based Stack-Escalation Council (`scripts/fc_civ_investigator.py`).

Zero PyTorch imports. Zero background timers. Zero fake local synthesis. Zero Jira tickets.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fc_lab_coord import read_jsonl, write_text_atomic
try:
    from fc_eval import classify_loss_cause
except ImportError:
    def classify_loss_cause(row: Mapping[str, Any]) -> str:  # type: ignore[misc]
        return str(row.get("loss_cause") or ("win" if row.get("official_win") else "unknown"))

REPO_ROOT = Path(__file__).resolve().parents[1]
CIV5_DOMAINS: Tuple[Dict[str, str], ...] = ({"id": "military_tactics", "name": "Military Tactics & Full-Game Execution", "focus": "Combat K/D, milestones, economy, closing"},)
HUMAN_DEITY_QUICK_BENCHMARKS: Dict[str, Dict[str, float]] = {
    "t50": {"cities": 3.0, "pop": 10.0, "sci": 18.0, "happiness": 0.0, "workers": 2.0, "gpt": 0.0},
    "t100": {"cities": 4.0, "pop": 28.0, "sci": 85.0, "happiness": 0.0, "workers": 4.0, "techs": 25.0},
    "t150": {"cities": 4.0, "pop": 55.0, "sci": 260.0, "happiness": 0.0, "techs": 38.0},
    "t200": {"cities": 4.0, "pop": 75.0, "sci": 500.0, "techs": 56.0},
}
HUMAN_DEITY_QUICK_MILESTONE_BENCHMARKS: Dict[str, Dict[str, Any]] = {
    "first_expand_turn": {"target": 32.0, "direction": "le", "label": "1st Expand Turn"},
    "nc_turn": {"target": 70.0, "direction": "le", "label": "National College Turn"},
    "edu_turn": {"target": 85.0, "direction": "le", "label": "Education Turn"},
    "sci_theory_turn": {"target": 135.0, "direction": "le", "label": "Scientific Theory Turn"},
    "plastics_turn": {"target": 165.0, "direction": "le", "label": "Plastics Turn"},
    "rocketry_turn": {"target": 185.0, "direction": "le", "label": "Rocketry Turn"},
    "apollo_done_turn": {"target": 195.0, "direction": "le", "label": "Apollo Done Turn"},
    "combat_kd_ratio": {"target": 1.5, "direction": "ge", "label": "Combat K/D Ratio"},
}
XRAY_BLIND_SPOT_RESOLUTIONS: Dict[str, str] = {
    "tactical_combat_exchange_ratio": "RESOLVED by v25_3 X-Ray `unit_killed` telemetry (land/naval/embarked kills, losses, and K/D ratio).",
    "dow_initiator_attribution": "RESOLVED by v25_3 X-Ray `dow` hook (true declarer vs target).",
    "science_milestone_turns": "RESOLVED by v25_3 X-Ray `tech`/`building`/`project` telemetry (NC/Edu/SciTheory/Plastics/Rocketry/Apollo turns).",
}
DEFAULT_BLIND_SPOTS: Tuple[Dict[str, str], ...] = (
    {"lens_id": "turn_by_turn_city_queue", "domain": "expansion", "gap": "eval_games.jsonl lacks per-turn city production queues between 50T snapshots.", "status": "OPEN"},
    {"lens_id": "tactical_combat_exchange_ratio", "domain": "military_tactics", "gap": "No per-battle damage/kill ratio or embarked land-unit deaths in legacy logs.", "status": "OPEN"},
    {"lens_id": "space_part_transit_and_assembly_delay", "domain": "victory_execution", "gap": "Missing turn delta from SS part completion to capital assembly.", "status": "OPEN"},
)
_XRAY_KEYS = ("nc_turn", "edu_turn", "sci_theory_turn", "plastics_turn", "rocketry_turn", "first_expand_turn", "gs_born_count", "seat_dows_initiated", "seat_dows_received", "units_killed_land", "units_killed_naval", "units_killed_embarked", "units_lost_land", "units_lost_naval", "units_lost_embarked", "combat_kd_ratio")


def _discover_recent_game_sources(repo_dir: Path, max_files: int = 4) -> List[Path]:
    runs_dir = repo_dir / "runs"
    if not runs_dir.is_dir():
        return []
    out: List[Path] = []
    for pats, lim in ((("virgin_*/eval_games.jsonl", "eval_*/eval_games.jsonl"), 2), (("cf_causal_*/eval_games.jsonl", "cf_*/eval_games.jsonl"), 1), (("fast_screens/*/all_rows.jsonl",), 1)):
        for p in sorted({p for pat in pats for p in runs_dir.glob(pat) if p.is_file()}, key=lambda p: p.stat().st_mtime, reverse=True)[:lim]:
            if p not in out:
                out.append(p)
    return out[:max_files]


def _normalize_game_row(raw: Mapping[str, Any]) -> Dict[str, Any]:
    r = dict(raw)
    for dst, src in (("difficulty", "diff"), ("official_win", "won"), ("non_time_win", "nt"), ("bankrupt_turns", "bkr"), ("t100_cities", "t100_c"), ("victory_type", "vtype"), ("alive_end", "alive"), ("ss_parts_added", "ss_parts"), ("cp_leak", "leak")):
        if dst not in r and src in r:
            r[dst] = r[src]
    r.setdefault("apollo_done_turn", None)
    r.setdefault("end_turn", None)
    return r


def diagnose_earliest_mistake(row: Mapping[str, Any]) -> Dict[str, Any]:
    snaps = row.get("snapshots") if isinstance(row.get("snapshots"), Mapping) else {}
    t50, t100, t150, t200 = (snaps.get(k) if isinstance(snaps.get(k), Mapping) else {} for k in ("t50", "t100", "t150", "t200"))
    def _f(d: Mapping[str, Any], *keys: str) -> Optional[float]:
        for k in keys:
            if d.get(k) is not None:
                try:
                    return float(d[k])
                except (TypeError, ValueError):
                    continue
        return None
    for turn, code, val, thresh, msg in ((50, "T50_UNHAPPINESS_TRAP", _f(t50, "happiness", "hap"), 0.0, "T50 happiness<0"), (50, "T50_ZERO_WORKERS", _f(t50, "workers"), 1.0, "T50 workers=0"), (50, "T50_ONE_CITY_STALL", _f(t50, "cities"), 2.0, "T50 cities<2")):
        if val is not None and val < thresh:
            return {"turn": turn, "code": code, "detail": f"{msg} (measured={val:g})."}
    end_turn = int(row["end_turn"]) if row.get("end_turn") is not None else None
    if (bool(row.get("cap_lost", False)) or not bool(t100.get("alive", True))) and end_turn is not None and end_turn <= 120:
        return {"turn": min(100, max(50, end_turn)), "code": "EARLY_MILITARY_COLLAPSE", "detail": f"Capital fell by T{end_turn}."}
    for turn, code, val, thresh, msg in ((100, "T100_UNDEREXPANSION", _f(t100, "cities") if _f(t100, "cities") is not None else _f(row, "t100_cities"), 3.0, "T100 cities<3"), (100, "T100_SCIENCE_DEFICIT", _f(t100, "sci"), 45.0, "T100 sci<45"), (100, "T100_SOLVENCY_DEFICIT", _f(t100, "gpt"), -10.0, "T100 gpt<-10"), (150, "T150_UNIVERSITY_LAG", _f(t150, "sci"), 130.0, "T150 sci<130")):
        if val is not None and val < thresh:
            return {"turn": turn, "code": code, "detail": f"{msg} (measured={val:g})."}
    if row.get("apollo_done_turn") is not None and not bool(row.get("ss_launched", False)):
        return {"turn": int(row["apollo_done_turn"]), "code": "POST_APOLLO_CONVERSION_STALL", "detail": f"Apollo T{row['apollo_done_turn']} (ss_parts={row.get('ss_parts_added', 0)}) without launch."}
    t200_sci = _f(t200, "sci") if _f(t200, "sci") is not None else _f(row, "t200_sci")
    if t200_sci is not None and t200_sci < 250.0:
        return {"turn": 200, "code": "T200_LATE_SCIENCE_STALL", "detail": f"T200 sci={t200_sci:.0f} (<500 benchmark)."}
    cause = classify_loss_cause(row)
    return {"turn": max(1, end_turn) if end_turn is not None else None, "code": f"TERMINAL_{cause.upper()}", "detail": f"Loss {cause} at {f'T{end_turn}' if end_turn is not None else 'unknown turn'} (bkr={row.get('bankrupt_turns', 0)}T)."}


def _row_has_xray(row: Mapping[str, Any]) -> bool:
    return bool(row.get("xray_events_present", False)) or any(row.get(k) is not None for k in _XRAY_KEYS)


def resolve_xray_blind_spots(blind_spots: Sequence[Mapping[str, str]], loss_report: Mapping[str, Any]) -> List[Dict[str, str]]:
    xs = loss_report.get("xray_summary") if isinstance(loss_report.get("xray_summary"), Mapping) else {}
    xg, combat_n, dow_n = int(xs.get("xray_games", 0) or 0), int((xs.get("combat_kd") or {}).get("n_games", 0) or 0), int((xs.get("dow") or {}).get("n_games", 0) or 0)
    out = []
    for raw in blind_spots:
        b = dict(raw)
        lid = str(b.get("lens_id", "")).strip()
        if xg > 0 and lid in XRAY_BLIND_SPOT_RESOLUTIONS and not ((lid == "tactical_combat_exchange_ratio" and combat_n <= 0) or (lid == "dow_initiator_attribution" and dow_n <= 0)):
            b["status"], b["resolution"] = "RESOLVED", XRAY_BLIND_SPOT_RESOLUTIONS[lid]
        out.append(b)
    return out


def reconstruct_recent_losses(repo_dir: Path, *, source_files: Optional[Sequence[Path]] = None, max_losses: int = 10) -> Dict[str, Any]:
    files = list(source_files) if source_files is not None else _discover_recent_game_sources(repo_dir)
    all_rows, used_sources = [], []
    for p in files:
        rows = read_jsonl(p, max_rows=600)
        if not rows:
            continue
        cand = [r for r in rows if str(r.get("arm", "challenger")) in ("challenger", "candidate", "")]
        all_rows.extend({**_normalize_game_row(r), "_source_file": str(p)} for r in (cand or rows) if r.get("rc", 0) == 0)
        used_sources.append(str(p))

    loss_rows = [r for r in all_rows if not bool(r.get("official_win", False))]
    cause_counts, mistake_counts, reconstructed = collections.Counter(), collections.Counter(), []
    snap_m: Dict[str, Dict[str, List[float]]] = {tk: collections.defaultdict(list) for tk in ("t50", "t100", "t150", "t200")}
    for r in all_rows:
        snaps = r.get("snapshots") if isinstance(r.get("snapshots"), Mapping) else {}
        for tk in snap_m:
            sd = snaps.get(tk) if isinstance(snaps.get(tk), Mapping) else {}
            for mk in ("cities", "pop", "sci", "happiness", "workers", "techs", "gpt"):
                if sd.get(mk) is not None:
                    try:
                        snap_m[tk][mk].append(float(sd[mk]))
                    except (TypeError, ValueError):
                        pass

    for r in loss_rows:
        cause, em = classify_loss_cause(r), diagnose_earliest_mistake(r)
        cause_counts[cause] += 1
        mistake_counts[em["code"]] += 1
        if len(reconstructed) < max_losses:
            snaps = r.get("snapshots") if isinstance(r.get("snapshots"), Mapping) else {}
            reconstructed.append({
                "difficulty": r.get("difficulty", "?"), "map": r.get("map", "?"), "seed": r.get("seed"),
                "end_turn": r.get("end_turn"), "loss_cause": cause, "earliest_mistake": em,
                "bankrupt_turns": r.get("bankrupt_turns", 0), "apollo_done_turn": r.get("apollo_done_turn"),
                "ss_parts_added": r.get("ss_parts_added", 0), "xray_events_present": _row_has_xray(r),
                "t50": snaps.get("t50", {}), "t100": snaps.get("t100", {}), "t150": snaps.get("t150", {}), "t200": snaps.get("t200", {}),
                "source": Path(str(r.get("_source_file", ""))).parent.name, **{k: r.get(k) for k in _XRAY_KEYS},
            })

    bench_d = {tk: {mk: {"measured": (mv := (round(statistics.mean(snap_m[tk][mk]), 2) if snap_m[tk][mk] else None)), "human_deity_quick": tgt, "gap": (round(mv - tgt, 2) if mv is not None else None)} for mk, tgt in bench.items()} for tk, bench in HUMAN_DEITY_QUICK_BENCHMARKS.items()}
    xray_rows = [r for r in all_rows if _row_has_xray(r)]
    ms_d = {mk: {"label": sp["label"], "measured": (mv := (round(statistics.mean(vals), 2) if (vals := [float(r[mk]) for r in xray_rows if r.get(mk) is not None]) else None)), "achieved_n": len(vals), "total_xray_n": len(xray_rows), "human_deity_quick": float(sp["target"]), "direction": sp["direction"], "gap": (round(mv - float(sp["target"]), 2) if mv is not None else None)} for mk, sp in HUMAN_DEITY_QUICK_MILESTONE_BENCHMARKS.items()}
    dow_i = [int(r["seat_dows_initiated"]) for r in xray_rows if r.get("seat_dows_initiated") is not None]
    dow_r = [int(r["seat_dows_received"]) for r in xray_rows if r.get("seat_dows_received") is not None]
    gs = [int(r["gs_born_count"]) for r in xray_rows if r.get("gs_born_count") is not None]
    kd_rows = [r for r in xray_rows if r.get("units_killed_land") is not None or r.get("combat_kd_ratio") is not None]
    kd_vals = [float(r["combat_kd_ratio"]) for r in kd_rows if r.get("combat_kd_ratio") is not None]
    kd_sums = {k: sum(int(r.get(k) or 0) for r in kd_rows) for k in ("units_killed_land", "units_killed_naval", "units_killed_embarked", "units_lost_land", "units_lost_naval", "units_lost_embarked")}
    tot_k = kd_sums["units_killed_land"] + kd_sums["units_killed_naval"] + kd_sums["units_killed_embarked"]
    tot_l = kd_sums["units_lost_land"] + kd_sums["units_lost_naval"] + kd_sums["units_lost_embarked"]
    has_raw_kd = any(r.get("units_killed_land") is not None or r.get("units_lost_land") is not None for r in kd_rows)
    pooled_kd = round(float(tot_k) / float(max(1, tot_l)), 4) if (kd_rows and has_raw_kd) else (round(statistics.mean(kd_vals), 4) if kd_vals else None)
    if "combat_kd_ratio" in ms_d and pooled_kd is not None:
        tgt_kd = float(ms_d["combat_kd_ratio"]["human_deity_quick"])
        ms_d["combat_kd_ratio"]["measured"] = round(pooled_kd, 3)
        ms_d["combat_kd_ratio"]["gap"] = round(pooled_kd - tgt_kd, 3)
        ms_d["combat_kd_ratio"]["estimator"] = "pooled_kills_over_losses" if has_raw_kd else "mean_kd_ratio_fallback"
        ms_d["combat_kd_ratio"]["ratio_mean_kd"] = round(statistics.mean(kd_vals), 3) if kd_vals else None
    return {
        "sources": used_sources, "total_games": len(all_rows), "total_losses": len(loss_rows),
        "loss_cause_counts": dict(cause_counts.most_common()), "earliest_mistake_counts": dict(mistake_counts.most_common()),
        "benchmark_deltas": bench_d,
        "xray_summary": {
            "xray_games": len(xray_rows), "milestone_deltas": ms_d,
            "dow": {"n_games": len(dow_r), "total_initiated": sum(dow_i), "total_received": sum(dow_r), "mean_initiated": round(statistics.mean(dow_i), 2) if dow_i else None, "mean_received": round(statistics.mean(dow_r), 2) if dow_r else None},
            "gs_born_mean": round(statistics.mean(gs), 2) if gs else None,
            "combat_kd": {"n_games": len(kd_rows), "pooled_kd": pooled_kd, "mean_kd_ratio": round(statistics.mean(kd_vals), 3) if kd_vals else None, **kd_sums},
        },
        "sample_losses": reconstructed,
    }


def build_evidence_packet(domain: Mapping[str, str], loss_report: Mapping[str, Any], blind_spots: Sequence[Mapping[str, str]], *, ts_utc: str) -> str:
    lines = [
        f"# Civ V X-Ray Loss & Milestone Summary ({ts_utc})",
        f"- **Scope:** `{domain['id']}` | Games=`{loss_report.get('total_games', 0)}` | Losses=`{loss_report.get('total_losses', 0)}` | Causes=`{loss_report.get('loss_cause_counts', {})}`",
        "", "## Quick-Speed Trajectory vs Strong Human Deity Benchmarks", "| Turn | Metric | Measured Mean | Human Deity Quick | Gap |", "|---|---|---:|---:|---:|",
    ]
    for tk in ("t50", "t100", "t150", "t200"):
        for mk, sd in loss_report.get("benchmark_deltas", {}).get(tk, {}).items():
            mv, gp = sd.get("measured"), sd.get("gap")
            lines.append(f"| {tk.upper()} | `{mk}` | {f'{mv:.2f}' if mv is not None else 'n/a'} | {sd.get('human_deity_quick')} | {f'{gp:+.2f}' if gp is not None else 'n/a'} |")

    xs = loss_report.get("xray_summary") if isinstance(loss_report.get("xray_summary"), Mapping) else {}
    xg = int(xs.get("xray_games", 0) or 0)
    if xg > 0:
        lines += ["", f"## Authoritative X-Ray Telemetry vs Strong Human Deity Quick Benchmarks ({xg} games)", "| Milestone / Metric | Measured Mean | Achieved | Human Deity Quick | Gap |", "|---|---:|---:|---:|---:|"]
        for mk, md in (xs.get("milestone_deltas") or {}).items():
            mv, gp = md.get("measured"), md.get("gap")
            lines.append(f"| `{mk}` | {f'{mv:.2f}' if mv is not None else 'n/a'} | {md.get('achieved_n', 0)}/{md.get('total_xray_n', xg)} | {'<=' if md.get('direction') == 'le' else '>='}{md.get('human_deity_quick')} | {f'{gp:+.2f}' if gp is not None else 'n/a'} |")
        dow_d, kd_d = xs.get("dow") or {}, xs.get("combat_kd") or {}
        kd_primary = kd_d.get("pooled_kd") if kd_d.get("pooled_kd") is not None else kd_d.get("mean_kd_ratio")
        lines.append(f"- **True DoW:** initiated={dow_d.get('total_initiated', 0)} | received={dow_d.get('total_received', 0)} | GS mean={xs.get('gs_born_mean')} | **Pooled K/D:** {kd_primary} (ratio_mean={kd_d.get('mean_kd_ratio')}) [L:{kd_d.get('units_killed_land', 0)}/{kd_d.get('units_lost_land', 0)},N:{kd_d.get('units_killed_naval', 0)}/{kd_d.get('units_lost_naval', 0)},E:{kd_d.get('units_killed_embarked', 0)}/{kd_d.get('units_lost_embarked', 0)}]")

    lines += ["", "## Reconstructed Recent Losses"]
    for sl in loss_report.get("sample_losses", [])[:8]:
        em, tl = sl.get("earliest_mistake", {}), lambda v: f"T{v}" if v is not None else "n/a"
        xr = f" | XRay(NC={tl(sl.get('nc_turn'))},Edu={tl(sl.get('edu_turn'))},SciTh={tl(sl.get('sci_theory_turn'))},Plast={tl(sl.get('plastics_turn'))},DoW={sl.get('seat_dows_initiated')}i/{sl.get('seat_dows_received')}r,KD={sl.get('combat_kd_ratio')}[L:{sl.get('units_killed_land')}/{sl.get('units_lost_land')},N:{sl.get('units_killed_naval')}/{sl.get('units_lost_naval')},E:{sl.get('units_killed_embarked')}/{sl.get('units_lost_embarked')}])" if sl.get("xray_events_present") else ""
        lines.append(f"- `{sl.get('difficulty')}/{sl.get('map')}/s{sl.get('seed')}`: cause=`{sl.get('loss_cause')}` end={tl(sl.get('end_turn'))} bkr={sl.get('bankrupt_turns')}T{xr} | **Earliest @ {tl(em.get('turn'))}:** `{em.get('code')}` — {em.get('detail')}")

    eff_bs = resolve_xray_blind_spots(blind_spots, loss_report)
    open_bs = [b for b in eff_bs if str(b.get("status", "OPEN")).upper() == "OPEN"]
    res_bs = [b for b in eff_bs if str(b.get("status", "OPEN")).upper() == "RESOLVED"]
    lines += ["", "## Telemetry Blind Spots"] + ([f"- `{b.get('lens_id')}` [{b.get('domain')}]: {b.get('gap')}" for b in open_bs] or ["- None"])
    if res_bs:
        lines += ["", "### Resolved Telemetry Blind Spots (X-Ray Active)"] + [f"- `{b.get('lens_id')}` [RESOLVED]: {b.get('resolution', b.get('gap'))}" for b in res_bs]
    return "\n".join(lines) + "\n"


def should_trigger_council(consecutive_clean_gate_fails: int = 0, ceiling_breaches: Optional[Sequence[Mapping[str, Any]]] = None) -> Tuple[bool, List[str]]:
    reasons = ([f"consecutive_clean_gate_fails={int(consecutive_clean_gate_fails)} (>=3)"] if int(consecutive_clean_gate_fails or 0) >= 3 else [])
    if ceiling_breaches:
        reasons.append(f"architectural_ceiling_breaches={[str(b.get('code', b) if isinstance(b, Mapping) else b) for b in ceiling_breaches]}")
    return bool(reasons), reasons


def _invoke_peer_cli(peer: str, prompt: str, repo_dir: Path, timeout_sec: int = 120) -> Optional[str]:
    if peer == "codex" and shutil.which("codex"):
        res = subprocess.run(["codex", "exec", "--skip-git-repo-check", "--ephemeral", "-s", "read-only", "-"], input=prompt, cwd=str(repo_dir), capture_output=True, text=True, timeout=timeout_sec, check=False)
        return (res.stdout or "").strip() or None if res.returncode == 0 else None
    if peer == "claude" and shutil.which("claude"):
        res = subprocess.run(["claude", "-p", "--allowedTools", "Read,Glob,Grep", "--", prompt], cwd=str(repo_dir), capture_output=True, text=True, timeout=timeout_sec, check=False)
        return (res.stdout or "").strip() or None if res.returncode == 0 else None
    return None


def run_pull_council(
    repo_dir: Path, *, consecutive_clean_gate_fails: int = 0, ceiling_breaches: Optional[Sequence[Mapping[str, Any]]] = None,
    source_files: Optional[Sequence[Path]] = None, out_md_path: Optional[Path] = None, force: bool = False,
    dry_run: bool = False, timeout_sec: int = 120, peer_runner: Optional[Callable[[str, str, Path, int], Optional[str]]] = None, now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    now_ts = time.time() if now_ts is None else float(now_ts)
    ts_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_ts))
    breaches = [dict(b) if isinstance(b, Mapping) else {"code": str(b)} for b in (ceiling_breaches or [])]
    triggered, reasons = should_trigger_council(consecutive_clean_gate_fails, breaches)
    loss_report = reconstruct_recent_losses(repo_dir, source_files=source_files)
    evidence_md = build_evidence_packet(CIV5_DOMAINS[0], loss_report, DEFAULT_BLIND_SPOTS, ts_utc=ts_utc)
    if not triggered and not force:
        return {"timestamp_utc": ts_utc, "triggered": False, "reasons": [], "ceiling_breaches": breaches, "peers_responded": [], "peer_outputs": {}, "peer_errors": {}, "report_md": None, "loss_report": loss_report}
    reasons = reasons or ["manual_force"]
    prompt = f"CivRL Pull-Based Stack-Escalation Council (triggers={reasons}).\nDiagnose the root architectural/RL bottleneck from the raw X-Ray loss summary & ceiling breaches JSON, and recommend the highest-leverage stack escalation + one falsifiable experiment.\n\n## Ceiling Breaches\n```json\n{json.dumps(breaches, indent=2)}\n```\n\n{evidence_md}"
    peer_outputs, peer_errors = {}, {}
    if not dry_run:
        runner = peer_runner or _invoke_peer_cli
        def _call(peer: str) -> Tuple[str, Optional[str], Optional[str]]:
            try:
                out = runner(peer, prompt, repo_dir, timeout_sec)
                return (peer, out, None if out else "empty_or_unavailable")
            except Exception as exc:
                return (peer, None, f"{type(exc).__name__}: {exc}")
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            for fut in [ex.submit(_call, p) for p in ("claude", "codex")]:
                p, txt, err = fut.result()
                (peer_errors if err else peer_outputs)[p] = err or txt  # type: ignore[assignment]
    eff_out = out_md_path or (repo_dir / "runs" / "council_latest.md")
    md = [f"# Pull-Based Stack-Escalation Council ({ts_utc})", f"- **Triggers:** `{reasons}` | **Peers:** `{sorted(peer_outputs)}` | **Errors:** `{peer_errors}`", "", "## Ceiling Breaches", "```json", json.dumps(breaches, indent=2), "```"]
    for peer in sorted(peer_outputs):
        md += ["", f"## Peer Advice: `{peer}`", peer_outputs[peer]]
    md += ["", "## Raw X-Ray Evidence Packet", evidence_md.strip()]
    write_text_atomic(eff_out, "\n".join(md) + "\n")
    return {"timestamp_utc": ts_utc, "triggered": True, "reasons": reasons, "ceiling_breaches": breaches, "peers_responded": sorted(peer_outputs), "peer_outputs": peer_outputs, "peer_errors": peer_errors, "report_md": str(eff_out), "loss_report": loss_report}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="On-Demand X-Ray Summarizer & Pull-Based Stack-Escalation Council")
    for flag, kw in (("--repo-dir", {"type": Path, "default": REPO_ROOT}), ("--council", {"action": "store_true"}), ("--consecutive-fails", {"type": int, "default": 0}), ("--ceiling-json", {"type": Path, "default": None}), ("--force", {"action": "store_true"}), ("--dry-run", {"action": "store_true"}), ("--out-md", {"type": Path, "default": None}), ("--timeout", {"type": int, "default": 120}), ("--json", {"dest": "as_json", "action": "store_true"})):
        ap.add_argument(flag, **kw)
    a = ap.parse_args(argv)
    if a.council:
        raw = json.loads(a.ceiling_json.read_text(encoding="utf-8")) if (a.ceiling_json and a.ceiling_json.is_file()) else []
        breaches = raw.get("ceiling_breaches", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
        res = run_pull_council(a.repo_dir, consecutive_clean_gate_fails=a.consecutive_fails, ceiling_breaches=breaches, out_md_path=a.out_md, force=a.force, dry_run=a.dry_run, timeout_sec=a.timeout)
        print(json.dumps(res, indent=2) if a.as_json else f"[council] triggered={res['triggered']} peers={res['peers_responded']} report={res['report_md']}")
        return 0
    rep = reconstruct_recent_losses(a.repo_dir)
    out = a.out_md or (a.repo_dir / "runs" / "xray_summary_latest.md")
    write_text_atomic(out, build_evidence_packet(CIV5_DOMAINS[0], rep, DEFAULT_BLIND_SPOTS, ts_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    print(json.dumps(rep, indent=2) if a.as_json else f"[xray-summary] games={rep['total_games']} losses={rep['total_losses']} report={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
