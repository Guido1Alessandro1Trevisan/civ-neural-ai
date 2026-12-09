#!/usr/bin/env python3
"""Independent Referee: Statistics, Eval, Vanilla-BNW Rules-Parity & Training/Tensor/Tactical Invariant Auditor.

Strictly read-only auditor (ZERO PyTorch imports; uses stdlib + optional NumPy for fast `.npz`
metadata/sampling). Inspects:
  1. Vanilla BNW Rules-Parity Checklist on `cpp/policy/` diffs:
     - Flags Category-C strategic bans / whitelists / cooldowns added without `APPROVED_CATEGORY_C`.
     - Flags Standard-speed constants (e.g. 500T limits, 15T/30T timers) in Quick-speed games.
  2. Statistical Integrity of recent screens & virgin gates:
     - Recomputes exact paired flips (`n01`, `n10`), McNemar p-values, map-seed-clustered CIs.
     - Detects screen-cache baseline bias vs true `42.6%` Prince baseline.
     - Computes Winner's Curse empirical-Bayes shrinkage on multi-candidate screens.
     - Emits PL-Elo sample-size CI warning when `< 120` games.
  3. Taste Scorecard Reconciliation & Sealed Seeds (`900001..900036`) untouched check.
  4. Automated Training, Tensor & Tactical Invariant Audit (`audit_training_and_batch_invariants`):
     - `PPO_STEP0_MISMATCH`: `approx_kl > 0.02` or `clip_fraction > 0.20` while `mean_ema_kl < 0.02`.
     - `VALUE_SUPPORT_CLAMP`: `> 2%` of episode returns exceed `V_win` bounds OR held-out
       `val_explained_variance` is missing / `<= 0.05`.
     - `SUBSYSTEM_POINTER_BLINDNESS`: any spatial subsystem (`SUB 3/4/9/11`; non-spatial
       `SUB 1` excluded) has `< 50%` valid pointers (`0 <= cand_ptr < L_WORLD`) / spatial
       coords on non-HOLD decisions OR explicit `K=64` overflow `> 5%`.
     - `TACTICAL_DEGENERACY`: `embarked_land_combat_share > 20%` OR
       `avoidable_ranged_adjacent_step_rate > 20%`.

Writes `runs/referee_audit_latest.md` atomically, optionally opens P0 blockers in
`runs/redteam_actions.jsonl`, and returns exit code `2` if any hard/P0 violation is detected (`0` if clean).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # type: ignore

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fc_lab_coord import open_redteam_action
from fc_taste import reconcile_ledger_and_taste

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_MD = REPO_ROOT / "runs" / "referee_audit_latest.md"
DEFAULT_LEDGER_PATH = REPO_ROOT / "runs" / "lab_velocity_ledger.jsonl"
DEFAULT_OUTCOMES_PATH = REPO_ROOT / "runs" / "taste_outcomes.jsonl"
DEFAULT_ACTIONS_PATH = REPO_ROOT / "runs" / "redteam_actions.jsonl"

TRUE_PRINCE_BASELINE_WR = 0.426
SEALED_SEED_MIN = 900001
SEALED_SEED_MAX = 900036
SPATIAL_SUBSYSTEMS: Tuple[int, ...] = (3, 4, 9, 11)

_ESTIMATE_END_TURN_SCALE_RE = re.compile(
    r"\b(?:getEstimateEndTurn|estEndTurn|estimateEndTurn)\b[^;]*?/\s*500(?:\.0f?)?\b",
    re.IGNORECASE,
)

_CATEGORY_C_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("strategic_ban_macro", re.compile(r"\b(BAN_|FORBID_|BLOCK_WONDER|SETTLER_BAN|DISABLE_DOW|BLACKLIST_)", re.IGNORECASE)),
    ("strategic_whitelist", re.compile(r"\b(WHITELIST_|FORCE_APOLLO|FORCE_SETTLER|FORCE_TECH|HARDCODE_BUILD_ORDER)", re.IGNORECASE)),
    ("strategic_cooldown", re.compile(r"\b(DOW_COOLDOWN|SETTLER_COOLDOWN|WAR_COOLDOWN|WONDER_COOLDOWN)\b", re.IGNORECASE)),
    ("turn_gated_strategic_ban", re.compile(r"if\s*\([^)]*\bturn\s*[<>]=?\s*\d+[^)]*\)\s*(?:return\s+false|continue|.*(?:ban|forbid|skip_dow|block_settler))", re.IGNORECASE)),
)

_STANDARD_SPEED_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("max_turns_500", re.compile(r"\b(?:MAX_TURNS|TURN_LIMIT|END_TURN)\s*[:=]\s*500\b|\bturn\s*[<>]=?\s*500\b|/\s*500\.0f?\b")),
    ("standard_peace_15t", re.compile(r"\bPEACE_(?:TREATY_)?TURNS\s*[:=]\s*15\b")),
    ("standard_deal_30t", re.compile(r"\b(?:DEAL|TRADE|LUXURY)_(?:DURATION|TURNS)\s*[:=]\s*30\b")),
)


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_name = fh.name
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, str(path))
    except Exception:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise
    return path


def _finding(
    code: str,
    severity: str,
    category: str,
    message: str,
    *,
    hard_violation: bool = False,
    evidence: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "code": code,
        "severity": severity,
        "category": category,
        "hard_violation": bool(hard_violation),
        "message": message,
        "evidence": evidence or {},
    }


def exact_mcnemar_two_sided(n01: int, n10: int) -> float:
    n = int(n01) + int(n10)
    if n <= 0:
        return 1.0
    k = min(int(n01), int(n10))
    tail = sum(math.comb(n, i) for i in range(0, k + 1))
    return min(1.0, 2.0 * float(tail) / float(2 ** n))


def exact_mcnemar_one_sided_worse(n01: int, n10: int) -> float:
    n = int(n01) + int(n10)
    if n <= 0 or int(n10) <= int(n01):
        return 1.0
    tail = sum(math.comb(n, i) for i in range(int(n10), n + 1))
    return min(1.0, float(tail) / float(2 ** n))


def seed_clustered_paired_ci(
    challenger_rows: Sequence[Mapping[str, Any]],
    champion_rows: Sequence[Mapping[str, Any]],
    *,
    metric_key: str = "official_win",
    n_boot: int = 1000,
    rng_seed: int = 42,
) -> Dict[str, Any]:
    """Recompute exact paired flips & map-seed-clustered bootstrap CI directly from raw rows."""
    c_map: Dict[Tuple[str, int, int], Mapping[str, Any]] = {}
    h_map: Dict[Tuple[str, int, int], Mapping[str, Any]] = {}
    for r in challenger_rows:
        if r.get("rc", 0) == 0 and r.get("seed") is not None:
            k = (str(r.get("difficulty", "")).strip().lower(), int(r["seed"]), int(r.get("seat", 0) or 0))
            c_map[k] = r
    for r in champion_rows:
        if r.get("rc", 0) == 0 and r.get("seed") is not None:
            k = (str(r.get("difficulty", "")).strip().lower(), int(r["seed"]), int(r.get("seat", 0) or 0))
            h_map[k] = r
    shared = sorted(set(c_map.keys()) & set(h_map.keys()))
    if not shared:
        return {"n_pairs": 0, "n_seed_clusters": 0, "n01": 0, "n10": 0, "net": 0, "mcnemar_p": 1.0, "delta": None, "ci_lo": None, "ci_hi": None}

    n01 = 0
    n10 = 0
    by_seed: Dict[int, List[Tuple[float, float]]] = collections.defaultdict(list)
    for k in shared:
        va = 1.0 if bool(h_map[k].get(metric_key, False)) else 0.0
        vb = 1.0 if bool(c_map[k].get(metric_key, False)) else 0.0
        if va == 0.0 and vb == 1.0:
            n01 += 1
        elif va == 1.0 and vb == 0.0:
            n10 += 1
        by_seed[k[1]].append((va, vb))

    seeds = sorted(by_seed.keys())
    n_seeds = len(seeds)
    tot_a = sum(va for pairs in by_seed.values() for va, _ in pairs)
    tot_b = sum(vb for pairs in by_seed.values() for _, vb in pairs)
    n_pairs = len(shared)
    delta = (tot_b - tot_a) / float(n_pairs)

    if n_seeds <= 1 or np is None:
        ci_lo, ci_hi = delta, delta
    else:
        sums_a = np.array([sum(va for va, _ in by_seed[s]) for s in seeds], dtype=np.float64)
        sums_b = np.array([sum(vb for _, vb in by_seed[s]) for s in seeds], dtype=np.float64)
        cnts = np.array([len(by_seed[s]) for s in seeds], dtype=np.float64)
        rng = np.random.default_rng(rng_seed)
        idx = rng.integers(0, n_seeds, size=(n_boot, n_seeds))
        boot_d = (sums_b[idx].sum(axis=1) - sums_a[idx].sum(axis=1)) / cnts[idx].sum(axis=1)
        ci_lo = float(np.quantile(boot_d, 0.025))
        ci_hi = float(np.quantile(boot_d, 0.975))

    return {
        "n_pairs": n_pairs,
        "n_seed_clusters": n_seeds,
        "n01": n01,
        "n10": n10,
        "net": n01 - n10,
        "mcnemar_p": round(exact_mcnemar_two_sided(n01, n10), 6),
        "delta": round(delta, 4),
        "ci_lo": round(ci_lo, 4),
        "ci_hi": round(ci_hi, 4),
    }


def estimate_winners_curse_shrinkage(
    deltas_pp: Sequence[float],
    se_pp: float = 8.0,
) -> Dict[str, Any]:
    """Empirical-Bayes / James-Stein Winner's Curse shrinkage for the max of K screened candidates."""
    vals = [float(x) for x in deltas_pp if math.isfinite(float(x))]
    k = len(vals)
    if k == 0:
        return {"k_candidates": 0, "max_raw_pp": None, "shrunk_max_pp": None, "expected_max_noise_pp": None}
    max_raw = max(vals)
    mean_v = statistics.mean(vals)
    # Approximate E[max of K standard normals] * se_pp for null selection bias
    expected_noise = (se_pp * math.sqrt(2.0 * math.log(max(2, k)))) if k >= 2 else 0.0
    if k >= 3:
        var_obs = statistics.pvariance(vals)
        var_noise = se_pp * se_pp
        shrink_factor = max(0.0, 1.0 - (var_noise / max(var_obs, 1e-6)))
        shrunk = mean_v + shrink_factor * (max_raw - mean_v)
    else:
        shrink_factor = 0.5 if k == 2 else 1.0
        shrunk = max_raw - 0.5 * expected_noise if k == 2 else max_raw
    return {
        "k_candidates": k,
        "max_raw_pp": round(max_raw, 2),
        "mean_pp": round(mean_v, 2),
        "shrink_factor": round(shrink_factor, 3),
        "shrunk_max_pp": round(shrunk, 2),
        "expected_max_noise_pp": round(expected_noise, 2),
    }


# ---------------------------------------------------------------------------
# 1. Vanilla BNW Rules-Parity Checklist on cpp/policy/ diffs
# ---------------------------------------------------------------------------
def audit_cpp_policy_rules_parity(
    repo_dir: Path,
    *,
    diff_text: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    findings: List[Dict[str, Any]] = []
    if diff_text is None:
        chunks: List[str] = []
        if (repo_dir / ".git").exists():
            # `git diff HEAD` already includes both staged and unstaged changes (avoid double-counting with `--cached`).
            try:
                res = subprocess.run(
                    ["git", "-C", str(repo_dir), "diff", "HEAD", "--", "cpp/policy/"],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                if res.returncode == 0 and res.stdout.strip():
                    chunks.append(res.stdout)
            except (subprocess.TimeoutExpired, OSError):
                pass
        diff_text = "\n".join(chunks)

    added_lines: List[Tuple[str, str]] = []
    cur_file = "cpp/policy/"
    for line in (diff_text or "").splitlines():
        if line.startswith("+++ b/"):
            cur_file = line[6:].strip()
            continue
        if line.startswith("+") and not line.startswith("+++"):
            added_lines.append((cur_file, line[1:]))

    cat_c_hits: List[Dict[str, str]] = []
    std_speed_hits: List[Dict[str, str]] = []
    for fname, code_line in added_lines:
        if "APPROVED_CATEGORY_C" not in code_line:
            for pname, pat in _CATEGORY_C_PATTERNS:
                if pat.search(code_line):
                    cat_c_hits.append({"file": fname, "rule": pname, "line": code_line.strip()[:160]})
                    break
        if "QUICK_SPEED_SCALED" not in code_line and not code_line.strip().startswith("//"):
            for pname, pat in _STANDARD_SPEED_PATTERNS:
                if pname == "max_turns_500" and _ESTIMATE_END_TURN_SCALE_RE.search(code_line):
                    continue
                if pat.search(code_line):
                    std_speed_hits.append({"file": fname, "rule": pname, "line": code_line.strip()[:160]})
                    break

    if cat_c_hits:
        findings.append(
            _finding(
                "CATEGORY_C_STRATEGIC_OVERRIDE",
                "P0",
                "RULES_PARITY",
                f"Detected {len(cat_c_hits)} unapproved Category-C strategic ban/whitelist/cooldown addition(s) in cpp/policy/: "
                f"{cat_c_hits[0]['file']} ({cat_c_hits[0]['rule']}: {cat_c_hits[0]['line']})",
                hard_violation=True,
                evidence={"hits": cat_c_hits[:10]},
            )
        )
    if std_speed_hits:
        findings.append(
            _finding(
                "STANDARD_SPEED_CONSTANT_IN_QUICK",
                "P1",
                "RULES_PARITY",
                f"Detected {len(std_speed_hits)} Standard-speed constant(s) added in cpp/policy/ without QUICK_SPEED_SCALED tag: "
                f"{std_speed_hits[0]['file']} ({std_speed_hits[0]['rule']}: {std_speed_hits[0]['line']})",
                hard_violation=False,
                evidence={"hits": std_speed_hits[:10]},
            )
        )
    return findings, {
        "added_lines_scanned": len(added_lines),
        "category_c_hits": len(cat_c_hits),
        "standard_speed_hits": len(std_speed_hits),
    }


# ---------------------------------------------------------------------------
# 2. Statistical Integrity Audit (screens, virgin gates, Winner's Curse, PL-Elo)
# ---------------------------------------------------------------------------
def audit_statistical_integrity(
    repo_dir: Path,
    *,
    ledger_path: Optional[Path] = None,
    screen_dirs: Optional[Sequence[Path]] = None,
    virgin_dirs: Optional[Sequence[Path]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    findings: List[Dict[str, Any]] = []
    runs_dir = repo_dir / "runs"
    eff_ledger = ledger_path if ledger_path is not None else (runs_dir / "lab_velocity_ledger.jsonl")

    # (a) Inspect latest fast_screen reports for baseline bias vs true 42.6% Prince baseline & Winner's Curse
    s_dirs = list(screen_dirs) if screen_dirs is not None else sorted(
        [p for p in (runs_dir / "fast_screens").glob("*") if p.is_dir()] if (runs_dir / "fast_screens").is_dir() else [],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:4]

    baseline_bias_reports: List[Dict[str, Any]] = []
    screen_deltas_pp: List[float] = []
    for sd in s_dirs:
        rep_p = sd / "cached_screen_report.json"
        if not rep_p.is_file():
            continue
        try:
            rep = json.loads(rep_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(rep, dict):
            continue
        # Check Prince baseline win rate in cached screen (support both "results" and legacy "candidates")
        base_prince_w = rep.get("base_prince_wins")
        base_prince_n = rep.get("base_prince_n")
        raw_results = rep.get("results")
        raw_cands = rep.get("candidates")
        candidates_list = (
            raw_results
            if isinstance(raw_results, list) and raw_results
            else (raw_cands if isinstance(raw_cands, list) else [])
        )

        def _infer_prince_n(cand_obj: Mapping[str, Any], default_n: Optional[Any] = None) -> float:
            for k in ("prince_n", "n_prince"):
                if cand_obj.get(k):
                    return float(cand_obj[k])
            if cand_obj.get("pangaea_prince_n"):
                return float(cand_obj["pangaea_prince_n"]) * 3.0
            if default_n:
                return float(default_n)
            n_maps = cand_obj.get("n_maps")
            if n_maps and int(n_maps) >= 18 and int(n_maps) % 3 == 0:
                return float(int(n_maps) // 3)
            return 18.0

        if base_prince_w is None and candidates_list:
            c0 = candidates_list[0]
            if isinstance(c0, dict):
                base_prince_w = c0.get("base_prince_wins")
                base_prince_n = _infer_prince_n(c0, base_prince_n)
        elif base_prince_n is None:
            base_prince_n = 18
        if base_prince_w is not None and base_prince_n:
            try:
                bp_wr = float(base_prince_w) / float(base_prince_n)
                bias_pp = round((bp_wr - TRUE_PRINCE_BASELINE_WR) * 100.0, 2)
                baseline_bias_reports.append({
                    "screen": sd.name,
                    "cached_prince_wr_pct": round(bp_wr * 100.0, 1),
                    "true_prince_baseline_pct": round(TRUE_PRINCE_BASELINE_WR * 100.0, 1),
                    "bias_pp": bias_pp,
                })
                if abs(bias_pp) > 8.0:
                    findings.append(
                        _finding(
                            "SCREEN_CACHE_BASELINE_BIAS",
                            "WARN",
                            "STATISTICS",
                            f"Screen cache `{sd.name}` has Prince baseline {bp_wr*100:.1f}% ({base_prince_w}/{int(base_prince_n)}) "
                            f"vs true {TRUE_PRINCE_BASELINE_WR*100:.1f}% ({bias_pp:+.1f}pp bias — distorts fast-screen deltas).",
                            hard_violation=False,
                            evidence=baseline_bias_reports[-1],
                        )
                    )
            except (TypeError, ValueError, ZeroDivisionError):
                pass
        for cand in candidates_list:
            if not isinstance(cand, dict):
                continue
            d_pp = cand.get("prince_delta_pp")
            if d_pp is None and cand.get("prince_net_wins") is not None:
                n_p = _infer_prince_n(cand, base_prince_n)
                d_pp = 100.0 * float(cand["prince_net_wins"]) / max(1.0, n_p)
            if d_pp is not None:
                try:
                    screen_deltas_pp.append(float(d_pp))
                except (TypeError, ValueError):
                    pass

    # Fallback: check recent fast_screen rows in ledger for base_prince_wins bias if no cached_screen_report.json
    if not baseline_bias_reports and eff_ledger.is_file():
        for raw in reversed(eff_ledger.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]):
            try:
                rec = json.loads(raw)
            except Exception:
                continue
            if str(rec.get("record_type", "")).lower() != "fast_screen":
                continue
            cnts = rec.get("counts") if isinstance(rec.get("counts"), dict) else {}
            bpw = cnts.get("base_prince_wins")
            p_n = (rec.get("unassisted_official_wins", {}).get("Prince", {}) or {}).get("n_games", 18)
            if bpw is not None and p_n:
                bp_wr = float(bpw) / float(p_n)
                bias_pp = round((bp_wr - TRUE_PRINCE_BASELINE_WR) * 100.0, 2)
                baseline_bias_reports.append({
                    "screen": str(rec.get("wave_id", "")),
                    "cached_prince_wr_pct": round(bp_wr * 100.0, 1),
                    "true_prince_baseline_pct": round(TRUE_PRINCE_BASELINE_WR * 100.0, 1),
                    "bias_pp": bias_pp,
                })
                if abs(bias_pp) > 8.0:
                    findings.append(
                        _finding(
                            "SCREEN_CACHE_BASELINE_BIAS",
                            "WARN",
                            "STATISTICS",
                            f"Ledger screen `{rec.get('wave_id')}` Prince baseline {bp_wr*100:.1f}% ({bpw}/{p_n}) "
                            f"vs true {TRUE_PRINCE_BASELINE_WR*100:.1f}% ({bias_pp:+.1f}pp bias).",
                            hard_violation=False,
                            evidence=baseline_bias_reports[-1],
                        )
                    )
                break

    winners_curse = estimate_winners_curse_shrinkage(screen_deltas_pp)

    # (b) Recompute exact paired flips & seed-clustered CIs on latest virgin gate(s) + check PL-Elo sample size
    v_dirs = list(virgin_dirs) if virgin_dirs is not None else sorted(
        [p for p in runs_dir.glob("virgin_*") if p.is_dir() and (p / "eval_games.jsonl").is_file()],
        key=lambda p: (p / "eval_games.jsonl").stat().st_mtime,
        reverse=True,
    )[:2]

    virgin_checks: List[Dict[str, Any]] = []
    for vd in v_dirs:
        gpath = vd / "eval_games.jsonl"
        if not gpath.is_file():
            continue
        rows = []
        for raw in gpath.read_text(encoding="utf-8", errors="replace").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                rows.append(json.loads(raw))
            except json.JSONDecodeError:
                continue
        c_rows = [r for r in rows if r.get("arm") == "challenger"]
        h_rows = [r for r in rows if r.get("arm") == "champion"]
        stats_p = seed_clustered_paired_ci(c_rows, h_rows)
        stats_p["gate_dir"] = vd.name
        virgin_checks.append(stats_p)

        # Check eval_summary.json for unclustered n_seeds or underpowered PL-Elo (<120 games)
        sum_p = vd / "eval_summary.json"
        if sum_p.is_file():
            try:
                es = json.loads(sum_p.read_text(encoding="utf-8"))
                pg_ci = (es.get("promotion_gate") or {}).get("paired_ci") or {}
                rep_n_seeds = pg_ci.get("n_seeds")
                if rep_n_seeds is not None and stats_p["n_seed_clusters"] > 0 and int(rep_n_seeds) > stats_p["n_seed_clusters"]:
                    findings.append(
                        _finding(
                            "UNCLUSTERED_BOOTSTRAP_SEEDS",
                            "P1",
                            "STATISTICS",
                            f"Gate `{vd.name}` reported n_seeds={rep_n_seeds} > true unique map seeds={stats_p['n_seed_clusters']} "
                            f"(bootstrap was not clustered by map seed!).",
                            hard_violation=False,
                            evidence={"gate": vd.name, "reported_n_seeds": rep_n_seeds, "true_seed_clusters": stats_p["n_seed_clusters"]},
                        )
                    )
                h2h = es.get("fishtest_h2h") or {}
                if isinstance(h2h, dict) and h2h.get("elo_delta") is not None:
                    n_h2h = int(h2h.get("n_pairs", 0) or 0) * 2
                    if 0 < n_h2h < 120:
                        findings.append(
                            _finding(
                                "PL_ELO_UNDERPOWERED",
                                "WARN",
                                "STATISTICS",
                                f"Gate `{vd.name}` PL-Elo/H2H estimate ({h2h.get('elo_delta'):+.1f} Elo) uses only {n_h2h} games (<120 minimum for tight CI).",
                                hard_violation=False,
                                evidence={"gate": vd.name, "n_games": n_h2h, "elo_delta": h2h.get("elo_delta")},
                            )
                        )
            except Exception:
                pass

    return findings, {
        "baseline_bias_reports": baseline_bias_reports,
        "winners_curse": winners_curse,
        "virgin_gate_checks": virgin_checks,
    }


# ---------------------------------------------------------------------------
# 3. Taste Scorecard Reconciliation & Sealed Seeds (900001..900036) Untouched Check
# ---------------------------------------------------------------------------
def _text_mentions_sealed_seed(text: str) -> Optional[int]:
    for m in re.finditer(r"(?<!\d)(9000(?:0[1-9]|[12]\d|3[0-6]))(?!\d)", text):
        val = int(m.group(1))
        if SEALED_SEED_MIN <= val <= SEALED_SEED_MAX:
            return val
    return None


def audit_taste_and_sealed_seeds(
    repo_dir: Path,
    *,
    ledger_path: Optional[Path] = None,
    outcomes_path: Optional[Path] = None,
    candidates_path: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    findings: List[Dict[str, Any]] = []
    runs_dir = repo_dir / "runs"
    eff_ledger = ledger_path if ledger_path is not None else (runs_dir / "lab_velocity_ledger.jsonl")
    eff_outcomes = outcomes_path if outcomes_path is not None else (runs_dir / "taste_outcomes.jsonl")
    eff_cands = candidates_path if candidates_path is not None else (runs_dir / "candidates.jsonl")

    rec_report = reconcile_ledger_and_taste(eff_ledger, eff_outcomes)
    gap = int(rec_report.get("reconciliation_gap", 0) or 0)
    if gap > 0:
        findings.append(
            _finding(
                "TASTE_RECONCILIATION_GAP",
                "P1",
                "STATISTICS",
                f"Taste scorecard reconciliation gap is {gap:+d} ({rec_report['taste_outcomes']} outcomes vs "
                f"{rec_report['ledger_virgin_gates']} ledger virgin/rep gates). Run `python3 scripts/fc_taste.py backfill`.",
                hard_violation=False,
                evidence={"gap": gap, "ledger_virgin_gates": rec_report["ledger_virgin_gates"], "taste_outcomes": rec_report["taste_outcomes"]},
            )
        )

    # Check sealed seeds 900001..900036 untouched without explicit sealed_confirmed=True
    sealed_hits: List[Dict[str, Any]] = []
    for label, p in (("ledger", eff_ledger), ("candidates", eff_cands)):
        if not p.is_file():
            continue
        for lineno, raw in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            if bool(obj.get("sealed_confirmed")):
                continue
            check_fields = " ".join(
                str(obj.get(k, "")) for k in ("wave_id", "panel_id", "seed_panel", "candidate", "candidate_id")
            )
            hit = _text_mentions_sealed_seed(check_fields)
            if hit is not None:
                sealed_hits.append({"source": f"{label}:{lineno}", "seed": hit, "wave_id": obj.get("wave_id", obj.get("candidate_id"))})

    if sealed_hits:
        findings.append(
            _finding(
                "SEALED_SEEDS_CONTAMINATED",
                "P0",
                "STATISTICS",
                f"Unauthorized touch of sealed Deity seeds 900001..900036 detected: {sealed_hits[:3]}",
                hard_violation=True,
                evidence={"hits": sealed_hits[:10]},
            )
        )

    return findings, {
        "reconciliation_gap": gap,
        "ledger_virgin_gates": rec_report["ledger_virgin_gates"],
        "taste_outcomes": rec_report["taste_outcomes"],
        "sealed_seeds_untouched": len(sealed_hits) == 0,
        "sealed_hits": sealed_hits,
    }


# ---------------------------------------------------------------------------
# 4. Automated Training, Tensor & Tactical Invariant Audit (ZERO PyTorch!)
# ---------------------------------------------------------------------------
def _discover_latest_metrics_and_npz(repo_dir: Path) -> Tuple[Optional[Path], Optional[Path]]:
    """Co-select `metrics.json` and `.npz` from the SAME `iter_*` directory (never cross-iteration)."""
    online_dir = repo_dir / "runs" / "online_rl"
    if not online_dir.is_dir():
        return None, None
    m_files = [p for p in online_dir.glob("*/iter_*/metrics.json") if p.is_file()]
    if not m_files:
        return None, None
    m_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)

    def _pick_sibling_npz(iter_dir: Path) -> Optional[Path]:
        batch_p = iter_dir / "batch.npz"
        if batch_p.is_file():
            return batch_p
        npzs = [p for p in iter_dir.glob("*.npz") if p.is_file()]
        if not npzs:
            return None
        npzs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return npzs[0]

    # Prefer the newest iter_* directory that has BOTH metrics.json and a sibling .npz
    for mp in m_files:
        sib_npz = _pick_sibling_npz(mp.parent)
        if sib_npz is not None:
            return mp, sib_npz
    # Fallback: newest metrics.json with no cross-iteration npz mismatch
    return m_files[0], None


def _extract_top_level_num(data: Mapping[str, Any], *keys: str) -> Optional[float]:
    for k in keys:
        v = data.get(k)
        if v is not None and not isinstance(v, bool):
            try:
                fv = float(v)
                if math.isfinite(fv):
                    return fv
            except (TypeError, ValueError):
                continue
    return None


def _extract_metric_num(data: Mapping[str, Any], *keys: str) -> Optional[float]:
    containers: List[Mapping[str, Any]] = [data]
    if isinstance(data.get("offline_val"), Mapping):
        containers.append(data["offline_val"])
    if isinstance(data.get("last_epoch"), Mapping):
        containers.append(data["last_epoch"])
    for k in keys:
        for c in containers:
            v = c.get(k)
            if v is not None and not isinstance(v, bool):
                try:
                    fv = float(v)
                    if math.isfinite(fv):
                        return fv
                except (TypeError, ValueError):
                    continue
    return None


def audit_training_and_batch_invariants(
    repo_dir: Path,
    *,
    metrics_path: Optional[Path] = None,
    npz_path: Optional[Path] = None,
    tactical_stats: Optional[Mapping[str, Any]] = None,
    v_win_bound: Optional[float] = None,
    max_npz_sample_rows: int = 50000,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Inspect latest `runs/online_rl/*/iter_*/metrics.json` & sibling `.npz` batch with ZERO PyTorch.

    Checks all 4 P0 invariants:
      1. `PPO_STEP0_MISMATCH`: top-level `step0_approx_kl > 0.02` or `step0_clip_fraction > 0.20`
         while `mean_ema_kl < 0.02` (never shadowed by end-of-epoch `last_epoch.approx_kl`).
      2. `VALUE_SUPPORT_CLAMP`: `> 2%` of episode returns exceed effective `[v_win_min, v_win_max]`
         bounds (or `v_win_clamped_frac > 0.02`) OR held-out `val_explained_variance <= 0.05`
         (missing `val_ev` on pre-fix legacy runs downgraded to WARN/P1).
      3. `SUBSYSTEM_POINTER_BLINDNESS`: any spatial subsystem (`SUB 3/4/9/11`; non-spatial SUB 1
         excluded) has `< 50%` valid pointers (`0 <= cand_ptr < L_WORLD`) / spatial coords on
         non-HOLD rows OR explicit `K=64` overflow `> 5%`.
      4. `TACTICAL_DEGENERACY`: embarked land combat share `> 20%` OR avoidable ranged
         adjacent-step rate `> 20%`.
    """
    findings: List[Dict[str, Any]] = []
    if metrics_path is not None and npz_path is None:
        eff_metrics = metrics_path
        sib_batch = metrics_path.parent / "batch.npz"
        if sib_batch.is_file():
            eff_npz: Optional[Path] = sib_batch
        else:
            sibs = sorted(
                [p for p in metrics_path.parent.glob("*.npz") if p.is_file()],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            eff_npz = sibs[0] if sibs else None
    elif metrics_path is None and npz_path is not None:
        eff_npz = npz_path
        sib_m = npz_path.parent / "metrics.json"
        eff_metrics = sib_m if sib_m.is_file() else None
    elif metrics_path is not None and npz_path is not None:
        eff_metrics = metrics_path
        eff_npz = npz_path
    else:
        eff_metrics, eff_npz = _discover_latest_metrics_and_npz(repo_dir)

    telemetry: Dict[str, Any] = {
        "metrics_path": str(eff_metrics) if eff_metrics else None,
        "npz_path": str(eff_npz) if eff_npz else None,
        "ppo_check": {},
        "value_check": {},
        "spatial_subsystems": {},
        "tactical_check": {},
    }

    metrics_data: Dict[str, Any] = {}
    if eff_metrics is not None and eff_metrics.is_file():
        try:
            obj = json.loads(eff_metrics.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                metrics_data = obj
        except Exception:
            metrics_data = {}

    is_legacy_run = bool(metrics_data) and (
        "step0_approx_kl" not in metrics_data
        and "step0_clip_fraction" not in metrics_data
        and "v_win_min" not in metrics_data
        and "v_win_max" not in metrics_data
    )

    # 1. PPO_STEP0_MISMATCH — strictly top-level step0_approx_kl / step0_clip_fraction (NEVER last_epoch.approx_kl!)
    if metrics_data:
        step0_kl = _extract_top_level_num(metrics_data, "step0_approx_kl")
        step0_clip = _extract_top_level_num(metrics_data, "step0_clip_fraction", "step0_clip_frac")
        mean_ema_kl = _extract_metric_num(metrics_data, "mean_ema_kl", "ema_kl")
        telemetry["ppo_check"] = {
            "step0_approx_kl": step0_kl,
            "step0_clip_fraction": step0_clip,
            "approx_kl": step0_kl,
            "clip_fraction": step0_clip,
            "mean_ema_kl": mean_ema_kl,
            "last_epoch_approx_kl": _extract_top_level_num(metrics_data.get("last_epoch", {}) if isinstance(metrics_data.get("last_epoch"), Mapping) else {}, "approx_kl"),
            "legacy_step0_missing": (step0_kl is None and step0_clip is None),
        }
        if mean_ema_kl is not None and mean_ema_kl < 0.02:
            if (step0_kl is not None and step0_kl > 0.02) or (step0_clip is not None and step0_clip > 0.20):
                findings.append(
                    _finding(
                        "PPO_STEP0_MISMATCH",
                        "P0",
                        "PARADIGM",
                        f"PPO_STEP0_MISMATCH in `{eff_metrics}`: step0_approx_kl={step0_kl}, step0_clip_fraction={step0_clip} "
                        f"while mean_ema_kl={mean_ema_kl} (<0.02) — temperature/logp/plan parity bug!",
                        hard_violation=True,
                        evidence=telemetry["ppo_check"],
                    )
                )

    # 2. VALUE_SUPPORT_CLAMP (held-out val_explained_variance + returns exceeding effective [v_win_min, v_win_max])
    val_ev = _extract_metric_num(
        metrics_data,
        "val_explained_variance",
        "val_ev",
        "heldout_val_ev",
        "heldout_explained_variance",
    ) if metrics_data else None
    logged_v_bound = _extract_metric_num(metrics_data, "v_win_bound", "value_support_max") if metrics_data else None
    v_win_min_m = _extract_metric_num(metrics_data, "v_win_min") if metrics_data else None
    v_win_max_m = _extract_metric_num(metrics_data, "v_win_max") if metrics_data else None
    v_win_clamped_m = _extract_metric_num(metrics_data, "v_win_clamped_frac") if metrics_data else None
    if v_win_min_m is not None or v_win_max_m is not None:
        eff_v_lo = float(v_win_min_m) if v_win_min_m is not None else -1.0
        eff_v_hi = float(v_win_max_m) if v_win_max_m is not None else 3.3
    elif logged_v_bound is not None:
        eff_v_lo = -float(logged_v_bound)
        eff_v_hi = float(logged_v_bound)
    elif v_win_bound is not None:
        eff_v_lo = -float(v_win_bound)
        eff_v_hi = float(v_win_bound)
    elif is_legacy_run:
        eff_v_lo = -1.25
        eff_v_hi = 1.25
    else:
        eff_v_lo = -1.0
        eff_v_hi = 3.3
    ret_exceed_frac: Optional[float] = None
    ret_min: Optional[float] = None
    ret_max: Optional[float] = None

    if eff_npz is not None and eff_npz.is_file() and np is not None:
        try:
            with np.load(str(eff_npz), allow_pickle=False) as z:
                if "returns" in z.files:
                    ret = z["returns"]
                    if ret.size > max_npz_sample_rows:
                        step = max(1, ret.size // max_npz_sample_rows)
                        ret = ret[::step]
                    ret_f = ret.astype(np.float64, copy=False)
                    if ret_f.size > 0:
                        ret_min = round(float(np.min(ret_f)), 4)
                        ret_max = round(float(np.max(ret_f)), 4)
                        ret_exceed_frac = round(float(np.mean((ret_f < eff_v_lo) | (ret_f > eff_v_hi))), 4)

                # 3. SUBSYSTEM_POINTER_BLINDNESS (spatial SUB 3, 4, 9, 11 only — non-spatial SUB 1 excluded!)
                # CivFullControlNet.h:95 defines NON_SPATIAL_REL_VAL = 9999; (0, 0) is a valid self-tile coord.
                if all(k in z.files for k in ("sub_id", "cand_mask", "cand_ptr", "cand_rel_qr")):
                    sub_id = z["sub_id"]
                    n_rows = int(sub_id.shape[0])
                    if n_rows > max_npz_sample_rows:
                        sl = slice(0, n_rows, max(1, n_rows // max_npz_sample_rows))
                    else:
                        sl = slice(None)
                    sub_s = sub_id[sl]
                    cm_s = z["cand_mask"][sl].astype(bool, copy=False)
                    cp_s = z["cand_ptr"][sl]
                    qr_s = z["cand_rel_qr"][sl]
                    l_world = int(z["world_mask"].shape[1]) if "world_mask" in z.files and z["world_mask"].ndim >= 2 else 64
                    explicit_trunc_arr = None
                    for tk in ("cand_truncated", "k64_overflow", "cand_overflow"):
                        if tk in z.files:
                            explicit_trunc_arr = z[tk][sl].astype(bool, copy=False)
                            break

                    blind_subs: List[str] = []
                    trunc_subs: List[str] = []
                    for sid in SPATIAL_SUBSYSTEMS:
                        m = (sub_s == sid)
                        cnt = int(np.sum(m))
                        if cnt < 20:
                            continue
                        cm_i = cm_s[m]
                        cp_i = cp_s[m]
                        qr_i = qr_s[m]
                        # Evaluate spatial coverage on non-HOLD rows (decisions with >1 candidate) when present
                        non_hold = np.sum(cm_i, axis=1) > 1
                        if int(np.sum(non_hold)) >= 20:
                            cm_eval = cm_i[non_hold]
                            cp_eval = cp_i[non_hold]
                            qr_eval = qr_i[non_hold]
                        else:
                            cm_eval = cm_i
                            cp_eval = cp_i
                            qr_eval = qr_i
                        has_ptr = np.any((cp_eval >= 0) & (cp_eval < l_world) & cm_eval, axis=1)
                        has_qr = np.any((np.abs(qr_eval[:, :, 0]) < 9000) & (np.abs(qr_eval[:, :, 1]) < 9000) & cm_eval, axis=1)
                        valid_spatial = has_ptr | has_qr
                        ptr_frac = round(float(np.mean(has_ptr)), 4)
                        qr_frac = round(float(np.mean(has_qr)), 4)
                        spatial_frac = round(float(np.mean(valid_spatial)), 4)
                        k64_occ = round(float(np.mean(cm_i[:, -1])), 4) if cm_i.shape[1] >= 64 else 0.0
                        k64_overflow = (
                            round(float(np.mean(explicit_trunc_arr[m])), 4)
                            if explicit_trunc_arr is not None
                            else None
                        )
                        telemetry["spatial_subsystems"][str(sid)] = {
                            "n": cnt,
                            "n_non_hold": int(cm_eval.shape[0]),
                            "l_world": l_world,
                            "valid_ptr_frac": ptr_frac,
                            "nonzero_qr_frac": qr_frac,
                            "valid_spatial_frac": spatial_frac,
                            "k64_occupancy_frac": k64_occ,
                            "k64_overflow_frac": k64_overflow,
                        }
                        if spatial_frac < 0.50:
                            blind_subs.append(f"SUB{sid}(spatial={spatial_frac*100:.1f}%,ptr={ptr_frac*100:.1f}%,qr={qr_frac*100:.1f}%)")
                        if k64_overflow is not None and k64_overflow > 0.05:
                            trunc_subs.append(f"SUB{sid}(k64_overflow={k64_overflow*100:.2f}%)")

                    if blind_subs or trunc_subs:
                        parts = []
                        if blind_subs:
                            parts.append("blind_spatial(<50%): " + ", ".join(blind_subs))
                        if trunc_subs:
                            parts.append("K=64_overflow(>5%): " + ", ".join(trunc_subs))
                        findings.append(
                            _finding(
                                "SUBSYSTEM_POINTER_BLINDNESS",
                                "P0",
                                "SYSTEMS",
                                f"SUBSYSTEM_POINTER_BLINDNESS in `{eff_npz}`: " + " | ".join(parts),
                                hard_violation=True,
                                evidence={"spatial_subsystems": telemetry["spatial_subsystems"], "blind": blind_subs, "truncated": trunc_subs},
                            )
                        )
        except Exception as exc:
            telemetry["npz_error"] = str(exc)
            findings.append(
                _finding(
                    "CORRUPT_OR_UNREADABLE_NPZ",
                    "P1",
                    "SYSTEMS",
                    f"Failed to read/parse NPZ batch `{eff_npz}`: {exc}",
                    hard_violation=False,
                    evidence={"npz_path": str(eff_npz), "error": str(exc)},
                )
            )

    eff_clamped_frac = v_win_clamped_m if v_win_clamped_m is not None else ret_exceed_frac
    telemetry["value_check"] = {
        "val_explained_variance": val_ev,
        "v_win_min": eff_v_lo,
        "v_win_max": eff_v_hi,
        "v_win_clamped_frac": v_win_clamped_m,
        "returns_exceed_bound_frac": ret_exceed_frac,
        "effective_clamped_frac": eff_clamped_frac,
        "returns_min": ret_min,
        "returns_max": ret_max,
        "is_legacy_run": is_legacy_run,
    }
    clamp_reasons: List[str] = []
    if eff_clamped_frac is not None and eff_clamped_frac > 0.02:
        clamp_reasons.append(
            f"{eff_clamped_frac*100:.1f}% of returns exceed V_win=[{eff_v_lo}, {eff_v_hi}] (>2.0%) "
            f"[min={ret_min}, max={ret_max}]"
        )
    if metrics_data:
        if val_ev is not None and val_ev <= 0.05:
            clamp_reasons.append(f"held-out val_explained_variance={val_ev} (<=0.05)")
        elif val_ev is None:
            if is_legacy_run:
                findings.append(
                    _finding(
                        "MISSING_VAL_EV_LEGACY",
                        "WARN",
                        "PARADIGM",
                        f"Pre-fix legacy run `{eff_metrics}` has no held-out val_explained_variance logged (downgraded from P0).",
                        hard_violation=False,
                        evidence=telemetry["value_check"],
                    )
                )
            else:
                clamp_reasons.append("held-out val_explained_variance=None (missing on post-fix run)")
    if clamp_reasons:
        findings.append(
            _finding(
                "VALUE_SUPPORT_CLAMP",
                "P0",
                "PARADIGM",
                "VALUE_SUPPORT_CLAMP: " + "; ".join(clamp_reasons),
                hard_violation=True,
                evidence=telemetry["value_check"],
            )
        )

    # 4. TACTICAL_DEGENERACY (embarked land combat > 20% OR avoidable ranged adjacent-step > 20%)
    t_src: Dict[str, Any] = {}
    if tactical_stats:
        t_src.update(tactical_stats)
    elif metrics_data:
        for k in (
            "embarked_land_combat_share",
            "embarked_combat_share",
            "avoidable_ranged_adjacent_step_rate",
            "ranged_adjacent_step_rate",
        ):
            v = _extract_metric_num(metrics_data, k)
            if v is not None:
                t_src[k] = v

    embarked_share = _extract_metric_num(t_src, "embarked_land_combat_share", "embarked_combat_share")
    ranged_adj_rate = _extract_metric_num(t_src, "avoidable_ranged_adjacent_step_rate", "ranged_adjacent_step_rate")
    telemetry["tactical_check"] = {
        "embarked_land_combat_share": embarked_share,
        "avoidable_ranged_adjacent_step_rate": ranged_adj_rate,
    }
    tac_reasons: List[str] = []
    if embarked_share is not None and embarked_share > 0.20:
        tac_reasons.append(f"embarked_land_combat_share={embarked_share*100:.1f}% (>20%)")
    if ranged_adj_rate is not None and ranged_adj_rate > 0.20:
        tac_reasons.append(f"avoidable_ranged_adjacent_step_rate={ranged_adj_rate*100:.1f}% (>20%)")
    if tac_reasons:
        findings.append(
            _finding(
                "TACTICAL_DEGENERACY",
                "P0",
                "GAMEPLAY",
                "TACTICAL_DEGENERACY: " + "; ".join(tac_reasons),
                hard_violation=True,
                evidence=telemetry["tactical_check"],
            )
        )

    return findings, telemetry


def run_referee_audit(
    repo_dir: Path,
    *,
    out_md_path: Optional[Path] = None,
    ledger_path: Optional[Path] = None,
    outcomes_path: Optional[Path] = None,
    actions_path: Optional[Path] = None,
    diff_text: Optional[str] = None,
    metrics_path: Optional[Path] = None,
    npz_path: Optional[Path] = None,
    tactical_stats: Optional[Mapping[str, Any]] = None,
    open_p0_actions: bool = False,
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    """Run all 4 independent Referee audits, write `runs/referee_audit_latest.md`, and optionally open P0 blockers."""
    now_ts = time.time() if now_ts is None else float(now_ts)
    ts_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_ts))
    eff_out = out_md_path if out_md_path is not None else (repo_dir / "runs" / "referee_audit_latest.md")
    eff_actions = actions_path if actions_path is not None else (repo_dir / "runs" / "redteam_actions.jsonl")

    f_rules, d_rules = audit_cpp_policy_rules_parity(repo_dir, diff_text=diff_text)
    f_stats, d_stats = audit_statistical_integrity(repo_dir, ledger_path=ledger_path)
    f_taste, d_taste = audit_taste_and_sealed_seeds(repo_dir, ledger_path=ledger_path, outcomes_path=outcomes_path)
    f_inv, d_inv = audit_training_and_batch_invariants(
        repo_dir,
        metrics_path=metrics_path,
        npz_path=npz_path,
        tactical_stats=tactical_stats,
    )

    all_findings = f_rules + f_stats + f_taste + f_inv
    hard_violations = [f for f in all_findings if f.get("hard_violation")]
    p0_findings = [f for f in all_findings if str(f.get("severity", "")).upper() == "P0"]

    opened_actions: List[Dict[str, Any]] = []
    if open_p0_actions and p0_findings:
        for f in p0_findings:
            cat = f["category"] if f["category"] in ("SYSTEMS", "PARADIGM", "GAMEPLAY") else "SYSTEMS"
            act = open_redteam_action(
                eff_actions,
                source="referee_audit",
                priority="P0",
                category=cat,
                finding=f"[{f['code']}] {f['message']}",
                source_ref=str(eff_out),
                waves_at_open=int(d_taste.get("ledger_virgin_gates", 0) or 0),
                now_ts=now_ts,
            )
            opened_actions.append(act)

    verdict = "FAIL_HARD_VIOLATION" if hard_violations else ("WARN" if all_findings else "PASS")
    lines = [
        f"# Independent Referee Audit Report ({ts_utc})",
        f"- **Verdict:** **`{verdict}`** | Hard/P0 violations: `{len(hard_violations)}` | Total findings: `{len(all_findings)}`",
        f"- **Sealed Seeds (`900001..900036`):** `{'UNTOUCHED' if d_taste['sealed_seeds_untouched'] else 'CONTAMINATED!'}` | "
        f"**Taste Reconciliation Gap:** `{d_taste['reconciliation_gap']:+d}` ({d_taste['taste_outcomes']}/{d_taste['ledger_virgin_gates']})",
        f"- **cpp/policy/ Diff Scan:** `{d_rules['added_lines_scanned']}` added lines | "
        f"Category-C hits=`{d_rules['category_c_hits']}` | Standard-speed hits=`{d_rules['standard_speed_hits']}`",
        "",
        "## Findings",
    ]
    if all_findings:
        for f in all_findings:
            tag = "HARD-P0" if f["hard_violation"] else f["severity"]
            lines.append(f"- **[{tag}/{f['category']}] `{f['code']}`**: {f['message']}")
    else:
        lines.append("- None — all statistical, rules-parity, and training/tensor/tactical invariants passed.")

    lines.extend([
        "",
        "## Training, Tensor & Tactical Invariant Telemetry (Zero-PyTorch)",
        f"- Metrics file: `{d_inv.get('metrics_path')}`",
        f"- NPZ batch: `{d_inv.get('npz_path')}`",
        f"- PPO step-0 parity: `{d_inv.get('ppo_check')}`",
        f"- Value calibration / support: `{d_inv.get('value_check')}`",
        f"- Spatial subsystems (`SUB 3/4/9/11`): `{d_inv.get('spatial_subsystems')}`",
        f"- Tactical degeneracy: `{d_inv.get('tactical_check')}`",
        "",
        "## Statistical Integrity & Winner's Curse Shrinkage",
        f"- Screen cache baseline bias vs true 42.6% Prince: `{d_stats.get('baseline_bias_reports')}`",
        f"- Winner's Curse shrinkage: `{d_stats.get('winners_curse')}`",
        f"- Seed-clustered virgin gate checks: `{d_stats.get('virgin_gate_checks')}`",
    ])
    _atomic_write_text(eff_out, "\n".join(lines) + "\n")

    return {
        "timestamp_utc": ts_utc,
        "verdict": verdict,
        "exit_code": 2 if hard_violations else 0,
        "hard_violations": hard_violations,
        "p0_findings": p0_findings,
        "findings": all_findings,
        "opened_actions": opened_actions,
        "report_md": str(eff_out),
        "sections": {
            "rules_parity": d_rules,
            "statistics": d_stats,
            "taste_and_sealed": d_taste,
            "training_invariants": d_inv,
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Independent Referee: Statistics, Eval, Vanilla-BNW Rules-Parity & Training/Tensor/Tactical Auditor"
    )
    ap.add_argument("--repo-dir", type=Path, default=REPO_ROOT)
    ap.add_argument("--out-md", type=Path, default=None)
    ap.add_argument("--ledger", type=Path, default=None)
    ap.add_argument("--outcomes", type=Path, default=None)
    ap.add_argument("--actions", type=Path, default=None)
    ap.add_argument("--metrics", type=Path, default=None, help="Optional explicit metrics.json path")
    ap.add_argument("--npz", type=Path, default=None, help="Optional explicit .npz batch path")
    ap.add_argument("--open-p0-actions", action="store_true", help="Append P0 violations to runs/redteam_actions.jsonl")
    ap.add_argument("--json", dest="as_json", action="store_true")
    args = ap.parse_args(argv)

    res = run_referee_audit(
        args.repo_dir,
        out_md_path=args.out_md,
        ledger_path=args.ledger,
        outcomes_path=args.outcomes,
        actions_path=args.actions,
        metrics_path=args.metrics,
        npz_path=args.npz,
        open_p0_actions=args.open_p0_actions,
    )
    if args.as_json:
        print(json.dumps(res, indent=2))
    else:
        codes = [f["code"] for f in res["findings"]]
        print(
            f"[fc_referee_audit] verdict={res['verdict']} hard_p0={len(res['hard_violations'])} "
            f"total_findings={len(res['findings'])} codes={codes} report={res['report_md']}"
        )
    return int(res["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
