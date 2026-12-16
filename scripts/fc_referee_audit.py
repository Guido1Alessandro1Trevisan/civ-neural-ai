#!/usr/bin/env python3
"""Synchronous Inline Verifier & 4 Architectural Ceiling Detectors (`scripts/fc_referee_audit.py`).

Zero-PyTorch inline verifier invoked at build, train, and eval time. Exits with code `2`
on ANY P0 hard violation (`0` if clean) with ZERO comment-tag bypasses.

Hard Invariants (P0 -> exit 2):
  - Vanilla BNW rules parity (`cpp/policy/` diff: NO Category-C bans/whitelists/cooldowns; NO bypass).
  - Sealed seed isolation (`900001..900036` untouched unless `sealed_confirmed=True`).
  - Strict FoW & engine pinning (`cp_leak == 0`, paired challenger/champion `engine_sha256` match).
  - Training/Tensor/Tactical: `PPO_STEP0_MISMATCH`, `VALUE_SUPPORT_CLAMP`, `SUBSYSTEM_POINTER_BLINDNESS`, `TACTICAL_DEGENERACY`.

4 Architectural Ceiling Detectors (`ceiling_breaches` -> Pull-Based Stack-Escalation Council):
  1. `ENTITY_OVERFLOW_CEILING`: entity truncation >25% or enemy unit overflow >10% at L<=64 -> `v26_varlen`.
  2. `MEMORY_HORIZON_CEILING`: `bptt_len == 1` or `mem_gru_grad_norm < 1e-7` -> R2D2 recurrent BPTT (`K=8/16/32`).
  3. `CRITIC_RANKING_CEILING`: held-out `val_cf_pairwise_acc < 0.55` or `val_EV < 0.05` -> critic upgrade.
  4. `FOW_SEARCH_CEILING`: FoW search leak (`cp_leak > 0`) or unverified search-eval mismatch -> P0 HARD BLOCK.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # type: ignore

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fc_lab_coord import read_jsonl, write_text_atomic
from fc_eval import audit_leak_count, invalid_eval_row

REPO_ROOT = Path(__file__).resolve().parents[1]
SEALED_SEED_MIN, SEALED_SEED_MAX = 900001, 900036
SPATIAL_SUBSYSTEMS: Tuple[int, ...] = (3, 4, 9, 11)

_ESTIMATE_END_TURN_SCALE_RE = re.compile(r"\b(?:getEstimateEndTurn|estEndTurn|estimateEndTurn)\b[^;]*?/\s*500(?:\.0f?)?\b", re.IGNORECASE)
_CATEGORY_C_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("strategic_ban_macro", re.compile(r"\b(BAN_|FORBID_|BLOCK_WONDER|SETTLER_BAN|DISABLE_DOW|BLACKLIST_)", re.IGNORECASE)),
    ("strategic_whitelist", re.compile(r"\b(WHITELIST_|FORCE_APOLLO|FORCE_SETTLER|FORCE_TECH|HARDCODE_BUILD_ORDER)", re.IGNORECASE)),
    ("strategic_cooldown", re.compile(r"(?:\b|_)(?:DOW|SETTLER|WAR(?:_DEC(?:LARATION)?)?|WONDER)_COOLDOWN(?:\b|_)", re.IGNORECASE)),
    ("turn_gated_strategic_ban", re.compile(r"if\s*\([^)]*\bturn\s*[<>]=?\s*\d+[^)]*\)\s*(?:return\s+false|continue|.*(?:ban|forbid|skip_dow|block_settler))", re.IGNORECASE)),
)
_STANDARD_SPEED_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("max_turns_500", re.compile(r"\b(?:MAX_TURNS|TURN_LIMIT|END_TURN)\s*[:=]\s*500\b|\bturn\s*[<>]=?\s*500\b|/\s*500\.0f?\b")),
    ("standard_peace_15t", re.compile(r"\bPEACE_(?:TREATY_)?TURNS\s*[:=]\s*15\b")),
    ("standard_deal_30t", re.compile(r"\b(?:DEAL|TRADE|LUXURY)_(?:DURATION|TURNS)\s*[:=]\s*30\b")),
)


def comparable_mutation_traces(clean, mutated, mutation_turn, last_turn, first_diff):
    """Require both traces through the window and identical inputs/actions through mutation.

    A later visible-world change can legitimately change the number of actions.
    A candidate or action change before a world change is never sufficient proof.
    """
    required = set(range(mutation_turn, last_turn + 1))
    turns = [[int(d.turn) for d in trace] for trace in (clean, mutated)]
    if not all(required.issubset(ts) for ts in turns):
        return False
    if [t for t in turns[0] if t <= mutation_turn] != [t for t in turns[1] if t <= mutation_turn]:
        return False
    if first_diff is None:
        return turns[0] == turns[1]
    i = first_diff["idx"]
    return (first_diff["world_equal"] is False and 0 <= i < min(map(len, turns))
            and min(ts[i] for ts in turns) > mutation_turn)


def validate_matched_panel(arms, expected_seeds, expected_engine):
    """Validate one audited official King outcome per opening and identical paired context."""
    expected = sorted(expected_seeds)
    if not expected or len(arms) < 2 or len(expected) != len(set(expected)):
        raise ValueError("Incomplete paired panel")
    keys = ("seed", "map", "engine_hash", "db_hash", "lua_hash", "seat", "major_civs",
            "major_leaders", "difficulty", "seat_civ", "seat_leader")
    reference = None
    for name, rows in arms.items():
        if [r["seed"] for r in rows] != expected:
            raise ValueError(f"{name}: duplicate, missing or unexpected seed")
        for r in rows:
            if not (r["engine_hash"] == expected_engine and r["difficulty"] == "king"
                    and r["rc"] == r["cp_leak"] == r["unhandled"] == 0
                    and r["missing_audit"] is False and r["neural_ownership_pct"] == 100
                    and r["official_ended"] is True and isinstance(r["official_win"], bool)):
                raise ValueError(f"{name}: invalid game on {r['seed']}")
        identities = [tuple(r[k] for k in keys) for r in rows]
        if reference is not None and identities != reference:
            raise ValueError(f"{name}: mismatched opening or build")
        reference = identities


def _finding(code: str, severity: str, category: str, message: str, *, hard_violation: bool = False, evidence: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {"code": code, "severity": severity, "category": category, "hard_violation": bool(hard_violation), "message": message, "evidence": evidence or {}}

def _ceiling(code: str, message: str, recommended_upgrade: str, *, hard_violation: bool = False, evidence: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {"code": code, "severity": "P0" if hard_violation else "CEILING", "hard_violation": bool(hard_violation), "trigger_council": True, "message": message, "recommended_upgrade": recommended_upgrade, "evidence": evidence or {}}

def _extract_top_num(data: Mapping[str, Any], *keys: str) -> Optional[float]:
    for k in keys:
        v = data.get(k)
        if v is not None and not isinstance(v, bool):
            try:
                fv = float(v)
                if math.isfinite(fv):
                    return fv
            except (TypeError, ValueError, OverflowError):
                continue
    return None

def _extract_num(data: Mapping[str, Any], *keys: str) -> Optional[float]:
    containers: List[Mapping[str, Any]] = [data] + [data[s] for s in ("offline_val", "last_epoch", "search_telemetry", "entity_telemetry", "memory_telemetry") if isinstance(data.get(s), Mapping)]
    for k in keys:
        for c in containers:
            fv = _extract_top_num(c, k)
            if fv is not None:
                return fv
    return None


# --- 1. Vanilla BNW Rules-Parity Check (ZERO comment bypasses) ---
def audit_cpp_policy_rules_parity(repo_dir: Path, *, diff_text: Optional[str] = None, policy_dir: Optional[Path] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    findings: List[Dict[str, Any]] = []
    if diff_text is None:
        diff_text = ""
        if (repo_dir / ".git").exists():
            try:
                res = subprocess.run(["git", "-C", str(repo_dir), "diff", "HEAD", "--", "cpp/policy/", "cpp/path2_staged/"], capture_output=True, text=True, timeout=15, check=False)
                if res.returncode == 0:
                    diff_text = res.stdout or ""
            except (subprocess.TimeoutExpired, OSError):
                pass
    added_lines: List[Tuple[str, str]] = []
    cur_file = "cpp/policy/"
    for line in (diff_text or "").splitlines():
        if line.startswith("+++ b/"):
            cur_file = line[6:].strip()
        elif line.startswith("+") and not line.startswith("+++"):
            added_lines.append((cur_file, line[1:]))

    # Diff-only checks miss inherited rules and symlinks in staged builds.
    directory = policy_dir or repo_dir / "cpp/policy"
    headers = sorted(directory.glob("CivFullControl*.h"))
    if policy_dir is not None and not headers:
        raise ValueError(f"No policy headers in {policy_dir}")
    n_added = len(added_lines)
    for header in headers:
        added_lines.extend((str(header), line) for line in header.read_text().splitlines())

    cat_c_hits, std_speed_hits = [], []
    for fname, code_line in added_lines:
        stripped = code_line.strip()
        if stripped.startswith("//"):
            continue
        # Category-C check has ZERO comment bypass (APPROVED_CATEGORY_C removed).
        for pname, pat in _CATEGORY_C_PATTERNS:
            if pat.search(code_line):
                cat_c_hits.append({"file": fname, "rule": pname, "line": stripped[:160]})
                break
        if "QUICK_SPEED_SCALED" not in code_line:
            for pname, pat in _STANDARD_SPEED_PATTERNS:
                if pname == "max_turns_500" and _ESTIMATE_END_TURN_SCALE_RE.search(code_line):
                    continue
                if pat.search(code_line):
                    std_speed_hits.append({"file": fname, "rule": pname, "line": stripped[:160]})
                    break

    if cat_c_hits:
        findings.append(_finding("CATEGORY_C_STRATEGIC_OVERRIDE", "P0", "RULES_PARITY", f"Detected {len(cat_c_hits)} Category-C strategic override(s) in policy headers: {cat_c_hits[0]['file']} ({cat_c_hits[0]['rule']})", hard_violation=True, evidence={"hits": cat_c_hits[:10]}))
    if std_speed_hits:
        findings.append(_finding("STANDARD_SPEED_CONSTANT_IN_QUICK", "P1", "RULES_PARITY", f"Detected {len(std_speed_hits)} Standard-speed constant(s) in policy headers: {std_speed_hits[0]['file']} ({std_speed_hits[0]['rule']})", hard_violation=False, evidence={"hits": std_speed_hits[:10]}))
    return findings, {"added_lines_scanned": n_added, "header_lines_scanned": len(added_lines) - n_added, "category_c_hits": len(cat_c_hits), "standard_speed_hits": len(std_speed_hits)}


# --- 2. Sealed Seed Isolation, cp_leak == 0, & engine_sha256 Match ---
def _text_mentions_sealed_seed(text: str) -> Optional[int]:
    for m in re.finditer(r"(?<!\d)(9000(?:0[1-9]|[12]\d|3[0-6]))(?!\d)", text):
        val = int(m.group(1))
        if SEALED_SEED_MIN <= val <= SEALED_SEED_MAX:
            return val
    return None


def audit_sealed_seeds_and_eval(
    repo_dir: Path, *, ledger_path: Optional[Path] = None, candidates_path: Optional[Path] = None,
    experiments_path: Optional[Path] = None, eval_jsonl_path: Optional[Path] = None, expected_engine_sha: str = "",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    findings: List[Dict[str, Any]] = []
    runs = repo_dir / "runs"
    sealed_hits: List[Dict[str, Any]] = []
    for label, p in (
        ("ledger", ledger_path or (runs / "lab_velocity_ledger.jsonl")),
        ("candidates", candidates_path or (runs / "candidates.jsonl")),
        ("experiments", experiments_path or (runs / "experiments.jsonl")),
    ):
        for lineno, obj in enumerate(read_jsonl(p), start=1):
            if bool(obj.get("sealed_confirmed")):
                continue
            fields = " ".join(str(obj.get(k, "")) for k in ("wave_id", "panel_id", "seed_panel", "candidate", "candidate_id", "exp_id"))
            hit = _text_mentions_sealed_seed(fields)
            if hit is not None:
                sealed_hits.append({"source": f"{label}:{lineno}", "seed": hit})

    eval_files = []
    if eval_jsonl_path is not None:
        if eval_jsonl_path.is_file():
            eval_files.append(eval_jsonl_path)
        else:
            findings.append(_finding("MISSING_EVAL_FILE", "P0", "INTEGRITY",
                                     f"Requested evaluation missing: {eval_jsonl_path}", hard_violation=True))
    elif runs.is_dir():
        # Keep the legacy sample and independently cover every arm of the
        # newest arbitration panel. A recovery shard cannot displace its control.
        legacy = [p for pattern in ("virgin_*/eval_games.jsonl", "arch_factorial_*/eval/*/eval_games.jsonl")
                  for p in runs.glob(pattern) if p.is_file()]
        eval_files = sorted(legacy, key=lambda p: p.stat().st_mtime_ns, reverse=True)[:4]
        panels = [p for p in runs.glob("arb*/**/eval_*/eval_games.jsonl") if p.is_file()]
        if panels:
            newest = max(panels, key=lambda p: p.stat().st_mtime_ns).parent.parent
            eval_files.extend(sorted(p for p in panels if p.parent.parent == newest))
    cp_leak_rows, sha_mismatches = 0, []
    invalid_rows = 0
    for ef in eval_files:
        arm_shas: Dict[str, set[str]] = {}
        for lineno, r in enumerate(read_jsonl(ef), start=1):
            seed = r.get("seed")
            if isinstance(seed, int) and SEALED_SEED_MIN <= seed <= SEALED_SEED_MAX and not bool(r.get("sealed_confirmed")):
                sealed_hits.append({"source": f"{ef.name}:{lineno}", "seed": seed})
            if invalid_eval_row(r):
                invalid_rows += 1
            if audit_leak_count(r) > 0:
                cp_leak_rows += 1
            sha = str(r.get("engine_hash") or r.get("engine_sha256") or "").strip()
            arm = str(r.get("arm", "challenger") or "challenger").strip()
            if sha:
                arm_shas.setdefault(arm, set()).add(sha)
                if expected_engine_sha and sha != expected_engine_sha:
                    sha_mismatches.append({"file": str(ef), "arm": arm, "got": sha, "expected": expected_engine_sha})
        if "challenger" in arm_shas and "champion" in arm_shas and arm_shas["challenger"] != arm_shas["champion"]:
            sha_mismatches.append({"file": str(ef), "challenger_shas": sorted(arm_shas["challenger"]), "champion_shas": sorted(arm_shas["champion"])})

    if invalid_rows:
        findings.append(_finding(
            "INVALID_EVAL_AUDIT", "P0", "INTEGRITY",
            f"{invalid_rows} attempted game(s) failed or lack a valid ownership audit",
            hard_violation=True, evidence={"invalid_rows": invalid_rows},
        ))
    if sealed_hits:
        findings.append(_finding("SEALED_SEEDS_CONTAMINATED", "P0", "INTEGRITY", f"Unauthorized touch of sealed Deity seeds 900001..900036: {sealed_hits[:3]}", hard_violation=True, evidence={"hits": sealed_hits[:10]}))
    if sha_mismatches:
        findings.append(_finding("ENGINE_SHA_MISMATCH", "P0", "INTEGRITY", f"Engine SHA256 mismatch: {sha_mismatches[:2]}", hard_violation=True, evidence={"mismatches": sha_mismatches[:5]}))
    if not eval_files:
        findings.append(_finding("NO_EVAL_FILES_DISCOVERED", "WARN", "INTEGRITY", "No eval_games.jsonl files discovered; sealed-seed and engine-parity eval checks were unchecked.", hard_violation=False))
    sealed_status: Any = False if sealed_hits else ("unchecked" if not eval_files else True)
    return findings, {"sealed_seeds_untouched": sealed_status, "eval_files_checked": len(eval_files), "eval_files": [str(p) for p in eval_files], "sealed_hits": sealed_hits, "eval_cp_leak_rows": cp_leak_rows, "invalid_eval_rows": invalid_rows, "engine_sha_mismatches": sha_mismatches}


# --- 3. Training/Batch Invariants + 4 Architectural Ceiling Detectors ---
def _discover_latest_metrics_and_npz(repo_dir: Path) -> Tuple[Optional[Path], Optional[Path]]:
    runs_dir = repo_dir / "runs"
    if not runs_dir.is_dir():
        return None, None
    patterns = ("online_rl/*/iter_*/metrics.json", "arch_factorial_*/train/*/iter_*/metrics.json",
                "v*_*/rl_*/iter_*/metrics.json", "arb*/rl/iter_*/metrics.json")
    candidates = (p for pattern in patterns for p in runs_dir.glob(pattern) if p.is_file())
    mp = max(candidates, key=lambda p: p.stat().st_mtime_ns, default=None)
    if mp is None:
        return None, None
    sibling = mp.parent / "batch.npz"
    if sibling.is_file():
        return mp, sibling
    # The controller archives distributed learners' batches separately by arm and iteration.
    arm = mp.parent.parent
    iteration = mp.parent.name.removeprefix("iter_")
    if arm.name.startswith("rl_") and iteration.isdecimal():
        archived = arm.parent / "audit" / f"{arm.name[3:]}{int(iteration)}.npz"
        if archived.is_file():
            return mp, archived
    # Never substitute an older run's metrics because the latest batch was pruned.
    return mp, max(mp.parent.glob("*.npz"), key=lambda p: p.stat().st_mtime_ns, default=None)


def detect_architectural_ceilings(metrics_data: Mapping[str, Any], *, npz_stats: Optional[Mapping[str, Any]] = None, eval_cp_leak_rows: int = 0) -> List[Dict[str, Any]]:
    """Evaluate all 4 Architectural Ceiling Detectors and return structured `ceiling_breaches`."""
    breaches: List[Dict[str, Any]] = []
    ns = npz_stats or {}

    # 1. ENTITY_OVERFLOW_CEILING
    l_world = _extract_num(metrics_data, "l_world", "max_world_entities")
    if l_world is None and ns.get("l_world") is not None:
        l_world = float(ns["l_world"])
    ent_ov = _extract_num(metrics_data, "entity_overflow_rate", "world_truncation_rate", "world_entity_overflow_rate")
    if ent_ov is None and ns.get("entity_overflow_rate") is not None:
        ent_ov = float(ns["entity_overflow_rate"])
    enemy_ov = _extract_num(metrics_data, "enemy_unit_overflow_rate", "enemy_overflow_rate")
    if enemy_ov is None and ns.get("enemy_unit_overflow_rate") is not None:
        enemy_ov = float(ns["enemy_unit_overflow_rate"])
    if ((l_world is None) or (l_world <= 64.0)) and ((ent_ov is not None and ent_ov > 0.25) or (enemy_ov is not None and enemy_ov > 0.10)):
        breaches.append(_ceiling(
            "ENTITY_OVERFLOW_CEILING",
            f"Fixed L={int(l_world or 64)} entity ceiling tripped: entity_overflow={ent_ov}, enemy_unit_overflow={enemy_ov}",
            "Upgrade to v26_varlen dynamic entity scaling (L=64/96/128/192).",
            evidence={"l_world": l_world or 64, "entity_overflow_rate": ent_ov, "enemy_unit_overflow_rate": enemy_ov},
        ))

    # 2. MEMORY_HORIZON_CEILING
    bptt_len = _extract_num(metrics_data, "bptt_len", "recurrent_bptt_len")
    mem_grad = _extract_num(metrics_data, "mem_gru_grad_norm", "gru_grad_norm")
    if (bptt_len is not None and bptt_len <= 1.0) or (mem_grad is not None and mem_grad < 1e-7):
        breaches.append(_ceiling(
            "MEMORY_HORIZON_CEILING",
            f"Memory horizon ceiling tripped: bptt_len={bptt_len}, mem_gru_grad_norm={mem_grad}",
            "Upgrade to R2D2 recurrent BPTT (K=8/16/32) with burn-in.",
            evidence={"bptt_len": bptt_len, "mem_gru_grad_norm": mem_grad},
        ))

    # 3. CRITIC_RANKING_CEILING
    cf_acc = _extract_num(metrics_data, "val_cf_pairwise_acc", "heldout_cf_pairwise_acc", "cf_pairwise_acc")
    val_ev = _extract_num(metrics_data, "val_EV", "val_explained_variance", "val_ev", "heldout_val_ev")
    if (cf_acc is not None and cf_acc < 0.55) or (val_ev is not None and val_ev < 0.05):
        breaches.append(_ceiling(
            "CRITIC_RANKING_CEILING",
            f"Critic ranking ceiling tripped: val_cf_pairwise_acc={cf_acc}, val_EV={val_ev}",
            "Upgrade critic/value-head architecture (distributional HL-Gauss / pairwise ranking loss).",
            evidence={"val_cf_pairwise_acc": cf_acc, "val_EV": val_ev},
        ))

    # 4. FOW_SEARCH_CEILING (P0 HARD BLOCK)
    cp_leak = _extract_num(metrics_data, "cp_leak", "search_cp_leak")
    search_mismatch = bool(metrics_data.get("search_eval_mismatch", False))
    search_unverified = bool(metrics_data.get("search_enabled", False)) and (metrics_data.get("search_fow_verified") is False)
    total_leak = max(int(cp_leak or 0), int(eval_cp_leak_rows or 0))
    if total_leak > 0 or search_mismatch or search_unverified:
        breaches.append(_ceiling(
            "FOW_SEARCH_CEILING",
            f"FoW search ceiling HARD BLOCK: cp_leak={total_leak}, search_eval_mismatch={search_mismatch}, search_unverified={search_unverified}",
            "Hard block: eliminate FoW leak and verify search-eval parity before any run.",
            hard_violation=True,
            evidence={"cp_leak": total_leak, "search_eval_mismatch": search_mismatch, "search_unverified": search_unverified},
        ))
    return breaches


def ppo_step0_check(metrics: Mapping[str, Any]) -> Dict[str, Optional[float]]:
    # Never replace a corrupt measurement with a different epoch or validation KL.
    epoch = metrics.get("last_epoch")
    ema_source = metrics
    if not ("mean_ema_kl" in metrics or "ema_kl" in metrics) and isinstance(epoch, Mapping):
        ema_source = epoch
    return {
        "step0_approx_kl": _extract_top_num(metrics, "step0_approx_kl"),
        "step0_bptt_approx_kl": _extract_top_num(metrics, "step0_bptt_approx_kl"),
        "step0_clip_fraction": _extract_top_num(metrics, "step0_clip_fraction", "step0_clip_frac"),
        "mean_ema_kl": _extract_top_num(ema_source, "mean_ema_kl" if "mean_ema_kl" in ema_source else "ema_kl"),
    }


def ppo_step0_mismatch(check: Mapping[str, Any]) -> bool:
    """All three KL measurements are required independently for a live update."""
    for key in ("step0_approx_kl", "step0_bptt_approx_kl", "mean_ema_kl"):
        kl = _extract_top_num(check, key)
        if kl is None or not 0.0 <= kl < .02:
            return True
    clip = _extract_top_num(check, "step0_clip_fraction")
    return clip is not None and not 0.0 <= clip <= .20


def audit_training_and_batch_invariants(
    repo_dir: Path, *, metrics_path: Optional[Path] = None, npz_path: Optional[Path] = None,
    tactical_stats: Optional[Mapping[str, Any]] = None, eval_cp_leak_rows: int = 0, max_npz_sample_rows: int = 50000,
    require_ppo_step0: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    findings: List[Dict[str, Any]] = []
    if metrics_path is not None and npz_path is None:
        eff_metrics = metrics_path
        sib = metrics_path.parent / "batch.npz"
        eff_npz = sib if sib.is_file() else next(iter(sorted(metrics_path.parent.glob("*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)), None)
    elif metrics_path is None and npz_path is not None:
        eff_npz, eff_metrics = npz_path, ((npz_path.parent / "metrics.json") if (npz_path.parent / "metrics.json").is_file() else None)
    elif metrics_path is not None and npz_path is not None:
        eff_metrics, eff_npz = metrics_path, npz_path
    else:
        eff_metrics, eff_npz = _discover_latest_metrics_and_npz(repo_dir)

    metrics_data: Dict[str, Any] = {}
    if eff_metrics and eff_metrics.is_file():
        try:
            obj = json.loads(eff_metrics.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                metrics_data = obj
        except Exception:
            pass

    telemetry: Dict[str, Any] = {"metrics_path": str(eff_metrics) if eff_metrics else None, "npz_path": str(eff_npz) if eff_npz else None, "ppo_check": {}, "value_check": {}, "spatial_subsystems": {}, "tactical_check": {}}

    if eff_metrics and not eff_npz:
        findings.append(_finding("MISSING_TRAINING_BATCH", "WARN", "INTEGRITY",
                                 f"No matching batch for {eff_metrics}. NPZ checks were unchecked."))

    if eff_metrics is not None and require_ppo_step0:
        check = ppo_step0_check(metrics_data)
        telemetry["ppo_check"] = check
        if ppo_step0_mismatch(check):
            findings.append(_finding(
                "PPO_STEP0_MISMATCH", "P0", "PARADIGM",
                f"PPO_STEP0_MISMATCH: step0_kl={check['step0_approx_kl']}, "
                f"step0_bptt_kl={check['step0_bptt_approx_kl']}, "
                f"step0_clip={check['step0_clip_fraction']}, ema_kl={check['mean_ema_kl']}",
                hard_violation=True, evidence=check,
            ))

    # NPZ batch inspection (VALUE_SUPPORT_CLAMP + SUBSYSTEM_POINTER_BLINDNESS + overflow telemetry)
    v_lo = _extract_num(metrics_data, "v_win_min")
    v_hi = _extract_num(metrics_data, "v_win_max")
    eff_v_lo, eff_v_hi = (-1.0 if v_lo is None else float(v_lo)), (3.3 if v_hi is None else float(v_hi))
    v_clamped_m = _extract_num(metrics_data, "v_win_clamped_frac")
    ret_exceed_frac: Optional[float] = None
    npz_stats: Dict[str, Any] = {}

    if eff_npz and eff_npz.is_file() and np is not None:
        try:
            with np.load(str(eff_npz), allow_pickle=False) as z:
                if "returns" in z.files and z["returns"].size > 0:
                    ret = z["returns"][:: max(1, z["returns"].size // max_npz_sample_rows)] if z["returns"].size > max_npz_sample_rows else z["returns"]
                    ret_f = ret.astype(np.float64, copy=False)
                    ret_exceed_frac = round(float(np.mean((ret_f < eff_v_lo) | (ret_f > eff_v_hi))), 4)
                if "world_mask" in z.files and z["world_mask"].ndim >= 2:
                    npz_stats["l_world"] = int(z["world_mask"].shape[1])
                for dst, keys in (("entity_overflow_rate", ("entity_overflow", "world_overflow", "world_truncated")), ("enemy_unit_overflow_rate", ("enemy_unit_overflow", "enemy_overflow"))):
                    for k in keys:
                        if k in z.files and z[k].size > 0:
                            npz_stats[dst] = round(float(np.mean(z[k].astype(bool))), 4)
                            break
                if all(k in z.files for k in ("sub_id", "cand_mask", "cand_ptr", "cand_rel_qr")):
                    n_rows = int(z["sub_id"].shape[0])
                    sl = slice(0, n_rows, max(1, n_rows // max_npz_sample_rows)) if n_rows > max_npz_sample_rows else slice(None)
                    sub_s, cm_s, cp_s, qr_s = z["sub_id"][sl], z["cand_mask"][sl].astype(bool), z["cand_ptr"][sl], z["cand_rel_qr"][sl]
                    l_world = int(npz_stats.get("l_world", 64))
                    trunc_arr = next((z[k][sl].astype(bool) for k in ("cand_truncated", "k64_overflow", "cand_overflow") if k in z.files), None)
                    blind, trunc = [], []
                    for sid in SPATIAL_SUBSYSTEMS:
                        m = sub_s == sid
                        if int(np.sum(m)) < 20:
                            continue
                        cm_i, cp_i, qr_i = cm_s[m], cp_s[m], qr_s[m]
                        nh = np.sum(cm_i, axis=1) > 1
                        cm_e, cp_e, qr_e = (cm_i[nh], cp_i[nh], qr_i[nh]) if int(np.sum(nh)) >= 20 else (cm_i, cp_i, qr_i)
                        has_ptr = np.any((cp_e >= 0) & (cp_e < l_world) & cm_e, axis=1)
                        has_qr = np.any((np.abs(qr_e[:, :, 0]) < 9000) & (np.abs(qr_e[:, :, 1]) < 9000) & cm_e, axis=1)
                        sp_frac = round(float(np.mean(has_ptr | has_qr)), 4)
                        ov_frac = round(float(np.mean(trunc_arr[m])), 4) if trunc_arr is not None else None
                        telemetry["spatial_subsystems"][str(sid)] = {"n": int(np.sum(m)), "l_world": l_world, "valid_spatial_frac": sp_frac, "k64_overflow_frac": ov_frac}
                        if sp_frac < 0.50:
                            blind.append(f"SUB{sid}({sp_frac*100:.1f}%)")
                        if ov_frac is not None and ov_frac > 0.05:
                            trunc.append(f"SUB{sid}({ov_frac*100:.2f}%)")
                    if blind or trunc:
                        findings.append(_finding("SUBSYSTEM_POINTER_BLINDNESS", "P0", "SYSTEMS", f"SUBSYSTEM_POINTER_BLINDNESS: blind={blind} k64_overflow={trunc}", hard_violation=True, evidence={"blind": blind, "truncated": trunc}))
        except Exception as exc:
            findings.append(_finding("CORRUPT_OR_UNREADABLE_NPZ", "P1", "SYSTEMS", f"Failed reading NPZ {eff_npz}: {exc}", hard_violation=False))

    eff_clamped = v_clamped_m if v_clamped_m is not None else ret_exceed_frac
    telemetry["value_check"] = {"v_win_min": eff_v_lo, "v_win_max": eff_v_hi, "effective_clamped_frac": eff_clamped}
    if eff_clamped is not None and eff_clamped > 0.02:
        findings.append(_finding("VALUE_SUPPORT_CLAMP", "P0", "PARADIGM", f"VALUE_SUPPORT_CLAMP: {eff_clamped*100:.1f}% returns exceed [{eff_v_lo}, {eff_v_hi}]", hard_violation=True, evidence=telemetry["value_check"]))

    t_src = dict(tactical_stats or metrics_data)
    emb = _extract_num(t_src, "embarked_land_combat_share", "embarked_combat_share")
    rng = _extract_num(t_src, "avoidable_ranged_adjacent_step_rate", "ranged_adjacent_step_rate")
    telemetry["tactical_check"] = {"embarked_land_combat_share": emb, "avoidable_ranged_adjacent_step_rate": rng}
    if (emb is not None and emb > 0.20) or (rng is not None and rng > 0.20):
        findings.append(_finding("TACTICAL_DEGENERACY", "P0", "GAMEPLAY", f"TACTICAL_DEGENERACY: embarked={emb}, ranged_adjacent={rng}", hard_violation=True, evidence=telemetry["tactical_check"]))

    ceiling_breaches = detect_architectural_ceilings(metrics_data, npz_stats=npz_stats, eval_cp_leak_rows=eval_cp_leak_rows)
    for b in ceiling_breaches:
        if b["hard_violation"]:
            findings.append(_finding(b["code"], "P0", "FOW_SAFETY", b["message"], hard_violation=True, evidence=b["evidence"]))
    return findings, ceiling_breaches, telemetry


def run_referee_audit(
    repo_dir: Path, *, policy_dir: Optional[Path] = None, out_md_path: Optional[Path] = None, ledger_path: Optional[Path] = None,
    candidates_path: Optional[Path] = None, experiments_path: Optional[Path] = None,
    eval_jsonl_path: Optional[Path] = None, expected_engine_sha: str = "", diff_text: Optional[str] = None,
    metrics_path: Optional[Path] = None, npz_path: Optional[Path] = None,
    tactical_stats: Optional[Mapping[str, Any]] = None, now_ts: Optional[float] = None,
    require_ppo_step0: bool = True,
) -> Dict[str, Any]:
    now_ts = time.time() if now_ts is None else float(now_ts)
    ts_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_ts))
    eff_out = out_md_path or (repo_dir / "runs" / "referee_audit_latest.md")

    f_rules, d_rules = audit_cpp_policy_rules_parity(repo_dir, diff_text=diff_text, policy_dir=policy_dir)
    f_eval, d_eval = audit_sealed_seeds_and_eval(repo_dir, ledger_path=ledger_path, candidates_path=candidates_path, experiments_path=experiments_path, eval_jsonl_path=eval_jsonl_path, expected_engine_sha=expected_engine_sha)
    f_inv, ceiling_breaches, d_inv = audit_training_and_batch_invariants(repo_dir, metrics_path=metrics_path, npz_path=npz_path, tactical_stats=tactical_stats, eval_cp_leak_rows=int(d_eval.get("eval_cp_leak_rows", 0) or 0), require_ppo_step0=require_ppo_step0)

    all_findings = f_rules + f_eval + f_inv
    hard_violations = [f for f in all_findings if f.get("hard_violation")]
    verdict = "FAIL_HARD_VIOLATION" if hard_violations else ("CEILING_BREACH" if ceiling_breaches else ("WARN" if all_findings else "PASS"))
    sealed_val = d_eval["sealed_seeds_untouched"]
    sealed_label = "UNTOUCHED" if sealed_val is True else ("UNCHECKED (no eval files)" if sealed_val == "unchecked" else "CONTAMINATED")
    lines = [
        f"# Inline Verifier & Ceiling Audit ({ts_utc})",
        f"- **Verdict:** `{verdict}` | Hard P0: `{len(hard_violations)}` | Ceiling Breaches: `{len(ceiling_breaches)}`",
        f"- **Sealed Seeds (`900001..900036`):** `{sealed_label}` | `cp_leak` rows: `{d_eval['eval_cp_leak_rows']}`",
        "", "## Hard & Warning Findings",
    ] + ([f"- **[{f['severity']}/{f['category']}] `{f['code']}`**: {f['message']}" for f in all_findings] or ["- None"]) + [
        "", "## Architectural Ceiling Breaches",
    ] + ([f"- **`{b['code']}`** ({b['severity']}): {b['message']} -> _{b['recommended_upgrade']}_" for b in ceiling_breaches] or ["- None"])
    write_text_atomic(eff_out, "\n".join(lines) + "\n")
    return {
        "timestamp_utc": ts_utc, "verdict": verdict, "exit_code": 2 if hard_violations else 0,
        "hard_violations": hard_violations, "findings": all_findings, "ceiling_breaches": ceiling_breaches,
        "trigger_council": bool(ceiling_breaches), "report_md": str(eff_out),
        "sections": {"rules_parity": d_rules, "sealed_and_eval": d_eval, "training_invariants": d_inv},
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Synchronous Inline Verifier & 4 Architectural Ceiling Detectors")
    for flag, kw in (("--repo-dir", {"type": Path, "default": REPO_ROOT}), ("--out-md", {"type": Path, "default": None}), ("--ledger", {"type": Path, "default": None}), ("--candidates", {"type": Path, "default": None}), ("--experiments", {"type": Path, "default": None}), ("--eval-jsonl", {"type": Path, "default": None}), ("--expected-engine-sha", {"default": ""}), ("--diff-file", {"type": Path, "default": None}), ("--metrics", {"type": Path, "default": None}), ("--npz", {"type": Path, "default": None}), ("--check-ceilings", {"action": "store_true"}), ("--json", {"dest": "as_json", "action": "store_true"})):
        ap.add_argument(flag, **kw)
    ap.add_argument("--policy-dir", type=Path, help="Inspect complete staged policy headers, following symlinks")
    a = ap.parse_args(argv)
    diff_txt = a.diff_file.read_text(encoding="utf-8", errors="replace") if (a.diff_file and a.diff_file.is_file()) else None
    res = run_referee_audit(a.repo_dir, policy_dir=a.policy_dir, out_md_path=a.out_md, ledger_path=a.ledger, candidates_path=a.candidates, experiments_path=a.experiments, eval_jsonl_path=a.eval_jsonl, expected_engine_sha=a.expected_engine_sha, diff_text=diff_txt, metrics_path=a.metrics, npz_path=a.npz, require_ppo_step0=not a.check_ceilings)
    if a.as_json:
        print(json.dumps(res, indent=2))
    elif a.check_ceilings:
        print(json.dumps({"verdict": res["verdict"], "exit_code": res["exit_code"], "ceiling_breaches": res["ceiling_breaches"]}, indent=2))
    else:
        print(f"[fc_referee_audit] verdict={res['verdict']} hard_p0={len(res['hard_violations'])} ceilings={[b['code'] for b in res['ceiling_breaches']]} report={res['report_md']}")
    return int(res["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
