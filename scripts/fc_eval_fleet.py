#!/usr/bin/env python3
"""Parallel Multi-VM Real-BNW Fleet Evaluator (`scripts/fc_eval_fleet.py`).

Shards any `scripts/fc_eval.py` evaluation (`fishtest`, `sealed`, `gpu_transfer`)
across our multi-region `n2d-highcpu-128` Spot CPU fleet (`384-768+ vCPUs`) so a
full 108-216 game 360-turn unmodified C++ BNW evaluation finishes in ~2 minutes
for the exact same ~$0.05-$0.08 compute cost, with unconditional auto-stop on
every started VM.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import contextlib
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import AbstractSet, Any, Callable, Dict, FrozenSet, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for p in (str(SCRIPTS_DIR), str(SRC_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import fc_eval  # noqa: E402
import fc_lab_coord  # noqa: E402

# Re-export canonical LPT job ordering & Stage-1 futility helper from fc_eval (zero-torch)
sort_jobs_lpt = fc_eval.sort_jobs_lpt
evaluate_stage1_futility = fc_eval.evaluate_stage1_futility

# ---------------------------------------------------------------------------
# Anytime-Valid Sequential Early-Stopping & Multiple-Testing Guard (zero-torch)
# ---------------------------------------------------------------------------
# Fixed, data-independent geometric betting grid over theta in (0, 1) for the
# exact Waudby-Smith & Ramdas (2024) / Howard et al. (2021) hedged-capital
# martingale confidence sequence on paired trinary outcomes X_i in {-1, 0, +1}.
_CS_BETTING_THETAS: Tuple[float, ...] = tuple(
    0.005 * (170.0 ** (k / 14.0)) for k in range(15)
)
_CS_LOG_WEIGHT: float = -math.log(len(_CS_BETTING_THETAS))


def _log_sum_exp(vals: Sequence[float]) -> float:
    m = max(vals)
    if not math.isfinite(m):
        return m
    return m + math.log(sum(math.exp(v - m) for v in vals))


def _log_betting_wealth_plus(b: int, c: int, n: int, delta: float) -> float:
    """Log mixture betting martingale against H0: E[X] <= delta (strictly decreasing in delta)."""
    if delta <= -1.0:
        return float("-inf")
    n0 = n - b - c
    denom = 1.0 + delta
    terms: List[float] = []
    for th in _CS_BETTING_THETAS:
        lam = th / denom
        t_pos = b * math.log(max(1e-300, 1.0 + lam * (1.0 - delta))) if b else 0.0
        t_neg = c * math.log(max(1e-300, 1.0 - th)) if c else 0.0
        t_zero = n0 * math.log(max(1e-300, 1.0 - lam * delta)) if n0 else 0.0
        terms.append(_CS_LOG_WEIGHT + t_pos + t_neg + t_zero)
    return _log_sum_exp(terms)


def _log_betting_wealth_minus(b: int, c: int, n: int, delta: float) -> float:
    """Log mixture betting martingale against H0: E[X] >= delta (strictly increasing in delta)."""
    if delta >= 1.0:
        return float("-inf")
    n0 = n - b - c
    denom = 1.0 - delta
    terms: List[float] = []
    for th in _CS_BETTING_THETAS:
        lam = th / denom
        t_pos = b * math.log(max(1e-300, 1.0 - th)) if b else 0.0
        t_neg = c * math.log(max(1e-300, 1.0 + lam * (1.0 + delta))) if c else 0.0
        t_zero = n0 * math.log(max(1e-300, 1.0 + lam * delta)) if n0 else 0.0
        terms.append(_CS_LOG_WEIGHT + t_pos + t_neg + t_zero)
    return _log_sum_exp(terms)


def compute_paired_confidence_sequence(
    cand_only_wins: int,
    base_only_wins: int,
    n_pairs: int,
    alpha: float = 0.05,
    n_hypotheses: int = 1,
) -> Dict[str, Any]:
    """Compute an anytime-valid confidence sequence `[lower, upper]` on paired win-rate delta
    `(cand_only_wins - base_only_wins) / n_pairs` plus exact Beta-Binomial McNemar e-value
    and anytime-valid sequential p-value on discordant pairs `(b, c)`.

    Mathematical guarantees (Howard et al. 2021; Waudby-Smith & Ramdas 2024):
      - Valid simultaneously for ALL sample sizes `n_pairs >= 1` and data-dependent stopping times
        (zero p-hacking or peeking inflation via Ville's inequality).
      - Variance-adaptive to the true discordant pair rate `(b + c) / n_pairs` without Gaussian
        approximations or worst-case Hoeffding looseness.
      - Family-wise error rate control across `n_hypotheses` tested arms via Bonferroni/Holm
        effective alpha `effective_alpha = alpha / max(1, n_hypotheses)`.
    """
    b = int(cand_only_wins)
    c = int(base_only_wins)
    n = int(n_pairs)
    a_raw = float(alpha)
    if not (0.0 < a_raw < 1.0):
        raise ValueError(f"alpha must be strictly in (0, 1), got {alpha!r}")
    if b < 0 or c < 0:
        raise ValueError(f"Discordant win counts must be non-negative, got b={b}, c={c}")
    if n < 0:
        raise ValueError(f"n_pairs must be non-negative, got {n}")
    if b + c > n:
        raise ValueError(f"cand_only_wins + base_only_wins ({b + c}) cannot exceed n_pairs ({n})")

    eff_n_hyp = max(1, int(n_hypotheses))
    eff_alpha = a_raw / float(eff_n_hyp)

    if n == 0:
        return {
            "delta": 0.0,
            "lower": -1.0,
            "upper": 1.0,
            "delta_pp": 0.0,
            "cs_lower_pp": -100.0,
            "cs_upper_pp": 100.0,
            "e_value": 1.0,
            "anytime_p": 1.0,
            "adjusted_anytime_p": 1.0,
            "alpha": a_raw,
            "n_hypotheses": eff_n_hyp,
            "effective_alpha": round(eff_alpha, 8),
            "n_pairs": 0,
            "cand_only_wins": 0,
            "base_only_wins": 0,
            "discordant_pairs": 0,
            "method": "hedged_betting_cs_mcnemar_eprocess",
        }

    d_hat = float(b - c) / float(n)
    thr = math.log(2.0 / eff_alpha)

    # Lower CS bound: smallest delta in [-1, d_hat] where E_plus(delta) < 2 / eff_alpha
    if _log_betting_wealth_plus(b, c, n, -1.0 + 1e-12) < thr:
        lo = -1.0
    else:
        lo_s, hi_s = -1.0 + 1e-12, d_hat
        for _ in range(52):
            mid = 0.5 * (lo_s + hi_s)
            if _log_betting_wealth_plus(b, c, n, mid) >= thr:
                lo_s = mid
            else:
                hi_s = mid
        lo = hi_s

    # Upper CS bound: largest delta in [d_hat, 1] where E_minus(delta) < 2 / eff_alpha
    if _log_betting_wealth_minus(b, c, n, 1.0 - 1e-12) < thr:
        hi = 1.0
    else:
        lo_s, hi_s = d_hat, 1.0 - 1e-12
        for _ in range(52):
            mid = 0.5 * (lo_s + hi_s)
            if _log_betting_wealth_minus(b, c, n, mid) >= thr:
                hi_s = mid
            else:
                lo_s = mid
        hi = lo_s

    lo = max(-1.0, min(d_hat, lo))
    hi = min(1.0, max(d_hat, hi))

    # Exact Beta(1, 1) mixture-SPRT (Bayes factor) e-process on discordant pairs under H0: p=0.5
    d = b + c
    if d == 0:
        e_val = 1.0
    else:
        log_e_mc = (
            math.lgamma(b + 1)
            + math.lgamma(c + 1)
            - math.lgamma(d + 2)
            + float(d) * math.log(2.0)
        )
        e_val = math.exp(min(700.0, log_e_mc))
    anytime_p = min(1.0, 1.0 / max(1e-300, e_val))
    adj_anytime_p = min(1.0, anytime_p * float(eff_n_hyp))

    return {
        "delta": round(d_hat, 6),
        "lower": round(lo, 6),
        "upper": round(hi, 6),
        "delta_pp": round(d_hat * 100.0, 3),
        "cs_lower_pp": round(lo * 100.0, 3),
        "cs_upper_pp": round(hi * 100.0, 3),
        "e_value": round(e_val, 6) if e_val < 1e12 else float(e_val),
        "anytime_p": round(anytime_p, 6),
        "adjusted_anytime_p": round(adj_anytime_p, 6),
        "alpha": a_raw,
        "n_hypotheses": eff_n_hyp,
        "effective_alpha": round(eff_alpha, 8),
        "n_pairs": n,
        "cand_only_wins": b,
        "base_only_wins": c,
        "discordant_pairs": d,
        "method": "hedged_betting_cs_mcnemar_eprocess",
    }


def evaluate_sequential_futility(
    cand_only_wins: int,
    base_only_wins: int,
    n_pairs: int,
    *,
    min_pairs: int = 180,
    min_improvement_pp: float = 0.0,
    alpha: float = 0.05,
    n_hypotheses: int = 1,
) -> Dict[str, Any]:
    """Evaluate anytime-valid sequential futility / superiority stopping on paired evaluations.

    Stops for futility (`decision="stop_futile"`) ONLY when BOTH `n_pairs >= min_pairs` AND
    `cs_upper_pp < min_improvement_pp` (provable statistical futility — never noisy 2-point dips).
    Signals `decision="stop_promote_ready"` when `n_pairs >= min_pairs` AND
    `cs_lower_pp > min_improvement_pp`. Otherwise returns `decision="continue"`.
    """
    cs = compute_paired_confidence_sequence(
        cand_only_wins,
        base_only_wins,
        n_pairs,
        alpha=alpha,
        n_hypotheses=n_hypotheses,
    )
    min_p = max(1, int(min_pairs))
    min_imp = float(min_improvement_pp)

    if cs["n_pairs"] < min_p:
        decision = "continue"
        reason = (
            f"below_min_pairs ({cs['n_pairs']} < {min_p}); "
            f"CS=[{cs['cs_lower_pp']:+.2f}, {cs['cs_upper_pp']:+.2f}]pp"
        )
    elif cs["cs_upper_pp"] < min_imp:
        decision = "stop_futile"
        reason = (
            f"anytime_valid_futility: cs_upper_pp={cs['cs_upper_pp']:+.2f}pp < "
            f"min_improvement_pp={min_imp:+.2f}pp (n_pairs={cs['n_pairs']}, "
            f"e={cs['e_value']:.2f}, p_seq={cs['anytime_p']:.5f}, alpha_eff={cs['effective_alpha']:.5f})"
        )
    elif cs["cs_lower_pp"] > min_imp:
        decision = "stop_promote_ready"
        reason = (
            f"anytime_valid_superiority: cs_lower_pp={cs['cs_lower_pp']:+.2f}pp > "
            f"min_improvement_pp={min_imp:+.2f}pp (n_pairs={cs['n_pairs']}, "
            f"e={cs['e_value']:.2f}, p_seq={cs['anytime_p']:.5f}, alpha_eff={cs['effective_alpha']:.5f})"
        )
    else:
        decision = "continue"
        reason = (
            f"inconclusive: CS=[{cs['cs_lower_pp']:+.2f}, {cs['cs_upper_pp']:+.2f}]pp "
            f"straddles {min_imp:+.2f}pp (n_pairs={cs['n_pairs']})"
        )

    return {
        "decision": decision,
        "delta_pp": cs["delta_pp"],
        "cs_lower_pp": cs["cs_lower_pp"],
        "cs_upper_pp": cs["cs_upper_pp"],
        "anytime_p": cs["anytime_p"],
        "adjusted_anytime_p": cs["adjusted_anytime_p"],
        "e_value": cs["e_value"],
        "effective_alpha": cs["effective_alpha"],
        "n_pairs": cs["n_pairs"],
        "cand_only_wins": cs["cand_only_wins"],
        "base_only_wins": cs["base_only_wins"],
        "min_pairs": min_p,
        "min_improvement_pp": min_imp,
        "n_hypotheses": cs["n_hypotheses"],
        "reason": reason,
    }


def count_paired_outcomes_from_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    metric: str = "official_win",
    target_difficulty: Optional[str] = None,
) -> Tuple[int, int, int]:
    """Extract `(cand_only_wins, base_only_wins, n_pairs)` from matched challenger/champion rows."""
    c_rows = [r for r in rows if r.get("arm") == "challenger" and r.get("rc", 0) == 0]
    h_rows = [r for r in rows if r.get("arm") == "champion" and r.get("rc", 0) == 0]
    if target_difficulty:
        td = fc_eval.normalize_difficulty(target_difficulty)
        c_rows = [r for r in c_rows if str(r.get("difficulty", "")).lower() == td]
        h_rows = [r for r in h_rows if str(r.get("difficulty", "")).lower() == td]
    if not c_rows or not h_rows:
        return 0, 0, 0
    matched = fc_eval._pair_rows_by_key(c_rows, h_rows)
    if not matched:
        return 0, 0, 0
    cand_only = 0
    base_only = 0
    for cr, hr in matched:
        cw = bool(cr.get(metric, cr.get("official_win", False)))
        hw = bool(hr.get(metric, hr.get("official_win", False)))
        if cw and not hw:
            cand_only += 1
        elif hw and not cw:
            base_only += 1
    return cand_only, base_only, len(matched)


def plan_sequential_seed_waves(
    seed_start: int,
    n_seeds: int,
    *,
    n_waves: int = 1,
    align: int = 3,
) -> List[Tuple[int, int]]:
    """Split `[seed_start, seed_start + n_seeds)` into `n_waves` progressive map-balanced seed waves."""
    if n_seeds <= 0:
        return []
    eff_waves = max(1, int(n_waves))
    if eff_waves <= 1:
        return [(int(seed_start), int(n_seeds))]
    return partition_seeds(int(seed_start), int(n_seeds), eff_waves, align=align)

# All 44 provisioned Spot CPU VMs (4,224 vCPUs / 2,142 physical cores across 11 US+Canada regions)
DEFAULT_FLEET: Tuple[Tuple[str, str], ...] = (
    ("civ5-rl-train-1", "us-central1-a"),
    ("civ5-rl-exp2", "us-east1-b"),
    ("civ5-rl-exp4", "us-east4-a"),
    ("civ5-rl-big-w2", "us-west2-a"),
    ("civ5-rl-big-w4", "us-west4-a"),
    ("civ5-rl-big-e5", "us-east5-a"),
    ("civ5-rl-big-s1", "us-south1-a"),
    ("civ5-rl-exp3", "us-central1-b"),
    ("civ5-rl-big-c1", "us-central1-c"),
    ("civ5-rl-big-e1", "us-east1-c"),
    ("civ5-rl-big-e4", "us-east4-b"),
    ("civ5-rl-big-w4n", "us-west4-b"),
    ("civ5-rl-big-e5n", "us-east5-b"),
    ("civ5-rl-big-s1n", "us-south1-b"),
    ("civ5-rl-big-c3", "us-central1-f"),
    ("civ5-rl-big-e2", "us-east1-d"),
    ("civ5-rl-big-e4c", "us-east4-c"),
    ("civ5-rl-big-w4c", "us-west4-c"),
    ("civ5-rl-n2-c1a", "us-central1-a"),
    ("civ5-rl-n2-e1d", "us-east1-d"),
    ("civ5-rl-n2-e4a", "us-east4-a"),
    ("civ5-rl-n2-w1b", "us-west1-b"),
    ("civ5-rl-n2-w2b", "us-west2-b"),
    ("civ5-rl-n2-w3a", "us-west3-a"),
    ("civ5-rl-na1-n2d", "northamerica-northeast1-b"),
    ("civ5-rl-na1-n2a", "northamerica-northeast1-a"),
    ("civ5-rl-na1-n2b", "northamerica-northeast1-b"),
    ("civ5-rl-na1-c2", "northamerica-northeast1-a"),
    ("civ5-rl-na2-n2", "northamerica-northeast2-c"),
    ("civ5-rl-n2-e5c", "us-east5-c"),
    ("civ5-rl-n2-s1c", "us-south1-a"),
    ("civ5-rl-n2-w4c", "us-west4-c"),
    ("civ5-rl-n2d-w1b", "us-west1-b"),
    ("civ5-rl-n2d-w3a", "us-west3-a"),
    ("civ5-rl-t2d-w1b", "us-west1-b"),
    ("civ5-rl-n2d-e5a", "us-east5-a"),
    ("civ5-rl-n2d-s1a", "us-south1-a"),
    ("civ5-rl-c2-c1a", "us-central1-a"),
    ("civ5-rl-c2-e1b", "us-east1-b"),
    ("civ5-rl-c2-e4a", "us-east4-a"),
    ("civ5-rl-c2-e5a", "us-east5-b"),
    ("civ5-rl-c2-w2a", "us-west2-a"),
    ("civ5-rl-c2d-c1a", "us-central1-a"),
    ("civ5-rl-c2d-e4a", "us-east4-a"),
)

VM_MACHINE_TYPES: Dict[str, str] = {
    "civ5-rl-train-1": "n2d-highcpu-128",
    "civ5-rl-exp2": "n2d-highcpu-128",
    "civ5-rl-exp4": "n2d-highcpu-128",
    "civ5-rl-big-w2": "n2d-highcpu-128",
    "civ5-rl-big-w4": "n2d-highcpu-128",
    "civ5-rl-big-e5": "n2d-highcpu-128",
    "civ5-rl-big-s1": "n2d-highcpu-128",
    "civ5-rl-big-c3": "n2d-highcpu-128",
    "civ5-rl-big-e2": "n2d-highcpu-128",
    "civ5-rl-big-e4c": "n2d-highcpu-128",
    "civ5-rl-big-w4c": "n2d-highcpu-128",
    "civ5-rl-na1-n2d": "n2d-highcpu-128",
    "civ5-rl-exp3": "n2-highcpu-96",
    "civ5-rl-big-c1": "n2-highcpu-96",
    "civ5-rl-big-e1": "n2-highcpu-96",
    "civ5-rl-big-e4": "n2-highcpu-96",
    "civ5-rl-big-w4n": "n2-highcpu-96",
    "civ5-rl-big-e5n": "n2-highcpu-96",
    "civ5-rl-big-s1n": "n2-highcpu-96",
    "civ5-rl-n2-c1a": "n2-highcpu-96",
    "civ5-rl-n2-e1d": "n2-highcpu-96",
    "civ5-rl-n2-e4a": "n2-highcpu-96",
    "civ5-rl-n2-w1b": "n2-highcpu-96",
    "civ5-rl-n2-w2b": "n2-highcpu-96",
    "civ5-rl-n2-w3a": "n2-highcpu-96",
    "civ5-rl-na1-n2a": "n2-highcpu-96",
    "civ5-rl-na1-n2b": "n2-highcpu-96",
    "civ5-rl-na2-n2": "n2-highcpu-96",
    "civ5-rl-n2-e5c": "n2-highcpu-96",
    "civ5-rl-n2-s1c": "n2-highcpu-96",
    "civ5-rl-n2-w4c": "n2-highcpu-96",
    "civ5-rl-n2d-w1b": "n2d-highcpu-96",
    "civ5-rl-n2d-w3a": "n2d-highcpu-96",
    "civ5-rl-n2d-e5a": "n2d-highcpu-64",
    "civ5-rl-n2d-s1a": "n2d-highcpu-64",
    "civ5-rl-t2d-w1b": "t2d-standard-60",
    "civ5-rl-c2-c1a": "c2-standard-60",
    "civ5-rl-c2-e1b": "c2-standard-60",
    "civ5-rl-c2-e4a": "c2-standard-60",
    "civ5-rl-c2-e5a": "c2-standard-60",
    "civ5-rl-c2-w2a": "c2-standard-60",
    "civ5-rl-na1-c2": "c2-standard-60",
    "civ5-rl-c2d-c1a": "c2d-highcpu-56",
    "civ5-rl-c2d-e4a": "c2d-highcpu-56",
}

MACHINE_TYPE_PHYSICAL_CORES: Dict[str, int] = {
    "n2d-highcpu-128": 64,
    "n2-highcpu-96": 48,
    "n2d-highcpu-96": 48,
    "n2d-highcpu-64": 32,
    "n2-highcpu-80": 40,
    "t2d-standard-60": 60,
    "c2-standard-60": 30,
    "c2d-highcpu-56": 28,
}

# VMs with chronic Spot stockout / preemption history (demoted to the end of candidate ordering)
CHRONIC_STOCKOUT_VMS: FrozenSet[str] = frozenset({"civ5-rl-big-w2"})

GCP_ACCOUNT = os.environ.get("CIV5_GCP_ACCOUNT", "")
GCP_PROJECT = os.environ.get("CIV5_GCP_PROJECT", "reinforcenow")
SSH_KEY = str(Path.home() / ".ssh" / "civ5_gcp_ed25519")
PERSISTENT_BIN_DIR = "/home/guido/civ5-work/bin"
BINARY_FALLBACK_DIRS: Tuple[str, ...] = (PERSISTENT_BIN_DIR,)
DEFAULT_BIN = f"{PERSISTENT_BIN_DIR}/civ5-headless-fc-pure-v22-avx2"
DEFAULT_DB = "/home/guido/civ5-work/data/equal.db"
DEFAULT_LUA = "/home/guido/civ5-work/data/lua"
DEFAULT_CLAIMS_DIR = REPO_ROOT / "runs" / "claims"
DEFAULT_SPOT_HEALTH_PATH = REPO_ROOT / "runs" / "spot_health.json"
DEFAULT_WARM_VMS_PATH = REPO_ROOT / "runs" / "warm_vms.json"
MAX_KEEP_WARM_SEC: float = 360.0
DEFAULT_EXPERIMENT_LEDGER_PATH = REPO_ROOT / "runs" / "EXPERIMENT_LEDGER.jsonl"
DEFAULT_REGISTRY_DB_PATH = REPO_ROOT / "runs" / "scientific_registry.db"
SPOT_HEALTH_WINDOW: int = 20
SPOT_HEALTH_DEMOTE_FAIL_RATE: float = 0.30
_SPOT_HEALTH_LOCK = threading.Lock()
_WARM_VMS_LOCK = threading.Lock()

GCLOUD_START_TIMEOUT_SEC: float = 180.0
GCLOUD_DESCRIBE_TIMEOUT_SEC: float = 60.0
GCLOUD_STOP_TIMEOUT_SEC: float = 180.0
GCLOUD_STOP_MAX_WORKERS: int = 6
SSH_BOOT_TIMEOUT_SEC: float = 60.0
SSH_PREP_TIMEOUT_SEC: float = 120.0
SSH_CLEANUP_TIMEOUT_SEC: float = 15.0
SCP_TIMEOUT_SEC: float = 120.0
SHARD_EVAL_TIMEOUT_SEC: float = 1800.0

# Explicit engine feature flags forwarded over SSH to remote `scripts/fc_eval.py`.
# Must stay 1-to-1 with `scripts/fc_eval.py` whitelist; NEVER includes `CIV5_STOP_ON_SEAT0_DEAD`.
FORWARDED_ENGINE_ENV_KEYS: Tuple[str, ...] = (
    "CIV5_FC_V23_INTERFACE",
    "CIV5_FC_V24_PLAN_PERSIST",
    "CIV5_FC_V24_PLAN_INTERVAL",
    "CIV5_FC_V24_PLAN_EMA",
    "CIV5_FC_V24_RIVAL_OBS",
    "CIV5_FC_V25_NAVAL_ECON",
    "CIV5_FC_V25_SAFE_EMERG_SS",
    "CIV5_FC_VARLEN_WORLD",
    "CIV5_FC_V26_SPACE_CONV",
    "CIV5_FC_V18_CULTURE_OBS",
    "CIV5_FC_V18_CS_GIFT_UNCAP",
    "CIV5_FC_PATH2_SPACE",
    "CIV5_FC_PATH2_MACRO",
    "CIV5_FC_PATH2_CAPITAL",
    "CIV5_FC_PATH2_WORKERS",
    "CIV5_FC_PATH2_TACTICS",
    "CIV5_FC_PATH2_DIPLO",
    "CIV5_FC_PATH2_GENOME",
    "CIV5_FC_PATH2_WAR_PORTFOLIO",
    "CIV5_FC_ENSEMBLE_MODE",
    "CIV5_FC_CRITIC_THETA",
    "CIV5_FC_CRITIC_THETA_OFF",
    "CIV5_FC_CRITIC_DIFF_ID",
    "CIV5_FC_PLAN_BIAS",
    "CIV5_FC_PLAN_BIAS_STRENGTH",
    "CIV5_FC_PLAN_START_TURN",
    "CIV5_FC_PLAN_END_TURN",
    "CIV5_FC_PLAN_SUB_MASK",
    "CIV5_FC_MACRO_EPS",
    "CIV5_FC_SEED",
)

# Single-source-of-truth compiled v17 C++ engine env-contract constants
# (`wave17-tactsearch/CivFullControlCore.h:2079-2093`, `CivFullControlNet.h:4873`).
VALID_CIV5_FC_PLAN_BIAS_MODES: Tuple[str, ...] = (
    "none",
    "buy_defender",
    "reposition_units",
    "buy_and_reposition",
)
VALID_CIV5_FC_ENSEMBLE_MODES: Tuple[str, ...] = (
    "prob",
    "logit",
    "war_switch",
    "war_switch_tact",
    "critic_router",
    "critic_router_tact",
)
_ALLOWED_DISABLED_WAR_PORTFOLIO_VALUES: FrozenSet[str] = frozenset({"", "off", "0", "false"})


def validate_engine_env_contract(
    env_map: Mapping[str, Any],
    *,
    temp: Optional[float] = None,
) -> Dict[str, str]:
    """Fail-closed C++ engine env-contract guardrail (prevents silent no-op launches before any VM boots).

    Raises `ValueError` immediately if:
      (a) `CIV5_FC_PLAN_BIAS` is set and (lowercased) not in `VALID_CIV5_FC_PLAN_BIAS_MODES`,
      (b) `CIV5_FC_ENSEMBLE_MODE` is set and not in `VALID_CIV5_FC_ENSEMBLE_MODES`,
      (c) `CIV5_FC_MACRO_EPS` is set and outside `[0.0, 0.25]` (C++ silently clamps > 0.25),
          OR `CIV5_FC_MACRO_EPS > 0` with non-positive `temp` / `CIV5_FC_TEMP <= 0`
          (compiled v17 `CivFullControlCore.h:2827` requires `effTemp > 0.0f && effEps > 0.0f`, Bug #256),
      (d) `CIV5_FC_PATH2_WAR_PORTFOLIO` is set to anything other than `""`, `"off"`, `"0"`, `"false"`,
      (e) `CIV5_FC_PLAN_START_TURN > CIV5_FC_PLAN_END_TURN` when both `>= 0`.
    """
    out: Dict[str, str] = {}
    for k, v in env_map.items():
        if v is None:
            continue
        vs = str(v).strip()
        if vs != "":
            out[str(k)] = vs

    raw_bias = out.get("CIV5_FC_PLAN_BIAS", "")
    if raw_bias != "":
        if raw_bias.lower() not in VALID_CIV5_FC_PLAN_BIAS_MODES:
            raise ValueError(
                f"Invalid CIV5_FC_PLAN_BIAS={raw_bias!r}: compiled v17 C++ only accepts "
                f"{VALID_CIV5_FC_PLAN_BIAS_MODES} (any other string silently parses to PLAN_BIAS_NONE=0!)."
            )

    raw_ens = out.get("CIV5_FC_ENSEMBLE_MODE", "")
    if raw_ens != "":
        if raw_ens not in VALID_CIV5_FC_ENSEMBLE_MODES:
            raise ValueError(
                f"Invalid CIV5_FC_ENSEMBLE_MODE={raw_ens!r}: expected one of {VALID_CIV5_FC_ENSEMBLE_MODES}."
            )
        if raw_ens in ("critic_router", "critic_router_tact"):
            if not out.get("CIV5_FC_CRITIC_ENCODER", "") or not out.get("CIV5_FC_CRITIC_HEAD", ""):
                raise ValueError(
                    f"CIV5_FC_ENSEMBLE_MODE={raw_ens!r} requires both CIV5_FC_CRITIC_ENCODER and CIV5_FC_CRITIC_HEAD."
                )
            weights = out.get("CIV5_FC_ENSEMBLE_WEIGHTS", "")
            if not weights or ":" in weights:
                raise ValueError("critic_router requires exactly one specialist in CIV5_FC_ENSEMBLE_WEIGHTS")
            raw_th = out.get("CIV5_FC_CRITIC_THETA", "0.40")
            try:
                th_v = float(raw_th)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid CIV5_FC_CRITIC_THETA={raw_th!r}") from exc
            if (not math.isfinite(th_v)) or th_v <= 0.0 or th_v > 1.0:
                raise ValueError(f"CIV5_FC_CRITIC_THETA={raw_th!r} must be in (0.0, 1.0].")
            raw_th_off = out.get("CIV5_FC_CRITIC_THETA_OFF", "")
            if raw_th_off != "":
                try:
                    th_off_v = float(raw_th_off)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid CIV5_FC_CRITIC_THETA_OFF={raw_th_off!r}") from exc
                if (not math.isfinite(th_off_v)) or th_off_v < 0.0 or th_off_v > th_v:
                    raise ValueError(
                        f"CIV5_FC_CRITIC_THETA_OFF={raw_th_off!r} must be in [0.0, CIV5_FC_CRITIC_THETA={th_v}]."
                    )

    raw_eps = out.get("CIV5_FC_MACRO_EPS", "")
    if raw_eps != "":
        try:
            eps_val = float(raw_eps)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid CIV5_FC_MACRO_EPS={raw_eps!r}: must be a finite float in [0.0, 0.25]."
            ) from exc
        if (not math.isfinite(eps_val)) or eps_val < 0.0 or eps_val > 0.25:
            raise ValueError(
                f"Invalid CIV5_FC_MACRO_EPS={raw_eps!r}: must be in [0.0, 0.25] "
                "(compiled C++ silently clamps values > 0.25)."
            )
        if eps_val > 0.0:
            eff_temp_check: Optional[float] = None
            if temp is not None:
                eff_temp_check = float(temp)
            elif out.get("CIV5_FC_TEMP", "") != "":
                try:
                    eff_temp_check = float(out["CIV5_FC_TEMP"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid CIV5_FC_TEMP={out['CIV5_FC_TEMP']!r} paired with CIV5_FC_MACRO_EPS={raw_eps!r}."
                    ) from exc
            if eff_temp_check is not None and ((not math.isfinite(eff_temp_check)) or eff_temp_check <= 0.0):
                raise ValueError(
                    f"Invalid CIV5_FC_MACRO_EPS={raw_eps!r} with temp={eff_temp_check}: "
                    "compiled v17 C++ (CivFullControlCore.h:2827) requires effTemp > 0.0f && effEps > 0.0f "
                    "(pass --temp > 0, e.g. 0.05; Bug #256)."
                )

    raw_wp = out.get("CIV5_FC_PATH2_WAR_PORTFOLIO", "")
    if raw_wp != "":
        if raw_wp.lower() not in _ALLOWED_DISABLED_WAR_PORTFOLIO_VALUES:
            raise ValueError(
                f"Invalid CIV5_FC_PATH2_WAR_PORTFOLIO={raw_wp!r}: not compiled in v17-tactsearch-avx2 "
                "(must be unset or one of '', 'off', '0', 'false')."
            )

    raw_start = out.get("CIV5_FC_PLAN_START_TURN", "")
    raw_end = out.get("CIV5_FC_PLAN_END_TURN", "")
    start_turn: Optional[int] = None
    end_turn: Optional[int] = None
    if raw_start != "":
        try:
            start_turn = int(raw_start)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid CIV5_FC_PLAN_START_TURN={raw_start!r}: must be an integer."
            ) from exc
    if raw_end != "":
        try:
            end_turn = int(raw_end)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid CIV5_FC_PLAN_END_TURN={raw_end!r}: must be an integer."
            ) from exc
    if (
        start_turn is not None
        and end_turn is not None
        and start_turn >= 0
        and end_turn >= 0
        and start_turn > end_turn
    ):
        raise ValueError(
            f"Invalid plan turn window: CIV5_FC_PLAN_START_TURN={start_turn} > "
            f"CIV5_FC_PLAN_END_TURN={end_turn} (empty/inverted window)."
        )

    raw_opp_h = out.get("CIV5_NN_OPPONENT_HANDICAP", "")
    if raw_opp_h != "" and raw_opp_h != "HANDICAP_PRINCE":
        raw_mask = out.get("CIV5_NN_MASK", "") or out.get("CIV5_VARIANT_MASK", "")
        if raw_mask == "":
            raise ValueError(
                f"Invalid asymmetric handicap config: CIV5_NN_OPPONENT_HANDICAP={raw_opp_h!r} "
                "set without CIV5_VARIANT_MASK or CIV5_NN_MASK (host/main.cpp defaults nn_mask=-1LL "
                "0xffffffffffffffff, stripping all opponent AI bonuses; Bug #268)."
            )

    return out


def parse_local_ensemble_weights(environ: Optional[Mapping[str, str]] = None) -> List[Path]:
    """Parse colon-separated local `.cvfc` paths from `CIV5_FC_ENSEMBLE_WEIGHTS` (strictly validated)."""
    src = os.environ if environ is None else environ
    raw = str(src.get("CIV5_FC_ENSEMBLE_WEIGHTS", "") or "").strip()
    if not raw:
        return []
    if "," in raw and ":" not in raw and not Path(raw).is_file():
        raise ValueError(
            f"CIV5_FC_ENSEMBLE_WEIGHTS must be colon-separated (':'), not comma-separated (Bug #255): {raw!r}"
        )
    paths = [Path(tok).resolve() for tok in raw.split(":") if tok.strip()]
    if len(paths) > 7:
        raise ValueError(f"CIV5_FC_ENSEMBLE_WEIGHTS supports at most 7 extra models (got {len(paths)})")
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"CIV5_FC_ENSEMBLE_WEIGHTS member missing: {p}")
    return paths


def remote_ensemble_weight_names(paths: Sequence[Path]) -> List[str]:
    return [f"ens_{i:02d}_{p.name}" for i, p in enumerate(paths)]


def parse_local_critic_files(environ: Optional[Mapping[str, str]] = None) -> Tuple[Optional[Path], Optional[Path]]:
    """Parse optional local `(CIV5_FC_CRITIC_ENCODER, CIV5_FC_CRITIC_HEAD)` paths (strictly validated)."""
    src = os.environ if environ is None else environ
    enc_raw = str(src.get("CIV5_FC_CRITIC_ENCODER", "") or "").strip()
    head_raw = str(src.get("CIV5_FC_CRITIC_HEAD", "") or "").strip()
    if not enc_raw and not head_raw:
        return None, None
    if not enc_raw or not head_raw:
        raise ValueError("CIV5_FC_CRITIC_ENCODER and CIV5_FC_CRITIC_HEAD must both be set together.")
    enc_p = Path(enc_raw).resolve()
    head_p = Path(head_raw).resolve()
    if not enc_p.is_file():
        raise FileNotFoundError(f"CIV5_FC_CRITIC_ENCODER missing: {enc_p}")
    if not head_p.is_file():
        raise FileNotFoundError(f"CIV5_FC_CRITIC_HEAD missing: {head_p}")
    return enc_p, head_p


def collect_forwarded_engine_env(
    environ: Optional[Mapping[str, str]] = None,
    *,
    validate: bool = False,
) -> Dict[str, str]:
    """Return ONLY whitelisted non-empty v23/v24/v25 engine feature flags for remote SSH forwarding."""
    src = os.environ if environ is None else environ
    if validate:
        validate_engine_env_contract(src)
    out: Dict[str, str] = {}
    for key in FORWARDED_ENGINE_ENV_KEYS:
        val = str(src.get(key, "") or "").strip()
        if val != "":
            out[key] = val
    ens_paths = parse_local_ensemble_weights(src)
    if ens_paths:
        out["CIV5_FC_ENSEMBLE_SHA256"] = ",".join(fc_eval.sha256_file(p)[:16] for p in ens_paths)
    critic_enc, critic_head = parse_local_critic_files(src)
    if critic_enc is not None and critic_head is not None:
        out["CIV5_FC_CRITIC_SHA256"] = (
            f"{fc_eval.sha256_file(critic_enc)[:16]},{fc_eval.sha256_file(critic_head)[:16]}"
        )
    return out


def assert_no_stop_on_seat0_dead(environ: Optional[Mapping[str, str]] = None) -> None:
    """Reject truthy `CIV5_STOP_ON_SEAT0_DEAD` on official/virgin gates to guarantee exact BNW outcomes."""
    src = os.environ if environ is None else environ
    raw = str(src.get("CIV5_STOP_ON_SEAT0_DEAD", "") or "").strip().lower()
    if raw not in ("", "0", "false", "no", "off"):
        raise ValueError(
            f"Refusing CIV5_STOP_ON_SEAT0_DEAD={src.get('CIV5_STOP_ON_SEAT0_DEAD')!r} on official/virgin gate evals; "
            "unset CIV5_STOP_ON_SEAT0_DEAD to preserve exact BNW outcomes."
        )


def assert_binary_supports_plan_bias(binary: Path, environ: Optional[Mapping[str, str]] = None) -> None:
    """Bug #254 permanent fail-closed guard: reject CIV5_FC_PLAN_BIAS modes absent from the compiled binary.

    Compiled binaries silently parse unknown ParsePlanBiasMode() strings to PLAN_BIAS_NONE (0),
    turning planned treatment arms into silent no-ops if the binary predates new modes.
    """
    src = os.environ if environ is None else environ
    mode = str(src.get("CIV5_FC_PLAN_BIAS", "") or "").strip()
    window_keys = [
        k for k in ("CIV5_FC_PLAN_START_TURN", "CIV5_FC_PLAN_END_TURN", "CIV5_FC_PLAN_SUB_MASK")
        if str(src.get(k, "") or "").strip() != ""
    ]
    if (not mode or mode.lower() == "none") and not window_keys:
        return
    bin_path = Path(binary)
    if not bin_path.is_file():
        raise FileNotFoundError(f"Cannot verify CIV5_FC_PLAN_BIAS support; binary missing: {bin_path}")
    blob = bin_path.read_bytes()
    if mode and mode.lower() != "none":
        needle = mode.lower().encode("ascii", errors="ignore")
        if not needle or needle not in blob:
            raise ValueError(
                f"Binary {bin_path} does NOT contain CIV5_FC_PLAN_BIAS mode {mode!r} "
                "(would silently parse to PLAN_BIAS_NONE=0; Bug #254). Rebuild binary or use a supported mode."
            )
    for k in window_keys:
        if k.encode("ascii") not in blob:
            raise ValueError(
                f"Binary {bin_path} does NOT contain env symbol {k!r} "
                "(would be silently ignored; Bug #254). Rebuild binary before launching."
            )


# Bug #245/#248 permanent guardrail: canonical v23..v26 pure-neural engine env flags.
# Omitting V24_PLAN_PERSIST/V24_RIVAL_OBS/V25_NAVAL_ECON/V26_SPACE_CONV or enabling closed
# TACTICS=6 silently collapses Emperor win rate from ~28-31% down to ~2.4%.
CANONICAL_V26_PURE_NEURAL_ENV: Dict[str, str] = {
    "CIV5_FC_V23_INTERFACE": "1",
    "CIV5_FC_V24_PLAN_PERSIST": "1",
    "CIV5_FC_V24_PLAN_EMA": "0.15",
    "CIV5_FC_V24_RIVAL_OBS": "1",
    "CIV5_FC_V25_NAVAL_ECON": "1",
    "CIV5_FC_V25_SAFE_EMERG_SS": "0",
    "CIV5_FC_VARLEN_WORLD": "1",
    "CIV5_FC_V26_SPACE_CONV": "1",
    "CIV5_FC_PATH2_SPACE": "0",
    "CIV5_FC_PATH2_MACRO": "0",
    "CIV5_FC_PATH2_WORKERS": "0",
    "CIV5_FC_PATH2_TACTICS": "0",
    "CIV5_FC_PATH2_DIPLO": "0",
    "CIV5_FC_PATH2_WAR_PORTFOLIO": "off",
}


def build_canonical_v26_engine_env(
    base_environ: Optional[Mapping[str, str]] = None,
    *,
    overrides: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    """Return a clean environment dict with all canonical v23..v26 pure-neural flags set."""
    src = os.environ if base_environ is None else base_environ
    out = {k: str(v) for k, v in src.items() if not k.startswith("CIV5_")}
    out.update(CANONICAL_V26_PURE_NEURAL_ENV)
    if overrides:
        for k, v in overrides.items():
            out[str(k)] = str(v)
    validate_engine_env_contract(out)
    return out


def assert_canonical_v26_engine_env(
    environ: Optional[Mapping[str, str]] = None,
    *,
    allow_path2_tactics: bool = False,
) -> Dict[str, str]:
    """Fail-closed check that canonical v23..v26 engine flags are present (prevents Bugs #245/#248)."""
    src = os.environ if environ is None else environ
    required_one = (
        "CIV5_FC_V23_INTERFACE",
        "CIV5_FC_V24_PLAN_PERSIST",
        "CIV5_FC_V24_RIVAL_OBS",
        "CIV5_FC_V25_NAVAL_ECON",
        "CIV5_FC_VARLEN_WORLD",
        "CIV5_FC_V26_SPACE_CONV",
    )
    missing = [k for k in required_one if str(src.get(k, "")).strip() != "1"]
    if missing:
        raise ValueError(
            f"Missing canonical v26 engine env flags (=1): {missing}. "
            "Use fc_eval_fleet.build_canonical_v26_engine_env() to prevent ~30%->2% macro collapse (Bug #245/#248)."
        )
    tactics = str(src.get("CIV5_FC_PATH2_TACTICS", "0")).strip()
    if not allow_path2_tactics and tactics not in ("", "0"):
        raise ValueError(
            f"Refusing non-zero CIV5_FC_PATH2_TACTICS={tactics!r} on pure-neural v26 run "
            "(TACTICS=6 is closed; pass allow_path2_tactics=True only for explicit Path-2 ablations)."
        )
    validate_engine_env_contract(src)
    return collect_forwarded_engine_env(src)


class ShardExecutionError(RuntimeError):
    """Raised when a remote shard fails, preserving its exact exit/SSH returncode."""

    def __init__(self, message: str, *, returncode: int, shard_idx: int, vm_name: str) -> None:
        super().__init__(message)
        self.returncode = int(returncode)
        self.shard_idx = int(shard_idx)
        self.vm_name = str(vm_name)

    @property
    def is_spot_preemption(self) -> bool:
        return self.returncode == 255


def _is_preempt_rc255(exc: BaseException) -> bool:
    rc = getattr(exc, "returncode", None)
    if rc is not None:
        try:
            return int(rc) == 255
        except (TypeError, ValueError):
            return False
    return False


def _dispatch_shards_with_preempt_retry(
    chunks: Sequence[Tuple[int, int]],
    ready_vms: List[Dict[str, Any]],
    *,
    run_shard_fn: Callable[[Dict[str, Any], int, int, int], Path],
    retire_vm_fn: Callable[[Dict[str, Any]], None],
    acquire_backfill_fn: Callable[[], Optional[Dict[str, Any]]],
    on_backfill_acquired: Optional[Callable[[int, Dict[str, Any], bool], None]] = None,
    on_shard_done: Optional[Callable[[Path, float], None]] = None,
) -> Tuple[List[Path], List[float], int]:
    """Run shard jobs concurrently with Spot preemption (rc=255) recovery.

    Bug #205 fix: when all 44 fleet VMs are claimed across concurrent eval arms,
    `acquire_backfill_fn()` returns None even though this arm's own healthy
    sibling VMs finish minutes later. Wait on a deadlock-free condition variable
    for the first completed healthy sibling VM and retry the preempted shard ONCE
    on that already-prepared sibling VM before giving up.
    """
    sibling_cond = threading.Condition()
    idle_siblings: List[Dict[str, Any]] = []
    busy_siblings = len(chunks)
    preempt_retries = 0
    retry_lock = threading.Lock()

    def _finish_vm(vm: Optional[Dict[str, Any]], *, healthy: bool) -> None:
        nonlocal busy_siblings
        with sibling_cond:
            busy_siblings -= 1
            if healthy and vm is not None:
                idle_siblings.append(vm)
            sibling_cond.notify_all()

    def _wait_for_sibling_vm() -> Optional[Dict[str, Any]]:
        nonlocal busy_siblings
        with sibling_cond:
            while not idle_siblings and busy_siblings > 0:
                sibling_cond.wait(timeout=1.0)
            if idle_siblings:
                vm = idle_siblings.pop(0)
                busy_siblings += 1
                return vm
            return None

    def _worker(shard_idx: int, s0: int, cnt: int) -> Tuple[Path, float]:
        nonlocal preempt_retries, busy_siblings
        vm = ready_vms[shard_idx]
        st0 = time.monotonic()
        try:
            p = run_shard_fn(vm, shard_idx, s0, cnt)
            dur_s = max(0.0, time.monotonic() - st0)
            _finish_vm(vm, healthy=True)
            return p, dur_s
        except Exception as exc:
            if not _is_preempt_rc255(exc):
                _finish_vm(None, healthy=False)
                raise
            print(
                f"[fleet] Mid-run Spot preemption (rc=255) on {vm['name']} for shard {shard_idx}; "
                "retiring preempted VM and acquiring ONE healthy backfill VM...",
                flush=True,
            )
            retire_vm_fn(vm)
            _finish_vm(None, healthy=False)
            replacement = acquire_backfill_fn()
            reused_sibling = False
            if replacement is not None:
                with sibling_cond:
                    busy_siblings += 1
            else:
                print(
                    f"[fleet] No unclaimed backfill VM for shard {shard_idx}; "
                    "waiting for a healthy sibling VM from this arm to finish...",
                    flush=True,
                )
                replacement = _wait_for_sibling_vm()
                reused_sibling = replacement is not None
            if replacement is None:
                print(
                    f"[fleet] ERROR: No healthy backfill or sibling VM available to retry preempted shard {shard_idx}.",
                    flush=True,
                )
                raise
            with retry_lock:
                preempt_retries += 1
            if on_backfill_acquired is not None:
                on_backfill_acquired(shard_idx, replacement, reused_sibling)
            src_label = "warm sibling VM" if reused_sibling else "backfill VM"
            print(
                f"[fleet] Re-dispatching shard {shard_idx} ONCE onto {src_label} "
                f"{replacement['name']} ({replacement['zone']})...",
                flush=True,
            )
            rt0 = time.monotonic()
            try:
                p = run_shard_fn(replacement, shard_idx, s0, cnt)
                dur_s = max(0.0, time.monotonic() - rt0)
                _finish_vm(replacement, healthy=True)
                return p, dur_s
            except Exception as exc2:
                _finish_vm(None, healthy=False)
                if _is_preempt_rc255(exc2):
                    retire_vm_fn(replacement)
                raise

    out_paths: List[Path] = []
    durations: List[float] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(chunks))) as ex:
        futs = [ex.submit(_worker, i, s0, cnt) for i, (s0, cnt) in enumerate(chunks)]
        for fut in concurrent.futures.as_completed(futs):
            p, dur_s = fut.result()
            out_paths.append(p)
            durations.append(dur_s)
            if on_shard_done is not None:
                on_shard_done(p, dur_s)
    return sorted(out_paths), durations, preempt_retries


def load_spot_health(path: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """Load rolling per-VM Spot health telemetry from JSON (returns `{}` if missing/corrupt)."""
    target = Path(path) if path is not None else DEFAULT_SPOT_HEALTH_PATH
    if not target.is_file():
        return {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for vm_name, entry in raw.items():
        if isinstance(vm_name, str) and isinstance(entry, dict):
            out[vm_name] = dict(entry)
    return out


def _vm_spot_fail_rate(entry: Any) -> Optional[float]:
    if not isinstance(entry, dict):
        return None
    events = entry.get("events")
    if isinstance(events, list) and events:
        n_fail = sum(1 for e in events if not e)
        return float(n_fail) / float(len(events))
    ok_raw = entry.get("ok")
    fail_raw = entry.get("fail")
    if ok_raw is not None or fail_raw is not None:
        try:
            n_ok = max(0, int(ok_raw or 0))
            n_fail = max(0, int(fail_raw or 0))
            tot = n_ok + n_fail
            if tot > 0:
                return float(n_fail) / float(tot)
        except (TypeError, ValueError):
            pass
    fr_raw = entry.get("fail_rate")
    if fr_raw is not None:
        try:
            return float(fr_raw)
        except (TypeError, ValueError):
            return None
    return None


def _dedupe_healthy_vms(vms: Sequence[Optional[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Return unique healthy VM dicts preserving order (keyed by VM name)."""
    out: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for vm in vms:
        if not isinstance(vm, dict):
            continue
        name = str(vm.get("name") or "")
        if not name or name in seen:
            continue
        seen.add(name)
        out.append(vm)
    return out


def _validate_shard_jsonl_seeds(
    local_jsonl: Path,
    *,
    seed_start: int,
    n_seeds: int,
    shard_idx: int,
    vm_name: str,
    global_seed_start: int,
    maps: Sequence[str],
    difficulties: Sequence[str],
    paired: bool,
    mirror_seats: bool,
    fishtest: bool,
    skip_h2h: bool,
) -> None:
    """Reconcile one dispatched stage before its rows can influence any gate."""
    arms = ("challenger", "champion") if paired else ("challenger",)
    seats = (0, 1) if mirror_seats and not fishtest else (0,)
    games = [(diff, arm, seat) for diff in difficulties for arm in arms for seat in seats]
    if fishtest and not skip_h2h:
        games.extend([("h2h", "h2h_challenger", 0), ("h2h", "h2h_champion", 0)])
    pending = {
        (seed, fc_eval.assign_map_for_seed(seed, maps, global_seed_start), diff, arm, seat)
        for seed in range(seed_start, seed_start + n_seeds)
        for diff, arm, seat in games
    }

    def invalid(reason: str) -> ShardExecutionError:
        return ShardExecutionError(
            f"Shard {shard_idx} on {vm_name}: {reason}",
            returncode=1, shard_idx=shard_idx, vm_name=vm_name,
        )

    if not pending or not local_jsonl.is_file():
        raise invalid("missing shard or empty schedule")
    with local_jsonl.open(encoding="utf-8") as fp:
        for lineno, line in enumerate(fp, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                key = (row["seed"], row["map"], row["difficulty"], row["arm"], row["seat"])
                if type(row["seed"]) is not int or type(row["seat"]) is not int:
                    raise ValueError("seed and seat must be integers")
                if key not in pending:
                    raise invalid(f"unexpected or duplicate game at line {lineno}: {key!r}")
                pending.remove(key)
            except (ValueError, KeyError, TypeError) as exc:
                raise invalid(f"invalid game at line {lineno}: {exc}") from exc
    if pending:
        raise invalid(f"missing {len(pending)} scheduled games, e.g. {min(pending)!r}")


def record_spot_event(
    path: Optional[Path],
    vm_name: str,
    ok: bool,
    *,
    window: int = SPOT_HEALTH_WINDOW,
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    """Atomically record a Spot VM boot/preemption event (`ok=True/False`) into rolling `spot_health.json`."""
    target = Path(path) if path is not None else DEFAULT_SPOT_HEALTH_PATH
    win = max(1, int(window))
    eff_now = time.time() if now_ts is None else float(now_ts)
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.parent / f".{target.name}.lock"
    with _SPOT_HEALTH_LOCK:
        with fc_lab_coord._flock_path(lock_path):
            data = load_spot_health(target)
            prev = data.get(vm_name, {})
            events_raw = prev.get("events")
            if isinstance(events_raw, list):
                events = [1 if bool(e) else 0 for e in events_raw]
            else:
                prev_ok = max(0, int(prev.get("ok", 0) or 0))
                prev_fail = max(0, int(prev.get("fail", 0) or 0))
                events = ([1] * prev_ok + [0] * prev_fail)[-win:]
            events.append(1 if bool(ok) else 0)
            events = events[-win:]
            n_ok = sum(events)
            n_fail = len(events) - n_ok
            fail_rate = round(float(n_fail) / float(len(events)), 4) if events else 0.0
            entry: Dict[str, Any] = {
                "ok": n_ok,
                "fail": n_fail,
                "total": len(events),
                "fail_rate": fail_rate,
                "events": events,
                "updated_ts": round(eff_now, 3),
            }
            data[vm_name] = entry
            try:
                tmp_path = target.parent / f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp"
                tmp_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                os.replace(str(tmp_path), str(target))
            except Exception as exc:
                print(f"[fleet] WARN: failed to write spot health {target}: {exc}", flush=True)
            return entry


def load_warm_vms(
    path: Optional[Path] = None,
    *,
    now_ts: Optional[float] = None,
) -> Dict[str, Dict[str, Any]]:
    """Return unexpired warm CPU VM entries (`warm_until_ts > now`) from `runs/warm_vms.json`."""
    target = Path(path) if path is not None else DEFAULT_WARM_VMS_PATH
    if not target.is_file():
        return {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    now = time.time() if now_ts is None else float(now_ts)
    out: Dict[str, Dict[str, Any]] = {}
    for vm_name, entry in raw.items():
        if not isinstance(vm_name, str) or not isinstance(entry, dict):
            continue
        try:
            if float(entry.get("warm_until_ts", 0.0) or 0.0) > now:
                out[vm_name] = dict(entry)
        except (TypeError, ValueError):
            continue
    return out


def mark_vms_warm(
    vms: Sequence[Tuple[str, str]],
    *,
    keep_warm_sec: float,
    path: Optional[Path] = None,
    ips: Optional[Mapping[str, str]] = None,
    machine_types: Optional[Mapping[str, str]] = None,
    now_ts: Optional[float] = None,
) -> Dict[str, Dict[str, Any]]:
    """Record warm CPU VMs with a hard-capped TTL (`<= MAX_KEEP_WARM_SEC`) for fast back-to-back handoff."""
    ttl = max(0.0, min(float(keep_warm_sec), MAX_KEEP_WARM_SEC))
    if ttl <= 0.0 or not vms:
        return {}
    target = Path(path) if path is not None else DEFAULT_WARM_VMS_PATH
    now = time.time() if now_ts is None else float(now_ts)
    until = round(now + ttl, 3)
    with _WARM_VMS_LOCK:
        data = load_warm_vms(target, now_ts=now)
        for name, zone in vms:
            data[name] = {
                "zone": zone,
                "ip": str((ips or {}).get(name, "") or ""),
                "machine_type": str((machine_types or {}).get(name, VM_MACHINE_TYPES.get(name, "")) or ""),
                "marked_ts": round(now, 3),
                "warm_until_ts": until,
            }
        try:
            fc_lab_coord.write_json_atomic(target, data)
        except Exception as exc:
            print(f"[fleet] WARN: failed to write warm VMs file {target}: {exc}", flush=True)
        return data


def clear_warm_vms(
    vm_names: Sequence[str],
    *,
    path: Optional[Path] = None,
) -> None:
    """Remove stopped/retired VM names from `runs/warm_vms.json`."""
    if not vm_names:
        return
    target = Path(path) if path is not None else DEFAULT_WARM_VMS_PATH
    if not target.is_file():
        return
    with _WARM_VMS_LOCK:
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, dict):
            return
        changed = False
        for nm in vm_names:
            if nm in raw:
                raw.pop(nm, None)
                changed = True
        if changed:
            try:
                fc_lab_coord.write_json_atomic(target, raw)
            except Exception:
                pass


def order_candidate_vms(
    fleet: Sequence[Tuple[str, str]] = DEFAULT_FLEET,
    *,
    demote_stockout: bool = True,
    chronic_stockout: AbstractSet[str] = CHRONIC_STOCKOUT_VMS,
    spot_health: Optional[Dict[str, Dict[str, Any]]] = None,
    spot_health_path: Optional[Path] = None,
    fail_rate_threshold: float = SPOT_HEALTH_DEMOTE_FAIL_RATE,
    warm_vms: Optional[Mapping[str, Any]] = None,
    warm_vms_path: Optional[Path] = None,
    prefer_warm: bool = True,
    now_ts: Optional[float] = None,
) -> List[Tuple[str, str]]:
    """Order candidate VMs, prioritizing unexpired warm VMs first and demoting chronic-stockout
    VMs (`civ5-rl-big-w2`) and any VM with rolling failure rate >= `fail_rate_threshold` to the end."""
    warm_set: Set[str] = set()
    if prefer_warm:
        if warm_vms is not None:
            now = time.time() if now_ts is None else float(now_ts)
            for nm, entry in warm_vms.items():
                if not isinstance(entry, Mapping):
                    warm_set.add(nm)
                else:
                    try:
                        if float(entry.get("warm_until_ts", now + 1.0)) > now:
                            warm_set.add(nm)
                    except (TypeError, ValueError):
                        pass
        else:
            warm_set = set(load_warm_vms(warm_vms_path, now_ts=now_ts).keys())

    if not demote_stockout:
        if not warm_set:
            return list(fleet)
        return [p for p in fleet if p[0] in warm_set] + [p for p in fleet if p[0] not in warm_set]
    health = spot_health if spot_health is not None else load_spot_health(spot_health_path)
    thresh = float(fail_rate_threshold)

    warm_healthy: List[Tuple[str, str]] = []
    healthy: List[Tuple[str, str]] = []
    unhealthy_scored: List[Tuple[float, int, Tuple[str, str]]] = []
    chronic: List[Tuple[str, str]] = []

    for idx, (n, z) in enumerate(fleet):
        if n in chronic_stockout:
            chronic.append((n, z))
            continue
        fr = _vm_spot_fail_rate(health.get(n))
        if fr is not None and fr >= thresh:
            unhealthy_scored.append((fr, idx, (n, z)))
        elif n in warm_set:
            warm_healthy.append((n, z))
        else:
            healthy.append((n, z))

    unhealthy_scored.sort(key=lambda item: (item[0], item[1]))
    return warm_healthy + healthy + [pair for _fr, _idx, pair in unhealthy_scored] + chronic


DEFAULT_CANDIDATE_FLEET: Tuple[Tuple[str, str], ...] = tuple(
    order_candidate_vms(DEFAULT_FLEET, demote_stockout=True, spot_health={})
)


def physical_cores_for_machine(
    machine_type: Optional[str] = None,
    *,
    vm_name: Optional[str] = None,
    vcpus: Optional[int] = None,
) -> Optional[int]:
    """Return physical core count (vCPUs // 2 on 2-way SMT GCP instances)."""
    mt = (machine_type or "").strip().lower()
    if "/" in mt:
        mt = mt.rsplit("/", 1)[-1]
    if not mt and vm_name:
        mt = VM_MACHINE_TYPES.get(vm_name, "").lower()
    if mt in MACHINE_TYPE_PHYSICAL_CORES:
        return MACHINE_TYPE_PHYSICAL_CORES[mt]
    if mt:
        m = re.search(r"-(\d+)$", mt)
        if m:
            return max(1, int(m.group(1)) // 2)
    if vcpus is not None and int(vcpus) > 0:
        return max(1, int(vcpus) // 2)
    return None


def vcpus_for_machine(
    machine_type: Optional[str] = None,
    *,
    vm_name: Optional[str] = None,
    vcpus: Optional[int] = None,
) -> Optional[int]:
    """Return total vCPU count for a GCP machine type or catalog VM name (Bug #206)."""
    if vcpus is not None and int(vcpus) > 0:
        return int(vcpus)
    mt = (machine_type or "").strip().lower()
    if "/" in mt:
        mt = mt.rsplit("/", 1)[-1]
    if not mt and vm_name:
        mt = VM_MACHINE_TYPES.get(vm_name, "").lower()
    if mt:
        m = re.search(r"-(\d+)$", mt)
        if m:
            return max(1, int(m.group(1)))
    return None


def effective_eval_game_timeout(diffs_csv: str, requested_timeout: int = 0) -> int:
    """Return per-game timeout (sec) forwarded to fc_eval.py (auto 1500s on Immortal/Deity, Bug #206)."""
    if int(requested_timeout or 0) > 0:
        return int(requested_timeout)
    diffs = {fc_eval.normalize_difficulty(d) for d in str(diffs_csv or "").split(",") if d.strip()}
    return 1500 if (diffs & {"immortal", "deity"}) else 900


def compute_vm_workers(
    requested_workers: int,
    *,
    physical_cores: bool = False,
    machine_type: Optional[str] = None,
    vm_name: Optional[str] = None,
    vcpus: Optional[int] = None,
) -> int:
    """Compute effective worker concurrency for one VM.

    When `physical_cores=False` (default), caps workers to actual VM vCPUs when known
    (Bug #206: prevents 96 workers oversubscribing 56/60/64-vCPU Spot VMs and causing
    900s timeouts on Deity). When `physical_cores=True`, caps workers to physical cores.
    """
    req = max(1, int(requested_workers))
    if not physical_cores:
        vc = vcpus_for_machine(machine_type, vm_name=vm_name, vcpus=vcpus)
        return max(1, min(req, vc)) if vc is not None else req
    phys = physical_cores_for_machine(machine_type, vm_name=vm_name, vcpus=vcpus)
    if phys is None:
        return req
    return max(1, min(req, phys))


def validate_binary_path(binary: str) -> str:
    """Validate remote binary path and reject any volatile `/dev/shm/` path with `ValueError`."""
    raw = str(binary or DEFAULT_BIN).strip()
    if not raw:
        return DEFAULT_BIN
    norm = os.path.normpath(raw)
    if raw == "/dev/shm" or raw.startswith("/dev/shm/") or norm == "/dev/shm" or norm.startswith("/dev/shm/"):
        raise ValueError(
            f"Refusing volatile /dev/shm binary path '{raw}'. "
            f"Stage binaries in persistent '{PERSISTENT_BIN_DIR}/' instead "
            "(systemd RemoveIPC can wipe /dev/shm on SSH logout)."
        )
    return raw


def resolve_remote_binary_path(
    binary: str,
    *,
    persistent_bin_dir: str = PERSISTENT_BIN_DIR,
    persistent_dir_exists: bool = True,
) -> str:
    """Resolve and validate the remote staging path for the C++ binary.

    Strictly rejects any volatile `/dev/shm/` path with a clear `ValueError`.
    """
    _ = (persistent_bin_dir, persistent_dir_exists)
    return validate_binary_path(binary)


def ensure_remove_ipc_disabled_cmd() -> str:
    """Return an idempotent shell snippet ensuring `/etc/systemd/logind.conf.d/99-civrl.conf`
    sets `RemoveIPC=no` (best-effort non-fatal if passwordless sudo is unavailable)."""
    return (
        "if ! grep -Eq '^[[:space:]]*RemoveIPC=no([[:space:]]|$)' "
        "/etc/systemd/logind.conf.d/99-civrl.conf 2>/dev/null; then "
        "(sudo -n mkdir -p /etc/systemd/logind.conf.d && "
        "printf '[Login]\\nRemoveIPC=no\\n' | sudo -n tee /etc/systemd/logind.conf.d/99-civrl.conf >/dev/null && "
        "(sudo -n systemctl reload-or-restart systemd-logind 2>/dev/null || "
        "sudo -n systemctl kill -s HUP systemd-logind 2>/dev/null || true)) || true; "
        "fi"
    )


def parse_fallback_vms(
    spec: str,
    *,
    fleet: Sequence[Tuple[str, str]] = DEFAULT_FLEET,
    exclude: AbstractSet[str] = frozenset(),
    spot_health: Optional[Dict[str, Dict[str, Any]]] = None,
    spot_health_path: Optional[Path] = None,
) -> List[Tuple[str, str]]:
    """Parse `--fallback-vms` (`auto` or comma-separated `name` / `name:zone`) with unhealthy/stockout VMs last."""
    raw = (spec or "").strip()
    if not raw:
        return []
    if raw.lower() == "auto":
        return [
            (n, z)
            for n, z in order_candidate_vms(
                fleet,
                demote_stockout=True,
                spot_health=spot_health,
                spot_health_path=spot_health_path,
            )
            if n not in exclude
        ]
    zone_by_name = dict(fleet)
    seen: Set[str] = set(exclude)
    parsed: List[Tuple[str, str]] = []
    for tok in raw.split(","):
        item = tok.strip()
        if not item:
            continue
        if ":" in item:
            name, zone = item.split(":", 1)
            name, zone = name.strip(), zone.strip()
        else:
            name = item
            zone = zone_by_name.get(name, "")
            if not zone:
                raise ValueError(f"Unknown fallback VM '{name}' (specify as 'name:zone' or use a DEFAULT_FLEET VM)")
        if name in seen:
            continue
        seen.add(name)
        parsed.append((name, zone))
    return order_candidate_vms(
        parsed,
        demote_stockout=True,
        spot_health=spot_health,
        spot_health_path=spot_health_path,
    )


def plan_futility_stages(
    difficulties: Sequence[str],
    *,
    enabled: bool = False,
) -> Tuple[List[str], List[str]]:
    """Split a multi-difficulty gate into Stage 1 (`prince,king`) and Stage 2 (`emperor,deity,...`).

    Both stages are returned in LPT order (`king,prince` and `deity,immortal,emperor`).
    If `enabled=False` or the gate does not span both Stage-1 and Stage-2 difficulties,
    returns `(all_diffs_lpt, [])` for standard single-stage execution.
    """
    norm = [fc_eval.normalize_difficulty(d) for d in difficulties if str(d).strip()]
    # Deduplicate while preserving canonical names
    unique_diffs = list(dict.fromkeys(norm))
    stage1_set = {"prince", "king"}
    stage2_set = {"emperor", "immortal", "deity"}
    if enabled and stage1_set.issubset(set(unique_diffs)) and any(d in stage2_set for d in unique_diffs):
        s1 = fc_eval.sort_difficulties_lpt([d for d in unique_diffs if d in stage1_set])
        s2 = fc_eval.sort_difficulties_lpt([d for d in unique_diffs if d not in stage1_set])
        return s1, s2
    return fc_eval.sort_difficulties_lpt(unique_diffs), []


@contextlib.contextmanager
def _termination_signal_guard(label: str = "fleet") -> Iterator[None]:
    """Install SIGTERM + SIGHUP handlers that raise SystemExit so `finally:` VM teardown always runs.

    Restores previous handlers cleanly on exit. Safe to call from non-main threads (no-op).
    Ignores duplicate termination signals once teardown has already been triggered.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    sigs = [s for s in (getattr(signal, "SIGTERM", None), getattr(signal, "SIGHUP", None)) if s is not None]
    prev_handlers: Dict[int, Any] = {}
    triggered = {"done": False}

    def _handle_signal(signum: int, _frame: Any) -> None:
        try:
            sig_name = signal.Signals(signum).name
        except Exception:
            sig_name = str(signum)
        if triggered["done"]:
            print(f"[{label}] Ignoring duplicate {sig_name} while VM teardown is in progress.", flush=True)
            return
        triggered["done"] = True
        print(f"[{label}] Caught {sig_name} (signum={signum}); raising SystemExit for clean VM teardown.", flush=True)
        raise SystemExit(128 + int(signum))

    for sig in sigs:
        prev_handlers[sig] = signal.getsignal(sig)
        signal.signal(sig, _handle_signal)
    try:
        yield
    finally:
        for sig, prev in prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except Exception:
                pass


def _gcloud_auth_args() -> List[str]:
    args = [f"--project={GCP_PROJECT}"]
    if GCP_ACCOUNT:
        args.append(f"--account={GCP_ACCOUNT}")
    return args


_SSH_MUX_OPTS: Tuple[str, ...] = (
    "-o",
    "ControlMaster=auto",
    "-o",
    "ControlPersist=600",
    "-o",
    "ControlPath=/tmp/civ5_eval_ssh_%C",
)


def _ssh_base(ip: str, *, connect_timeout: int = 15) -> List[str]:
    ct = max(1, int(connect_timeout))
    return [
        "ssh",
        "-n",
        "-i",
        SSH_KEY,
        "-o",
        "BatchMode=yes",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        f"ConnectTimeout={ct}",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
        *_SSH_MUX_OPTS,
        f"guido@{ip}",
    ]


def _scp_to(
    local_paths: Sequence[Path],
    ip: str,
    remote_dir: str,
    *,
    timeout: float = SCP_TIMEOUT_SEC,
) -> None:
    cmd = [
        "scp",
        "-q",
        "-i",
        SSH_KEY,
        "-o",
        "BatchMode=yes",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
        *_SSH_MUX_OPTS,
        *[str(p) for p in local_paths],
        f"guido@{ip}:{remote_dir}",
    ]
    subprocess.run(cmd, check=True, timeout=timeout)


def _scp_from(
    ip: str,
    remote_path: str,
    local_path: Path,
    *,
    timeout: float = SCP_TIMEOUT_SEC,
) -> None:
    cmd = [
        "scp",
        "-q",
        "-i",
        SSH_KEY,
        "-o",
        "BatchMode=yes",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
        *_SSH_MUX_OPTS,
        f"guido@{ip}:{remote_path}",
        str(local_path),
    ]
    subprocess.run(cmd, check=True, timeout=timeout)


def _remote_weight_names(checkpoint: str, champion: Optional[str]) -> Tuple[str, Optional[str]]:
    # Preserve basenames used by single-arm collectors and other fleet clients.
    if checkpoint == champion:
        return "challenger.cvfc", "champion.cvfc"
    return checkpoint, champion


def _candidate_remote_binary_paths(binary: str) -> List[str]:
    """Ordered remote binary paths, falling back to writable worker dirs when requested parent is root-owned (Bug #164)."""
    name = Path(binary).name
    out: List[str] = [binary]
    for fb in (f"/home/guido/civ5-work/bin/{name}", f"/tmp/fc_fleet_bin/{name}"):
        if fb not in out:
            out.append(fb)
    return out


def _probe_remote_binary(
    ip: str,
    candidates: Sequence[str],
    expected_sha: str,
    *,
    connect_timeout: int,
    cmd_timeout: float,
) -> Tuple[int, Optional[str], str]:
    """Check candidate remote paths in one SSH call; returns `(rc, matched_path, reason)`."""
    checks = (
        "found=0; "
        + " ".join(
            f"if [ -x {shlex.quote(p)} ]; then echo \"FOUND {p} $(sha256sum {shlex.quote(p)} | awk '{{print $1}}')\"; found=1; fi;"
            for p in candidates
        )
        + " if [ $found -eq 0 ]; then echo NEED_BIN; fi"
    )
    chk = subprocess.run(
        [*_ssh_base(ip, connect_timeout=connect_timeout), checks],
        capture_output=True,
        text=True,
        timeout=cmd_timeout,
    )
    if chk.returncode != 0:
        return chk.returncode, None, "ssh_error"
    stale_shas: List[str] = []
    for raw_line in chk.stdout.splitlines():
        line = raw_line.strip()
        if not line or line == "NEED_BIN":
            continue
        parts = line.split()
        if len(parts) == 3 and parts[0] == "FOUND":
            cand_path, rem_sha = parts[1], parts[2]
        elif len(parts) == 1 and candidates:
            cand_path, rem_sha = candidates[0], parts[0]
        else:
            continue
        if not expected_sha or rem_sha == expected_sha:
            return 0, cand_path, "ok"
        stale_shas.append(f"{cand_path}:{rem_sha[:12]}")
    if stale_shas:
        return 0, None, f"stale sha ({', '.join(stale_shas)} != {expected_sha[:12]})"
    return 0, None, "missing"


def _upload_verified_binary_with_fallback(
    ip: str,
    name: str,
    local_bin: Path,
    candidates: Sequence[str],
    expected_sha: str,
    reason: str,
) -> Optional[str]:
    """Upload `local_bin` to the first writable remote candidate path (atomic install + sha verify)."""
    last_exc: Optional[Exception] = None
    for idx, cand in enumerate(candidates):
        if idx == 0:
            print(
                f"[fleet] {name} uploading verified binary {local_bin.name} -> {cand} ({reason})...",
                flush=True,
            )
        else:
            print(
                f"[fleet] {name} retrying binary upload to writable fallback {cand}...",
                flush=True,
            )
        tmp_remote = f"{cand}.tmp.{os.getpid()}"
        try:
            subprocess.run(
                [*_ssh_base(ip), f"mkdir -p {shlex.quote(str(Path(cand).parent))}"],
                check=True,
                capture_output=True,
                text=True,
                timeout=SSH_PREP_TIMEOUT_SEC,
            )
            _scp_to([local_bin], ip, tmp_remote, timeout=SCP_TIMEOUT_SEC)
            verify_cmd = f"chmod +x {shlex.quote(tmp_remote)}"
            if expected_sha:
                verify_cmd += f' && test "$(sha256sum {shlex.quote(tmp_remote)} | awk \'{{print $1}}\')" = {shlex.quote(expected_sha)}'
            verify_cmd += f" && mv -f {shlex.quote(tmp_remote)} {shlex.quote(cand)}"
            subprocess.run(
                [*_ssh_base(ip), verify_cmd],
                check=True,
                capture_output=True,
                text=True,
                timeout=SSH_PREP_TIMEOUT_SEC,
            )
            return cand
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            last_exc = exc
            stderr_snip = ""
            if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
                stderr_snip = f" ({exc.stderr.strip()[:120]})"
            print(f"[fleet] {name} upload to {cand} failed{stderr_snip}", flush=True)
    print(f"[fleet] {name} binary upload failed on all candidate paths ({last_exc}); skipping VM.", flush=True)
    return None


def _start_and_prepare_vm(
    name: str,
    zone: str,
    *,
    binary: str,
    checkpoint: Path,
    champion: Optional[Path],
    run_id: str,
    ssh_boot_timeout_sec: float = SSH_BOOT_TIMEOUT_SEC,
    claims_dir: Path = DEFAULT_CLAIMS_DIR,
) -> Optional[Dict[str, Any]]:
    fc_lab_coord.require_vm_budget(claims_dir)
    binary = validate_binary_path(binary)
    t0 = time.monotonic()
    acct_args = _gcloud_auth_args()
    already_running = False
    pre_ip = ""
    pre_machine_type = VM_MACHINE_TYPES.get(name, "")
    try:
        pre = subprocess.run(
            [
                "gcloud",
                "compute",
                "instances",
                "describe",
                name,
                f"--zone={zone}",
                *acct_args,
                "--format=value(status,networkInterfaces[0].accessConfigs[0].natIP,machineType.basename())",
            ],
            capture_output=True,
            text=True,
            timeout=min(20.0, GCLOUD_DESCRIBE_TIMEOUT_SEC),
        )
        if pre.returncode == 0:
            pfields = pre.stdout.strip().split()
            if pfields and pfields[0].upper() == "RUNNING":
                already_running = True
                if len(pfields) >= 2:
                    pre_ip = pfields[1]
                if len(pfields) >= 3 and pfields[2]:
                    pre_machine_type = pfields[2]
                print(f"[fleet] {name} ({zone}) already RUNNING (warm hit — skipping cold boot).", flush=True)
    except (subprocess.TimeoutExpired, OSError):
        pass

    # A halt can arrive during describe, even after a successful lease.
    fc_lab_coord.require_vm_budget(claims_dir)
    if not already_running:
        try:
            r = subprocess.run(
                ["gcloud", "compute", "instances", "start", name, f"--zone={zone}", *acct_args, "--quiet"],
                capture_output=True,
                text=True,
                timeout=GCLOUD_START_TIMEOUT_SEC,
            )
        except subprocess.TimeoutExpired:
            print(
                f"[fleet] {name} ({zone}) timed out starting after {GCLOUD_START_TIMEOUT_SEC:.0f}s.",
                flush=True,
            )
            return None
        if r.returncode != 0:
            print(f"[fleet] {name} ({zone}) failed to start (Spot stockout?): {r.stderr.strip()[:160]}", flush=True)
            return None

    boot_timeout = max(1.0, float(ssh_boot_timeout_sec))
    boot_deadline = time.monotonic() + boot_timeout
    ip = pre_ip
    machine_type = pre_machine_type
    effective_binary = binary
    local_bin = Path(binary) if Path(binary).is_file() else (REPO_ROOT / "runs" / "bin" / Path(binary).name)
    expected_sha = ""
    if local_bin.is_file():
        import hashlib
        expected_sha = hashlib.sha256(local_bin.read_bytes()).hexdigest()
    remote_bin_candidates = _candidate_remote_binary_paths(binary)

    ssh_ready = False
    while True:
        remaining = boot_deadline - time.monotonic()
        if remaining <= 0.0:
            break
        if not ip:
            try:
                d = subprocess.run(
                    [
                        "gcloud",
                        "compute",
                        "instances",
                        "describe",
                        name,
                        f"--zone={zone}",
                        *acct_args,
                        "--format=value(networkInterfaces[0].accessConfigs[0].natIP,machineType.basename())",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=min(GCLOUD_DESCRIBE_TIMEOUT_SEC, max(1.0, remaining)),
                )
            except subprocess.TimeoutExpired:
                sleep_s = min(3.0, max(0.0, boot_deadline - time.monotonic()))
                if sleep_s <= 0.0:
                    break
                time.sleep(sleep_s)
                continue

            fields = d.stdout.strip().split()
            ip = fields[0] if fields else ""
            if len(fields) >= 2 and fields[1]:
                machine_type = fields[1]

        if ip:
            remaining = boot_deadline - time.monotonic()
            if remaining <= 0.0:
                break
            try:
                chk_rc, matched_path, probe_reason = _probe_remote_binary(
                    ip,
                    remote_bin_candidates,
                    expected_sha,
                    connect_timeout=min(15, max(1, int(remaining))),
                    cmd_timeout=min(SSH_PREP_TIMEOUT_SEC, max(1.0, remaining)),
                )
            except subprocess.TimeoutExpired:
                sleep_s = min(3.0, max(0.0, boot_deadline - time.monotonic()))
                if sleep_s <= 0.0:
                    break
                time.sleep(sleep_s)
                continue

            if chk_rc == 0 and matched_path is not None:
                effective_binary = matched_path
                ssh_ready = True
                break
            elif chk_rc == 0 and local_bin.is_file():
                uploaded_path = _upload_verified_binary_with_fallback(
                    ip,
                    name,
                    local_bin,
                    remote_bin_candidates,
                    expected_sha,
                    probe_reason,
                )
                if uploaded_path is None:
                    return {"name": name, "zone": zone, "ip": ip, "usable": False}
                effective_binary = uploaded_path
                ssh_ready = True
                break
            elif chk_rc == 0:
                print(f"[fleet] {name} missing binary {effective_binary}; skipping.", flush=True)
                return {"name": name, "zone": zone, "ip": ip, "usable": False}

        sleep_s = min(3.0, max(0.0, boot_deadline - time.monotonic()))
        if sleep_s <= 0.0:
            break
        time.sleep(sleep_s)

    if not ssh_ready:
        print(f"[fleet] {name} SSH timeout after {boot_timeout:.0f}s boot wait.", flush=True)
        return {"name": name, "zone": zone, "ip": ip, "usable": False}

    remote_root = f"/tmp/fc_fleet_{run_id}"
    subprocess.run(
        [
            *_ssh_base(ip),
            f"mkdir -p {remote_root}/scripts {remote_root}/src/civ_ai/civ5/eval {remote_root}/weights {remote_root}/out && "
            f"touch {remote_root}/src/civ_ai/__init__.py {remote_root}/src/civ_ai/civ5/__init__.py {remote_root}/src/civ_ai/civ5/eval/__init__.py && "
            f"({ensure_remove_ipc_disabled_cmd()})",
        ],
        check=True,
        timeout=SSH_PREP_TIMEOUT_SEC,
    )
    _scp_to([REPO_ROOT / "scripts" / "fc_eval.py"], ip, f"{remote_root}/scripts/fc_eval.py", timeout=SCP_TIMEOUT_SEC)
    _scp_to(
        [REPO_ROOT / "src" / "civ_ai" / "civ5" / "eval" / "stats_ci.py"],
        ip,
        f"{remote_root}/src/civ_ai/civ5/eval/stats_ci.py",
        timeout=SCP_TIMEOUT_SEC,
    )

    # Different lineages commonly export the same basename, e.g. pi_0004.cvfc.
    names = _remote_weight_names(checkpoint.name, champion.name if champion else None)
    for weight_name, local in zip(names, (checkpoint, champion)):
        if local is None:
            continue
        remote = f"{remote_root}/weights/{weight_name}"
        _scp_to([local], ip, remote, timeout=SCP_TIMEOUT_SEC)
        digest = fc_eval.sha256_file(local)
        subprocess.run(
            [*_ssh_base(ip), f'test "$(sha256sum {shlex.quote(remote)} | cut -d " " -f1)" = {digest}'],
            check=True, timeout=SSH_PREP_TIMEOUT_SEC,
        )
    ens_locals = parse_local_ensemble_weights()
    ens_remote_paths: List[str] = []
    for ens_name, ens_local in zip(remote_ensemble_weight_names(ens_locals), ens_locals):
        remote = f"{remote_root}/weights/{ens_name}"
        _scp_to([ens_local], ip, remote, timeout=SCP_TIMEOUT_SEC)
        digest = fc_eval.sha256_file(ens_local)
        subprocess.run(
            [*_ssh_base(ip), f'test "$(sha256sum {shlex.quote(remote)} | cut -d " " -f1)" = {digest}'],
            check=True, timeout=SSH_PREP_TIMEOUT_SEC,
        )
        ens_remote_paths.append(remote)
    critic_enc_local, critic_head_local = parse_local_critic_files()
    critic_enc_remote = ""
    critic_head_remote = ""
    if critic_enc_local is not None and critic_head_local is not None:
        for tag_c, local_c in (("critic_enc", critic_enc_local), ("critic_head", critic_head_local)):
            remote_c = f"{remote_root}/weights/{tag_c}_{local_c.name}"
            _scp_to([local_c], ip, remote_c, timeout=SCP_TIMEOUT_SEC)
            digest_c = fc_eval.sha256_file(local_c)
            subprocess.run(
                [*_ssh_base(ip), f'test "$(sha256sum {shlex.quote(remote_c)} | cut -d " " -f1)" = {digest_c}'],
                check=True, timeout=SSH_PREP_TIMEOUT_SEC,
            )
            if tag_c == "critic_enc":
                critic_enc_remote = remote_c
            else:
                critic_head_remote = remote_c
    print(f"[fleet] {name} ({zone}, {ip}, {machine_type or 'unknown'}) ready in {time.monotonic() - t0:.1f}s", flush=True)
    return {
        "name": name,
        "zone": zone,
        "ip": ip,
        "remote_root": remote_root,
        "machine_type": machine_type,
        "binary": effective_binary,
        "ensemble_remote_weights": ":".join(ens_remote_paths),
        "critic_enc_remote": critic_enc_remote,
        "critic_head_remote": critic_head_remote,
        "usable": True,
    }


def _stop_vm(
    name: str,
    zone: str,
    *,
    timeout: float = GCLOUD_STOP_TIMEOUT_SEC,
    retries: int = 1,
    retry_delay_sec: float = 2.0,
) -> bool:
    """Stop a Spot VM with explicit timeout and one retry on transient failure.

    Returns True ONLY if `gcloud compute instances stop` exited with returncode 0.
    """
    cmd = [
        "gcloud",
        "compute",
        "instances",
        "stop",
        name,
        f"--zone={zone}",
        *_gcloud_auth_args(),
        "--quiet",
    ]
    attempts = max(1, int(retries) + 1)
    last_err = ""
    for attempt in range(1, attempts + 1):
        try:
            r = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if r.returncode == 0:
                return True
            last_err = f"rc={r.returncode}: {(r.stderr or r.stdout or '').strip()[:240]}"
        except subprocess.TimeoutExpired:
            last_err = f"timeout after {timeout:.0f}s"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        if attempt < attempts:
            print(
                f"[fleet] WARN: stop {name} ({zone}) attempt {attempt}/{attempts} failed ({last_err}); retrying...",
                flush=True,
            )
            if retry_delay_sec > 0:
                time.sleep(retry_delay_sec)
    print(
        f"[fleet] WARNING: FAILED to stop {name} ({zone}) after {attempts} attempt(s) ({last_err}). "
        "VM MAY STILL BE RUNNING — NOT marking $0.00/hr!",
        flush=True,
    )
    return False


def select_and_claim_vms(
    *,
    fleet: Sequence[Tuple[str, str]] = DEFAULT_FLEET,
    vms: int,
    fleet_offset: int = 0,
    use_claims: bool = False,
    claims_dir: Path = DEFAULT_CLAIMS_DIR,
    claim_owner: str = "",
    claim_ttl_sec: float = 3600.0,
    pid: Optional[int] = None,
    note: str = "",
    now_ts: Optional[float] = None,
    demote_stockout: bool = True,
    spot_health: Optional[Dict[str, Dict[str, Any]]] = None,
    spot_health_path: Optional[Path] = None,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], str]:
    """Select target VMs from `fleet`, optionally acquiring atomic `fc_lab_coord` leases.

    By default (`demote_stockout=True`), chronic-stockout VMs (`civ5-rl-big-w2`) and any VM
    with >=30% failure rate in `spot_health.json` are demoted to the end of candidate ordering.
    When `use_claims=True`, wraps from `fleet_offset` across `fleet`, skipping any VM
    already leased by another track, and returns ONLY VMs successfully claimed so the
    caller never starts or stops VMs owned by another track.
    Returns `(target_vms, claimed_vms, effective_owner)`.
    """
    fc_lab_coord.require_vm_budget(claims_dir)
    candidates = order_candidate_vms(
        fleet,
        demote_stockout=demote_stockout,
        spot_health=spot_health,
        spot_health_path=spot_health_path,
    )
    if not candidates:
        return [], [], claim_owner
    off = max(0, min(int(fleet_offset), len(candidates) - 1))
    desired = max(1, min(int(vms), len(candidates)))
    if not use_claims:
        target = list(candidates[off : off + max(1, min(int(vms), len(candidates) - off))])
        return target, [], claim_owner

    effective_owner = claim_owner or f"fc_eval_fleet:{os.getpid()}"
    ordered = list(candidates[off:]) + list(candidates[:off])
    claimed: List[Tuple[str, str]] = []
    for name, zone in ordered:
        ok = fc_lab_coord.claim_resource(
            claims_dir,
            name,
            owner=effective_owner,
            ttl_sec=claim_ttl_sec,
            pid=(os.getpid() if pid is None else pid),
            note=note,
            now_ts=now_ts,
        )
        if ok:
            claimed.append((name, zone))
            if len(claimed) >= desired:
                break
        else:
            print(f"[fleet] Skipping {name} ({zone}) — already claimed by another track.", flush=True)
    return list(claimed), claimed, effective_owner


def release_vm_claims(
    claimed_vms: Sequence[Tuple[str, str]],
    *,
    claims_dir: Path,
    owner: str,
) -> List[str]:
    """Release only the VM leases owned by `owner`."""
    released: List[str] = []
    for name, _zone in claimed_vms:
        if fc_lab_coord.release_claim(claims_dir, name, owner=owner):
            released.append(name)
    return released


def renew_vm_claims(
    claimed_vms: Sequence[Tuple[str, str]],
    *,
    claims_dir: Path,
    owner: str,
    ttl_sec: float = 3600.0,
    pid: Optional[int] = None,
    note: str = "",
    now_ts: Optional[float] = None,
) -> List[str]:
    """Renew active VM leases owned by `owner` during long multi-shard runs.

    Uses `fc_lab_coord.renew_claim` when available; otherwise refreshes the claim
    file atomically if still owned by `owner` (or re-acquires via `claim_resource`
    if missing/expired).
    """
    renewed: List[str] = []
    snapshot = list(claimed_vms)
    if not snapshot:
        return renewed
    eff_pid = os.getpid() if pid is None else pid
    has_renew = hasattr(fc_lab_coord, "renew_claim")
    for name, _zone in snapshot:
        ok = False
        if has_renew:
            try:
                ok = bool(
                    fc_lab_coord.renew_claim(
                        claims_dir,
                        name,
                        owner=owner,
                        ttl_sec=ttl_sec,
                        now_ts=now_ts,
                    )
                )
            except TypeError:
                try:
                    ok = bool(
                        fc_lab_coord.renew_claim(
                            claims_dir,
                            name,
                            owner=owner,
                            ttl_sec=ttl_sec,
                        )
                    )
                except Exception:
                    ok = False
            except Exception:
                ok = False
        else:
            safe = fc_lab_coord._safe_resource_name(name)
            claims_root = Path(claims_dir)
            claims_root.mkdir(parents=True, exist_ok=True)
            claim_path = claims_root / f"{safe}.json"
            eff_now = time.time() if now_ts is None else float(now_ts)
            with fc_lab_coord._flock_path(claims_root / ".claims.lock"):
                if claim_path.exists():
                    try:
                        data = json.loads(claim_path.read_text(encoding="utf-8"))
                        if data.get("owner") == owner:
                            data["pid"] = eff_pid
                            data["expires_ts"] = eff_now + max(60.0, float(ttl_sec))
                            if note:
                                data["note"] = note
                            tmp_path = claims_root / f".{safe}.{os.getpid()}.{threading.get_ident()}.tmp"
                            tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
                            os.replace(str(tmp_path), str(claim_path))
                            ok = True
                    except Exception:
                        ok = False
            if not ok:
                try:
                    ok = bool(
                        fc_lab_coord.claim_resource(
                            claims_dir,
                            name,
                            owner=owner,
                            ttl_sec=ttl_sec,
                            pid=eff_pid,
                            note=note,
                            now_ts=now_ts,
                        )
                    )
                except Exception:
                    ok = False
        if ok:
            renewed.append(name)
    return renewed


@contextlib.contextmanager
def _claim_heartbeat(
    claimed_vms: Sequence[Tuple[str, str]],
    *,
    claims_dir: Path,
    owner: str,
    ttl_sec: float = 3600.0,
    note: str = "",
) -> Iterator[None]:
    """Background lease renewal loop for long multi-shard runs; stops cleanly before teardown."""
    if not claimed_vms:
        yield
        return
    interval = min(300.0, max(30.0, float(ttl_sec) / 3.0))
    stop_ev = threading.Event()

    def _loop() -> None:
        while not stop_ev.wait(interval):
            try:
                renew_vm_claims(
                    claimed_vms,
                    claims_dir=claims_dir,
                    owner=owner,
                    ttl_sec=ttl_sec,
                    note=note,
                )
            except Exception:
                pass

    t = threading.Thread(target=_loop, name="fc-claim-heartbeat", daemon=True)
    t.start()
    try:
        yield
    finally:
        stop_ev.set()
        t.join(timeout=5.0)


def _cleanup_remote_run_dir(
    vm: Dict[str, Any],
    *,
    run_id: str = "",
    timeout: float = SSH_CLEANUP_TIMEOUT_SEC,
) -> bool:
    """Best-effort removal of `/tmp/fc_fleet_<run_id>` on one remote worker (short timeout, never raises)."""
    ip = str(vm.get("ip", "")).strip()
    remote_root = str(vm.get("remote_root") or "").strip()
    if not remote_root and run_id:
        remote_root = f"/tmp/fc_fleet_{run_id}"
    if not ip or not remote_root:
        return False
    norm = os.path.normpath(remote_root)
    if not norm.startswith("/tmp/fc_fleet_") or norm == "/tmp/fc_fleet_":
        return False
    try:
        r = subprocess.run(
            [*_ssh_base(ip, connect_timeout=min(10, max(1, int(timeout)))), f"rm -rf -- {shlex.quote(norm)}"],
            capture_output=True,
            text=True,
            timeout=float(timeout),
        )
        return int(r.returncode) == 0
    except Exception:
        return False


def _cleanup_remote_run_dirs(
    vms: Sequence[Dict[str, Any]],
    *,
    run_id: str = "",
    timeout: float = SSH_CLEANUP_TIMEOUT_SEC,
) -> List[str]:
    """Best-effort cleanup of `/tmp/fc_fleet_<run_id>` across remote workers so `--keep-warm` workers stay clean."""
    cleaned: List[str] = []
    seen_targets: Set[Tuple[str, str]] = set()
    targets: List[Dict[str, Any]] = []
    for vm in vms:
        if not isinstance(vm, dict):
            continue
        ip = str(vm.get("ip", "")).strip()
        rr = str(vm.get("remote_root") or (f"/tmp/fc_fleet_{run_id}" if run_id else "")).strip()
        if not ip or not rr:
            continue
        key = (ip, os.path.normpath(rr))
        if key in seen_targets:
            continue
        seen_targets.add(key)
        targets.append(vm)
    if not targets:
        return cleaned
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(24, len(targets))) as ex:
        fut_map = {
            ex.submit(_cleanup_remote_run_dir, vm, run_id=run_id, timeout=timeout): vm
            for vm in targets
        }
        for fut, vm in fut_map.items():
            try:
                if fut.result():
                    cleaned.append(str(vm.get("name", vm.get("ip", ""))))
            except Exception:
                pass
    return cleaned


def without_released_vms(
    vms: Sequence[Tuple[str, str]], released: Sequence[Tuple[str, str]]
) -> List[Tuple[str, str]]:
    """Drop VMs whose claim was already released from a teardown list.

    A released spare can be claimed and started by another job; stopping it again at
    teardown kills that job's shard (Bug #49).
    """
    gone = {(str(n), str(z)) for n, z in released}
    return [(n, z) for n, z in vms if (str(n), str(z)) not in gone]


def _stop_zone_batch(
    zone: str,
    names: Sequence[str],
    *,
    timeout: float = GCLOUD_STOP_TIMEOUT_SEC,
) -> bool:
    """Stop all VMs in one GCP zone in a single `gcloud compute instances stop` call."""
    if not names:
        return True
    cmd = [
        "gcloud",
        "compute",
        "instances",
        "stop",
        *names,
        f"--zone={zone}",
        *_gcloud_auth_args(),
        "--quiet",
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode == 0
    except Exception:
        return False


def _stop_vms_checked(vms: Sequence[Tuple[str, str]]) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """Stop VMs in parallel — batching by GCP zone (1 wave across ~18 zones = ~45s vs ~340s) with
    automatic per-VM fallback if a zone batch fails or if `_stop_vm` is monkeypatched in tests."""
    if not vms:
        return [], []

    def _call_stop(nz: Tuple[str, str]) -> Tuple[Tuple[str, str], bool]:
        name, zone = nz
        try:
            res = _stop_vm(name, zone)
            return nz, (res is not False)
        except Exception as exc:
            print(f"[fleet] WARNING: stop {name} ({zone}) raised {type(exc).__name__}: {exc}", flush=True)
            return nz, False

    use_zone_batch = getattr(_stop_vm, "__module__", "") == __name__ and len(vms) > 1
    if not use_zone_batch:
        stopped_ok: List[Tuple[str, str]] = []
        failed_stops: List[Tuple[str, str]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(GCLOUD_STOP_MAX_WORKERS, len(vms))) as ex:
            for nz, ok in ex.map(_call_stop, vms):
                (stopped_ok if ok else failed_stops).append(nz)
        return stopped_ok, failed_stops

    by_zone: Dict[str, List[Tuple[str, str]]] = {}
    for nz in vms:
        by_zone.setdefault(str(nz[1]), []).append(nz)

    stopped_ok = []
    retry_individually: List[Tuple[str, str]] = []

    def _run_zone(item: Tuple[str, List[Tuple[str, str]]]) -> Tuple[List[Tuple[str, str]], bool]:
        z, pairs = item
        if len(pairs) == 1:
            _, ok = _call_stop(pairs[0])
            return pairs, ok
        ok = _stop_zone_batch(z, [n for n, _ in pairs])
        return pairs, ok

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(24, len(by_zone))) as ex:
        for pairs, ok in ex.map(_run_zone, list(by_zone.items())):
            if ok:
                stopped_ok.extend(pairs)
            else:
                retry_individually.extend(pairs)

    failed_stops = []
    if retry_individually:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, len(retry_individually))) as ex:
            for nz, ok in ex.map(_call_stop, retry_individually):
                (stopped_ok if ok else failed_stops).append(nz)
    return stopped_ok, failed_stops


def partition_seeds(seed_start: int, n_seeds: int, n_shards: int, align: int = 3) -> List[Tuple[int, int]]:
    """Split `[seed_start, seed_start + n_seeds)` into `<= n_shards` contiguous chunks,
    aligned to `align` (default 3 maps) whenever possible so every shard preserves exact
    Pangaea/Continents/Archipelago rotation."""
    if n_seeds <= 0 or n_shards <= 0:
        return []
    n_shards = min(n_shards, n_seeds)
    if align > 1 and n_seeds % align == 0 and (n_seeds // align) >= n_shards:
        blocks = n_seeds // align
        base_b = blocks // n_shards
        rem_b = blocks % n_shards
        chunks: List[Tuple[int, int]] = []
        cur = seed_start
        for i in range(n_shards):
            cnt = (base_b + (1 if i < rem_b else 0)) * align
            chunks.append((cur, cnt))
            cur += cnt
        return chunks
    base = n_seeds // n_shards
    rem = n_seeds % n_shards
    chunks = []
    cur = seed_start
    for i in range(n_shards):
        cnt = base + (1 if i < rem else 0)
        chunks.append((cur, cnt))
        cur += cnt
    return chunks


def _ready_vm_vcpus(vm: Mapping[str, Any]) -> int:
    v = vm.get("vcpus")
    if v:
        return max(1, int(v))
    mt = str(vm.get("machine_type") or VM_MACHINE_TYPES.get(str(vm.get("name") or ""), "") or "").split("/")[-1]
    parts = mt.rsplit("-", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return max(1, int(parts[1]))
    phys = physical_cores_for_machine(mt, vm_name=vm.get("name"))
    return max(1, int(phys * 2) if phys else 64)


def partition_seeds_weighted(
    seed_start: int,
    n_seeds: int,
    weights: Sequence[float],
    align: int = 3,
) -> List[Tuple[int, int]]:
    """Split `[seed_start, seed_start + n_seeds)` into contiguous chunks proportional to VM vCPU weights,
    aligned to `align` (default 3 maps) so heterogeneous 128/96/60-vCPU VMs finish together with zero
    straggler tail while preserving exact Pangaea/Continents/Archipelago balance."""
    n_shards = len(weights)
    if n_seeds <= 0 or n_shards <= 0:
        return []
    pos_w = [max(1.0, float(w or 1.0)) for w in weights]
    if len(set(pos_w)) <= 1:
        return partition_seeds(seed_start, n_seeds, n_shards, align=align)
    if align > 1 and n_seeds % align == 0 and (n_seeds // align) >= n_shards:
        total_blocks = n_seeds // align
        total_w = sum(pos_w)
        # Give every shard >= 1 block, then allocate remaining blocks by largest-remainder proportional share
        rem_blocks = total_blocks - n_shards
        raw_extra = [rem_blocks * (w / total_w) for w in pos_w]
        extra = [int(x) for x in raw_extra]
        leftover = rem_blocks - sum(extra)
        if leftover > 0:
            order = sorted(range(n_shards), key=lambda i: (raw_extra[i] - extra[i], pos_w[i]), reverse=True)
            for i in order[:leftover]:
                extra[i] += 1
        chunks: List[Tuple[int, int]] = []
        cur = seed_start
        for i in range(n_shards):
            cnt = (1 + extra[i]) * align
            chunks.append((cur, cnt))
            cur += cnt
        return chunks
    return partition_seeds(seed_start, n_seeds, n_shards, align=align)


def _boot_fleet_with_backfill(
    primary_vms: Sequence[Tuple[str, str]],
    *,
    desired_vms: int,
    fallback_vms: Sequence[Tuple[str, str]],
    binary: str,
    checkpoint: Path,
    champion: Optional[Path],
    run_id: str,
    ssh_boot_timeout_sec: float = SSH_BOOT_TIMEOUT_SEC,
    use_claims: bool = False,
    claims_dir: Path = DEFAULT_CLAIMS_DIR,
    claim_owner: str = "",
    claim_ttl_sec: float = 3600.0,
    note: str = "",
    started_vms: List[Tuple[str, str]],
    claimed_vms: List[Tuple[str, str]],
    spot_health_path: Optional[Path] = None,
    attempted_vms: Optional[Set[str]] = None,
    failed_vms: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Boot primary VMs in parallel and auto-backfill stocked-out/unreachable VMs from `fallback_vms`.

    Every VM attempted is appended to `started_vms` (and claimed replacements to `claimed_vms`)
    so the caller's `finally:` block unconditionally stops and releases all started VMs.
    Records boot success/failure into `spot_health_path` when provided.
    """
    fc_lab_coord.require_vm_budget(claims_dir)
    ready_vms: List[Dict[str, Any]] = []
    attempted: Set[str] = attempted_vms if attempted_vms is not None else set()
    started_seen: Set[str] = {n for n, _z in started_vms}
    for n, z in primary_vms:
        attempted.add(n)
        if n not in started_seen:
            started_vms.append((n, z))
            started_seen.add(n)
    fallback_queue: List[Tuple[str, str]] = [
        (n, z) for n, z in fallback_vms if n not in attempted
    ]

    def _boot_batch(batch: Sequence[Tuple[str, str]]) -> List[Dict[str, Any]]:
        if not batch:
            return []
        ok_batch: List[Dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(batch)) as ex:
            futs = {
                ex.submit(
                    _start_and_prepare_vm,
                    name,
                    zone,
                    binary=binary,
                    checkpoint=checkpoint,
                    champion=champion,
                    run_id=run_id,
                    ssh_boot_timeout_sec=ssh_boot_timeout_sec,
                    claims_dir=claims_dir,
                ): (name, zone)
                for name, zone in batch
            }
            for fut in concurrent.futures.as_completed(futs):
                name, zone = futs[fut]
                try:
                    res = fut.result()
                except fc_lab_coord.BudgetHalted:
                    raise
                except Exception as exc:
                    print(
                        f"[fleet] WARN: {name} ({zone}) prep failed ({exc}); continuing with remaining VMs.",
                        flush=True,
                    )
                    res = None
                if res is not None and res.get("usable"):
                    if spot_health_path is not None:
                        record_spot_event(spot_health_path, name, True)
                    ok_batch.append(res)
                else:
                    if spot_health_path is not None:
                        record_spot_event(spot_health_path, name, False)
                    if failed_vms is not None and name not in failed_vms:
                        failed_vms.append(name)
        return ok_batch

    ready_vms.extend(_boot_batch(primary_vms))

    while len(ready_vms) < int(desired_vms) and fallback_queue:
        fc_lab_coord.require_vm_budget(claims_dir)
        needed = int(desired_vms) - len(ready_vms)
        backfill_batch: List[Tuple[str, str]] = []
        while fallback_queue and len(backfill_batch) < needed:
            cand_name, cand_zone = fallback_queue.pop(0)
            if cand_name in attempted:
                continue
            attempted.add(cand_name)
            if use_claims:
                ok = fc_lab_coord.claim_resource(
                    claims_dir,
                    cand_name,
                    owner=claim_owner,
                    ttl_sec=claim_ttl_sec,
                    pid=os.getpid(),
                    note=note,
                )
                if not ok:
                    print(
                        f"[fleet] Backfill skipping {cand_name} ({cand_zone}) — already claimed by another track.",
                        flush=True,
                    )
                    continue
                claimed_vms.append((cand_name, cand_zone))
            started_vms.append((cand_name, cand_zone))
            backfill_batch.append((cand_name, cand_zone))

        if not backfill_batch:
            break
        print(
            f"[fleet] Auto-backfilling {len(backfill_batch)} stocked-out/unreachable VM slot(s): "
            f"{[n for n, _ in backfill_batch]}",
            flush=True,
        )
        ready_vms.extend(_boot_batch(backfill_batch))

    return ready_vms


def _run_shard(
    vm: Dict[str, Any],
    *,
    shard_idx: int,
    seed_start: int,
    n_seeds: int,
    args: argparse.Namespace,
    checkpoint_name: str,
    champion_name: Optional[str],
    out_dir: Path,
    difficulties_override: Optional[str] = None,
    stage_label: str = "",
    skip_h2h: bool = False,
) -> Path:
    ip = vm["ip"]
    rr = vm["remote_root"]
    checkpoint_name, champion_name = _remote_weight_names(checkpoint_name, champion_name)
    eff_binary = vm.get("binary") or args.binary
    eff_workers = compute_vm_workers(
        args.workers_per_vm,
        physical_cores=bool(getattr(args, "physical_cores", False)),
        machine_type=vm.get("machine_type"),
        vm_name=vm.get("name"),
        vcpus=vm.get("vcpus"),
    )
    raw_diffs = difficulties_override if difficulties_override is not None else args.difficulties
    lpt_diffs = ",".join(
        fc_eval.sort_difficulties_lpt(
            [fc_eval.normalize_difficulty(d) for d in str(raw_diffs).split(",") if d.strip()]
        )
    )
    suffix = f"_{stage_label}" if stage_label else ""
    remote_out = f"{rr}/out{suffix}_s{shard_idx}"
    remote_work_fallback = f"/tmp/fc_fleet_work_{shard_idx}{suffix}"
    remote_work_shm = f"/dev/shm/fc_fleet_work_{shard_idx}{suffix}_$$"
    raw_temp = getattr(args, "temp", None)
    eff_temp = float(raw_temp) if isinstance(raw_temp, (int, float, str)) else None
    validate_engine_env_contract(os.environ, temp=eff_temp)
    engine_env = collect_forwarded_engine_env()
    engine_env.pop("CIV5_FC_ENSEMBLE_SHA256", None)
    engine_env.pop("CIV5_FC_CRITIC_SHA256", None)
    if vm.get("ensemble_remote_weights"):
        engine_env["CIV5_FC_ENSEMBLE_WEIGHTS"] = str(vm["ensemble_remote_weights"])
    if vm.get("critic_enc_remote") and vm.get("critic_head_remote"):
        engine_env["CIV5_FC_CRITIC_ENCODER"] = str(vm["critic_enc_remote"])
        engine_env["CIV5_FC_CRITIC_HEAD"] = str(vm["critic_head_remote"])
    env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in engine_env.items())
    py_entry = f"PYTHONPATH={rr}/src python3 {rr}/scripts/fc_eval.py"
    if env_prefix:
        py_entry = f"{env_prefix} {py_entry}"
    global_seed_start = int(getattr(args, "seed_start", seed_start))
    raw_gt = getattr(args, "game_timeout", 0)
    eff_game_timeout = effective_eval_game_timeout(
        lpt_diffs, int(raw_gt) if isinstance(raw_gt, (int, float)) else 0
    )
    cmd_parts = [
        py_entry,
        f"--mode {args.mode}",
        f"--binary {eff_binary}",
        f"--db-path {args.db_path}",
        f"--lua-root {args.lua_root}",
        f"--checkpoint {rr}/weights/{checkpoint_name}",
        f"--tag {args.tag}{suffix}_s{shard_idx}",
        f"--difficulties {lpt_diffs}",
        f"--maps {args.maps}",
        f"--seed-start {seed_start}",
        f"--global-seed-start {global_seed_start}",
        f"--n-seeds {n_seeds}",
        f"--turns {args.turns}",
        f"--temp {args.temp}",
        f"--feat-schema {args.feat_schema}",
        f"--workers {eff_workers}",
        f"--timeout {eff_game_timeout}",
        '--work-dir "$FC_WORK_DIR"',
        f"--out-dir {remote_out}",
        "--shard-only",
    ]
    if champion_name:
        cmd_parts.append(f"--champion {rr}/weights/{champion_name}")
    if args.mirror_seats:
        cmd_parts.append("--mirror-seats")
    if args.fast or args.no_record_fct1:
        cmd_parts.append("--no-record-fct1")
    if args.sealed:
        cmd_parts.append("--sealed")
    if getattr(args, "dev_ladder", False):
        cmd_parts.append("--dev-ladder")
    if skip_h2h:
        cmd_parts.append("--skip-h2h")
    remote_cmd = (
        f"set -euo pipefail && unset CIV5_STOP_ON_SEAT0_DEAD && mkdir -p {remote_out} && "
        f'FC_WORK_DIR={remote_work_fallback}; '
        f'if [ -d /dev/shm ] && [ -w /dev/shm ] && [ "$(df -Pm /dev/shm 2>/dev/null | awk \'NR==2{{print $4+0}}\')" -ge 4096 ]; then '
        f'FC_WORK_DIR="{remote_work_shm}"; fi; '
        f'trap \'rm -rf "$FC_WORK_DIR"\' EXIT && '
        + " ".join(cmd_parts)
    )
    t0 = time.monotonic()
    r = subprocess.run(
        [*_ssh_base(ip), remote_cmd],
        capture_output=True,
        text=True,
        timeout=SHARD_EVAL_TIMEOUT_SEC,
    )
    if r.returncode != 0:
        print(f"[fleet] shard {shard_idx} ({vm['name']}) FAILED rc={r.returncode}:\n{r.stderr[-800:]}\n{r.stdout[-800:]}", flush=True)
        raise ShardExecutionError(
            f"Shard {shard_idx} failed on {vm['name']} (rc={r.returncode})",
            returncode=r.returncode,
            shard_idx=shard_idx,
            vm_name=str(vm["name"]),
        )
    local_name = f"{stage_label}_shard_{shard_idx}_games.jsonl" if stage_label else f"shard_{shard_idx}_games.jsonl"
    local_jsonl = out_dir / local_name
    try:
        _scp_from(ip, f"{remote_out}/eval_games.jsonl", local_jsonl, timeout=SCP_TIMEOUT_SEC)
    except subprocess.CalledProcessError as exc:
        if exc.returncode == 255:
            raise ShardExecutionError(
                f"Shard {shard_idx} SCP failed on {vm['name']} (rc=255)",
                returncode=255,
                shard_idx=shard_idx,
                vm_name=str(vm["name"]),
            ) from exc
        raise
    _validate_shard_jsonl_seeds(
        local_jsonl,
        seed_start=seed_start,
        n_seeds=n_seeds,
        shard_idx=shard_idx,
        vm_name=str(vm["name"]),
        global_seed_start=global_seed_start,
        maps=[m.strip() for m in args.maps.split(",") if m.strip()] or fc_eval.MAPS_DEFAULT,
        difficulties=lpt_diffs.split(",") if lpt_diffs else [],
        paired=bool(champion_name),
        mirror_seats=args.mirror_seats,
        fishtest=args.mode == "fishtest",
        skip_h2h=skip_h2h,
    )
    print(
        f"[fleet] shard {shard_idx}{suffix} ({vm['name']}, workers={eff_workers}, seeds {seed_start}..{seed_start + n_seeds - 1}) "
        f"done in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return local_jsonl


def _load_jsonl_files(paths: Sequence[Path]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as fp:
            for line in fp:
                s = line.strip()
                if s:
                    rows.append(json.loads(s))
    return rows


def compute_fleet_overhead(
    *,
    requested_vms: int,
    ready_vms: int,
    boot_s: float,
    shard_durations: Sequence[float],
    wall_s: float,
    failed_vms: Sequence[str] = (),
    preempt_retries: int = 0,
    active_shards: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute canonical `fleet_overhead` telemetry dict for `eval_summary.json`."""
    durs = [max(0.0, float(d)) for d in shard_durations]
    if durs:
        s_min = round(min(durs), 2)
        s_mean = round(sum(durs) / float(len(durs)), 2)
        s_max = round(max(durs), 2)
    else:
        s_min = 0.0
        s_mean = 0.0
        s_max = 0.0

    eff_wall = max(0.0, float(wall_s))
    eff_boot = max(0.0, float(boot_s))
    n_slots = max(1, int(active_shards if active_shards is not None else max(1, ready_vms)))
    if eff_wall <= 0.0:
        waste_frac = 0.0
    elif not durs:
        waste_frac = 1.0
    else:
        useful_vm_s = sum(durs)
        total_vm_s = float(n_slots) * eff_wall
        waste_frac = round(max(0.0, min(1.0, 1.0 - (useful_vm_s / max(1e-9, total_vm_s)))), 4)

    dedup_failed = list(dict.fromkeys(str(v) for v in failed_vms if str(v)))
    return {
        "requested_vms": int(requested_vms),
        "ready_vms": int(ready_vms),
        "boot_s": round(eff_boot, 2),
        "shard_s_min": s_min,
        "shard_s_mean": s_mean,
        "shard_s_max": s_max,
        "wall_s": round(eff_wall, 2),
        "waste_frac": waste_frac,
        "failed_vms": dedup_failed,
        "preempt_retries": int(preempt_retries),
    }


def _engine_env_matches(row, expected):
    """Only the public difficulty feature varies across tiers of one router job."""
    if "CIV5_FC_CRITIC_SHA256" in expected:
        diff = fc_eval.critic_difficulty_id(row["difficulty"])
        if expected.get("CIV5_FC_CRITIC_DIFF_ID", diff) != diff:
            return False
        expected = dict(expected, CIV5_FC_CRITIC_DIFF_ID=diff)
    return row.get("engine_env") == expected


def merge_and_summarize(
    shard_jsonls: Sequence[Path],
    *,
    out_dir: Path,
    args: argparse.Namespace,
    wall_s: float,
    fleet_used: Sequence[str],
    futility_report: Optional[Dict[str, Any]] = None,
    sequential_futility_report: Optional[Dict[str, Any]] = None,
    fleet_overhead: Optional[Dict[str, Any]] = None,
    engine_env: Optional[Mapping[str, str]] = None,
    experiment_ledger_path: Optional[Path] = None,
    registry_db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    rows = _load_jsonl_files(shard_jsonls)
    eff_engine_env = dict(collect_forwarded_engine_env() if engine_env is None else engine_env)
    record_fct1 = not bool(getattr(args, "fast", False) or getattr(args, "no_record_fct1", False))
    if eff_engine_env:
        matched_env_rows = sum(1 for r in rows if _engine_env_matches(r, eff_engine_env))
        engine_env_verified = bool(rows) and (matched_env_rows == len(rows))
    else:
        matched_env_rows = len(rows)
        engine_env_verified = True

    games_jsonl = out_dir / "eval_games.jsonl"
    with open(games_jsonl, "w", encoding="utf-8") as fp:
        for r in rows:
            fp.write(json.dumps(r, separators=(",", ":")) + "\n")

    cand_cp_rows = [r for r in rows if r.get("arm") == "challenger"]
    champ_cp_rows = [r for r in rows if r.get("arm") == "champion"]
    cand_summary = fc_eval.summarize_arm_rows(cand_cp_rows)
    champ_summary = fc_eval.summarize_arm_rows(champ_cp_rows) if champ_cp_rows else {}
    failure_modes = fc_eval.cluster_failure_modes(cand_cp_rows)
    dev_ladder = bool(getattr(args, "dev_ladder", False))
    explicit_min_pairs = getattr(args, "min_paired_games", None)
    fleet_min_paired_games = (
        int(explicit_min_pairs)
        if explicit_min_pairs is not None
        else (fc_eval.DEFAULT_MIN_PAIRED_GAMES if dev_ladder else 100)
    )
    # The final fixed-sample test and the interim confidence sequence cover
    # the same family. --sequential-alpha only tunes the interim bounds.
    seq_n_hyp = max(1, int(getattr(args, "n_hypotheses", 1) or 1))
    gate = fc_eval.evaluate_promotion_gate(
        cand_cp_rows,
        champ_cp_rows if champ_cp_rows else None,
        gate_metric=args.gate_metric,
        target_difficulty=(args.target_difficulty or None),
        max_fair_drop_pp=getattr(args, "max_fair_drop_pp", None),
        max_bankrupt_delta_turns=getattr(args, "max_bankrupt_delta_turns", 15.0),
        min_paired_games=fleet_min_paired_games,
        max_mcnemar_p=0.05 / seq_n_hyp,
        dev_ladder=dev_ladder,
    )
    if futility_report is not None and futility_report.get("early_stop"):
        gate["verdict"] = "NO-PROMOTE"
        gate["two_tier_verdict"] = "NO-PROMOTE"
        gate["dev_anchor"] = False
        if isinstance(gate.get("checks"), dict):
            gate["checks"]["two_tier_verdict"] = "NO-PROMOTE"
            gate["checks"]["dev_anchor_eligible"] = False
        gate["stage1_futility_early_stop"] = True
        gate_reasons = [r for r in gate.get("reasons", []) if r != "ALL_COUNCIL_GUARDS_PASSED"]
        for fr in futility_report.get("reasons", []):
            if fr not in gate_reasons:
                gate_reasons.append(fr)
        gate["reasons"] = gate_reasons

    # Anytime-valid sequential confidence sequence & multiple-testing stats for paired evals
    seq_alpha = float(getattr(args, "sequential_alpha", 0.05) or 0.05)
    seq_min_pairs = max(1, int(getattr(args, "min_futility_pairs", 180) or 180))
    seq_min_imp = float(getattr(args, "sequential_min_improvement_pp", 0.0) or 0.0)
    sequential_stats: Optional[Dict[str, Any]] = None
    paired_ci = gate.get("paired_ci") if isinstance(gate, Mapping) else None
    if isinstance(paired_ci, Mapping) and int(paired_ci.get("n_pairs") or 0) > 0:
        seq_b = int(paired_ci.get("n01") or 0)
        seq_c = int(paired_ci.get("n10") or 0)
        seq_n = int(paired_ci.get("n_pairs") or 0)
        if seq_b + seq_c <= seq_n:
            sequential_stats = evaluate_sequential_futility(
                seq_b,
                seq_c,
                seq_n,
                min_pairs=seq_min_pairs,
                min_improvement_pp=seq_min_imp,
                alpha=seq_alpha,
                n_hypotheses=seq_n_hyp,
            )
    elif champ_cp_rows:
        eff_metric = str((gate.get("checks") or {}).get("gate_metric") or getattr(args, "gate_metric", "official_win"))
        seq_b, seq_c, seq_n = count_paired_outcomes_from_rows(
            rows,
            metric=eff_metric,
            target_difficulty=(getattr(args, "target_difficulty", "") or None),
        )
        if seq_n > 0:
            sequential_stats = evaluate_sequential_futility(
                seq_b,
                seq_c,
                seq_n,
                min_pairs=seq_min_pairs,
                min_improvement_pp=seq_min_imp,
                alpha=seq_alpha,
                n_hypotheses=seq_n_hyp,
            )

    if sequential_futility_report is not None and sequential_futility_report.get("decision") == "stop_futile":
        gate["verdict"] = "NO-PROMOTE"
        gate["two_tier_verdict"] = "NO-PROMOTE"
        gate["dev_anchor"] = False
        if isinstance(gate.get("checks"), dict):
            gate["checks"]["two_tier_verdict"] = "NO-PROMOTE"
            gate["checks"]["dev_anchor_eligible"] = False
        gate["sequential_futility_early_stop"] = True
        gate_reasons = [r for r in gate.get("reasons", []) if r != "ALL_COUNCIL_GUARDS_PASSED"]
        if "SEQUENTIAL_FUTILITY_EARLY_STOP" not in gate_reasons:
            gate_reasons.append("SEQUENTIAL_FUTILITY_EARLY_STOP")
        gate["reasons"] = gate_reasons

    h2h_summary = None
    if args.mode == "fishtest":
        h2h_cand = [r for r in rows if r.get("arm") == "h2h_challenger"]
        h2h_champ = [r for r in rows if r.get("arm") == "h2h_champion"]
        h2h_summary = fc_eval.summarize_fishtest_h2h(h2h_cand, h2h_champ)

    eff_ledger_raw = (
        experiment_ledger_path
        if experiment_ledger_path is not None
        else getattr(args, "experiment_ledger_path", None)
    )
    eff_ledger_path = Path(eff_ledger_raw) if eff_ledger_raw is not None else None
    cur_mode = str(getattr(args, "mode", ""))
    cur_sealed = bool(getattr(args, "sealed", False))
    cur_diffs = sorted({str(r.get("difficulty", "")).lower() for r in cand_cp_rows if r.get("difficulty")})
    raw_history = fc_eval.load_experiment_ledger(eff_ledger_path) if eff_ledger_path is not None else None
    ledger_history = (
        [
            e
            for e in raw_history
            if ("mode" not in e or str(e.get("mode", "")) == cur_mode)
            and ("sealed" not in e or bool(e.get("sealed", False)) == cur_sealed)
            and ("dev_ladder" not in e or bool(e.get("dev_ladder", False)) == dev_ladder)
        ]
        if raw_history is not None
        else None
    )
    # Let routing see all difficulty labels so it can distinguish an older
    # unlabelled ledger from a first evaluation at a new difficulty.
    routing_audit = fc_eval.compute_reward_quality_and_routing(cand_cp_rows, ledger_history=ledger_history)

    payload: Dict[str, Any] = {
        "mode": args.mode,
        "tag": args.tag,
        "dev_ladder": dev_ladder,
        "record_fct1": record_fct1,
        "engine_env": eff_engine_env,
        "engine_env_verified": engine_env_verified,
        "wall_s": round(wall_s, 1),
        "fleet_vms": list(fleet_used),
        "total_games": len(rows),
        "challenger_summary": cand_summary,
        "champion_summary": champ_summary,
        "failure_modes": failure_modes,
        "promotion_gate": gate,
        "reward_quality_and_routing": routing_audit,
        "fishtest_h2h": h2h_summary,
        "games_jsonl": str(games_jsonl),
    }
    if futility_report is not None:
        payload["futility_early_stop"] = futility_report
    if sequential_stats is not None:
        payload["sequential_stats"] = sequential_stats
    if sequential_futility_report is not None:
        payload["sequential_futility_early_stop"] = sequential_futility_report
    if fleet_overhead is not None:
        payload["fleet_overhead"] = fleet_overhead
        payload["eval_waste_frac"] = fleet_overhead["waste_frac"]
    (out_dir / "eval_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if eff_engine_env:
        status_lbl = "VERIFIED" if engine_env_verified else "MISMATCH"
        print(
            f"[fleet] engine_env {status_lbl} ({matched_env_rows}/{len(rows)} rows): {eff_engine_env}",
            flush=True,
        )

    print(f"\n=== FC_EVAL_FLEET [{args.mode}] {args.tag} ({len(rows)} games across {len(fleet_used)} VMs in {wall_s:.1f}s) ===")
    print("| arm | diff | N | OffWin% (95% Wilson) | NonTime% | VTS_Rk1% | T100_C/W | T200_Sci | BankrT | Apollo/SS_Add/Launch | cp_leak |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for arm_lbl, summ in (("challenger", cand_summary), ("champion", champ_summary)):
        for diff, d in summ.items():
            wlo, whi = d["official_win_wilson_ci95"]
            ap_str = str(d["apollo_done_count"]) if d.get("apollo_done_count") is not None else "n/a"
            ss_str = f"{d['ss_parts_added_mean']:.1f}" if d.get("ss_parts_added_mean") is not None else "n/a"
            sl_str = str(d["ss_launched_count"]) if d.get("ss_launched_count") is not None else "n/a"
            print(
                f"| {arm_lbl:10s} | {diff:6s} | {d['n']:2d} | {d['official_win_pct']:5.1f}% [{wlo:4.1f},{whi:4.1f}] | "
                f"{d['non_time_win_pct']:5.1f}% | {d['vts_rank1_pct']:5.1f}% | "
                f"{d['mean_t100_cities']:.2f}/{d['mean_t100_workers']:.1f} | {d['mean_t200_sci']:5.1f} | "
                f"{d['mean_bankrupt_turns']:5.1f} | "
                f"{ap_str}/{ss_str}/{sl_str} | "
                f"{d['total_cp_leak']} |"
            )
    if h2h_summary is not None:
        print(
            f"\n=== FISHTEST H2H === pairs={h2h_summary['n_pairs']} W/L/D={h2h_summary['paired_wld']} "
            f"elo={h2h_summary['elo_delta']:+.1f} mcnemar_p={h2h_summary['mcnemar_p']:.4f}"
        )
    print(
        f"=== PROMOTION GATE === VERDICT={gate['verdict']} deity_milestone={gate.get('deity_milestone', 'NONE')} "
        f"reasons={gate['reasons']}"
    )
    if sequential_stats is not None:
        print(
            f"=== SEQUENTIAL CS === decision={sequential_stats['decision']} "
            f"n_pairs={sequential_stats['n_pairs']} delta={sequential_stats['delta_pp']:+.2f}pp "
            f"CS=[{sequential_stats['cs_lower_pp']:+.2f}, {sequential_stats['cs_upper_pp']:+.2f}]pp "
            f"e={sequential_stats['e_value']:.2f} p_seq={sequential_stats['anytime_p']:.5f} "
            f"alpha_eff={sequential_stats['effective_alpha']:.5f} (K={sequential_stats['n_hypotheses']})"
        )
    print(
        f"[eval_routing] track={routing_audit['recommended_track']} "
        f"wr={routing_audit['primary_win_rate_pct']:.1f}% "
        f"kd={routing_audit['combat_kd_mean']} kd_pan={routing_audit['combat_kd_pangaea']} "
        f"cap_lost={routing_audit['cap_lost_frac']:.2f} "
        f"apollo={routing_audit['apollo_count']} ss_add={routing_audit['ss_parts_added']} "
        f"sat={routing_audit['shaping_cap_saturation_frac']:.2f} "
        f"auc_win={routing_audit['shaping_vs_outcome_auc']} auc_surv={routing_audit['shaping_vs_survival_auc']} "
        f"audits={routing_audit['triggered_audits']}",
        flush=True,
    )
    is_sealed_or_dev = (
        str(getattr(args, "mode", "")) == "sealed"
        or bool(getattr(args, "sealed", False))
        or dev_ladder
    )
    eff_registry_raw = (
        registry_db_path
        if registry_db_path is not None
        else getattr(args, "registry_db_path", None)
    )
    if eff_registry_raw is not None:
        eff_registry_db: Optional[Path] = Path(eff_registry_raw)
    elif eff_ledger_path is not None:
        eff_registry_db = eff_ledger_path.parent / "scientific_registry.db"
    else:
        eff_registry_db = None

    if int(routing_audit["n_games"]) > 0 and (
        (eff_ledger_path is not None and is_sealed_or_dev) or eff_registry_db is not None
    ):
        ledger_entry: Dict[str, Any] = {
            "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "tag": str(getattr(args, "tag", "")),
            "mode": cur_mode,
            "dev_ladder": dev_ladder,
            "sealed": cur_sealed,
            "difficulties": cur_diffs,
            "checkpoint": str(getattr(args, "checkpoint", "") or ""),
            "total_games": int(routing_audit["n_games"]),
            "official_wins": int(routing_audit["official_wins"]),
            "primary_win_rate_pct": float(routing_audit["primary_win_rate_pct"]),
            "win_rate_delta_pp": routing_audit["win_rate_delta_pp"],
            "mean_bankrupt_turns": float(routing_audit["mean_bankrupt_turns"]),
            "combat_kd_mean": routing_audit["combat_kd_mean"],
            "combat_kd_pangaea": routing_audit["combat_kd_pangaea"],
            "cap_lost_frac": routing_audit["cap_lost_frac"],
            "cap_lost_by_map": routing_audit["cap_lost_by_map"],
            "apollo_count": routing_audit["apollo_count"],
            "ss_parts_added": routing_audit["ss_parts_added"],
            "apollo_missing_parts": routing_audit["apollo_missing_parts"],
            "ss_add_per_apollo": routing_audit["ss_add_per_apollo"],
            "shaping_cap_saturation_frac": routing_audit["shaping_cap_saturation_frac"],
            "shaping_vs_outcome_auc": routing_audit["shaping_vs_outcome_auc"],
            "shaping_vs_survival_auc": routing_audit["shaping_vs_survival_auc"],
            "triggered_audits": list(routing_audit["triggered_audits"]),
            "recommended_track": str(routing_audit["recommended_track"]),
            "verdict": str(gate.get("verdict", "NO-PROMOTE")),
            "out_dir": str(out_dir),
        }
        if eff_ledger_path is not None and is_sealed_or_dev:
            fc_eval.append_experiment_ledger(eff_ledger_path, ledger_entry)
        if eff_registry_db is not None:
            try:
                import fc_lab_memory  # noqa: WPS433

                engine_sha = next((str(r.get("engine_hash", "")) for r in cand_cp_rows if r.get("engine_hash")), "")
                notes_parts = [f"track={ledger_entry['recommended_track']}"]
                if ledger_entry["triggered_audits"]:
                    notes_parts.append(f"audits={','.join(ledger_entry['triggered_audits'])}")
                fc_lab_memory.record_experiment(
                    tag=ledger_entry["tag"],
                    hypothesis=str(getattr(args, "hypothesis", "") or ""),
                    checkpoint=ledger_entry["checkpoint"],
                    engine_sha=engine_sha,
                    config=ledger_entry,
                    cost_usd=getattr(args, "cost_usd", None),
                    win_rate_pct=ledger_entry["primary_win_rate_pct"],
                    cap_lost_frac=ledger_entry["cap_lost_frac"],
                    combat_kd=ledger_entry["combat_kd_mean"],
                    apollo_count=ledger_entry["apollo_count"],
                    ss_parts_added=ledger_entry["ss_parts_added"],
                    verdict=ledger_entry["verdict"],
                    notes="; ".join(notes_parts),
                    ts_utc=ledger_entry["ts_utc"],
                    db_path=eff_registry_db,
                )
            except Exception as exc:
                print(
                    f"[fleet] warning: fc_lab_memory.record_experiment failed (non-fatal): {exc}",
                    flush=True,
                )
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Parallel Multi-VM Real-BNW Fleet Evaluator (~2 min for 108-216 games)")
    ap.add_argument("--mode", choices=("sealed", "fishtest", "gpu_transfer"), default="fishtest")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--champion", default="")
    ap.add_argument("--tag", default="challenger")
    ap.add_argument("--difficulties", default="prince,king")
    ap.add_argument("--maps", default="Pangaea.lua,Continents.lua,Archipelago.lua")
    ap.add_argument("--mirror-seats", action="store_true")
    ap.add_argument("--seed-start", type=int, default=810001)
    ap.add_argument("--n-seeds", type=int, default=18)
    ap.add_argument("--turns", type=int, default=360)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--feat-schema", type=int, default=2)
    ap.add_argument(
        "--vms",
        default=str(len(DEFAULT_FLEET)),
        help=f"Number of Spot VMs or comma-separated VM names to run in parallel (default: all {len(DEFAULT_FLEET)}, auto-capped to non-empty seed shards)",
    )
    ap.add_argument("--fleet-offset", type=int, default=0, help="Starting index into DEFAULT_FLEET (for disjoint parallel evals)")
    ap.add_argument("--workers-per-vm", type=int, default=96)
    ap.add_argument(
        "--game-timeout",
        type=int,
        default=0,
        help="Per-game timeout sec forwarded to fc_eval.py (0 = auto: 1500s on Immortal/Deity, 900s else)",
    )
    ap.add_argument(
        "--physical-cores",
        action="store_true",
        help="Cap per-VM workers to physical cores (64 on n2d-highcpu-128, 48 on n2-highcpu-96; enabled by --express)",
    )
    ap.add_argument(
        "--express",
        action="store_true",
        help="Zero-bias express mode: enables --physical-cores, --futility-early-stop, stockout VM demotion, and auto fallback backfill",
    )
    ap.add_argument(
        "--futility-early-stop",
        action="store_true",
        help="2-stage virgin gate: run prince,king first and halt NO-PROMOTE on strict futility before emperor,deity on warm VMs",
    )
    ap.add_argument(
        "--sequential-futility",
        action="store_true",
        help="Enable anytime-valid sequential confidence-sequence futility stopping across progressive waves on paired evals",
    )
    ap.add_argument(
        "--min-futility-pairs",
        type=int,
        default=180,
        help="Minimum paired games before anytime-valid sequential futility may halt remaining waves (default 180)",
    )
    ap.add_argument(
        "--n-hypotheses",
        type=int,
        default=1,
        help="Number of arms for Bonferroni correction of interim bounds and final McNemar threshold (default 1)",
    )
    ap.add_argument(
        "--sequential-alpha",
        type=float,
        default=0.05,
        help="Family-wise error rate alpha for anytime-valid confidence sequences (default 0.05)",
    )
    ap.add_argument(
        "--sequential-min-improvement-pp",
        type=float,
        default=0.0,
        help="Futility threshold in pp; stop_futile triggers only when CS upper bound < this threshold (default 0.0)",
    )
    ap.add_argument(
        "--sequential-waves",
        type=int,
        default=0,
        help="Number of progressive seed waves when --sequential-futility is active (0 = auto 2 waves when sample size allows, else 1)",
    )
    ap.add_argument(
        "--ssh-boot-timeout-sec",
        type=float,
        default=SSH_BOOT_TIMEOUT_SEC,
        help="Max wall-clock seconds to wait for VM SSH readiness after start (default 60)",
    )
    ap.add_argument(
        "--fallback-vms",
        default="",
        help="Optional fallback VM pool ('auto' or comma-separated VM names / name:zone) to auto-backfill stocked-out/unreachable VMs",
    )
    ap.add_argument(
        "--demote-stockout-vms",
        action="store_true",
        default=True,
        help="Demote chronic-stockout VMs (civ5-rl-big-w2) and >=30%% fail-rate VMs to the end (enabled by default)",
    )
    ap.add_argument("--binary", default=DEFAULT_BIN)
    ap.add_argument("--db-path", default=DEFAULT_DB)
    ap.add_argument("--lua-root", default=DEFAULT_LUA)
    ap.add_argument("--fast", action="store_true", help="Skip .fct1 trace recording for ~20%% faster screening")
    ap.add_argument("--no-record-fct1", action="store_true")
    ap.add_argument("--sealed", action="store_true")
    ap.add_argument("--gate-metric", choices=("non_time_win", "official_win"), default="non_time_win")
    ap.add_argument("--target-difficulty", default="")
    ap.add_argument(
        "--max-fair-drop-pp",
        type=float,
        default=None,
        help="Max allowed Fair Prince win-rate drop in pp (default: 5.0pp, or 10.0pp at N<=18 under --dev-ladder)",
    )
    ap.add_argument("--max-bankrupt-delta-turns", type=float, default=15.0)
    ap.add_argument(
        "--min-paired-games",
        type=int,
        default=None,
        help="Minimum paired games required for PROMOTE (default: 100 for official fleet promotion, 18 under --dev-ladder)",
    )
    ap.add_argument(
        "--dev-ladder",
        action="store_true",
        default=False,
        help="Enable dev-ladder promotion mode (forwarded to fc_eval.py and promotion gate evaluation)",
    )
    ap.add_argument("--strict-zero-leak", action="store_true")
    ap.add_argument("--use-claims", action="store_true", help="Acquire atomic VM leases via fc_lab_coord before booting VMs (auto-enabled when --claims-dir exists)")
    ap.add_argument("--no-claims", action="store_true", help="Disable atomic VM lease claiming even if --claims-dir exists")
    ap.add_argument("--claims-dir", type=Path, default=DEFAULT_CLAIMS_DIR, help="Directory for atomic VM claim files")
    ap.add_argument("--claim-owner", default="", help="Owner identifier for VM lease files (implies --use-claims)")
    ap.add_argument("--claim-ttl", type=float, default=3600.0, help="Lease TTL in seconds for claimed VMs (default 3600)")
    ap.add_argument(
        "--keep-warm-sec",
        type=float,
        default=float(os.environ.get("CIV5_FLEET_KEEP_WARM_SEC", "0") or 0.0),
        help="Optional warm-VM handoff TTL in seconds (0=stop immediately, capped at 360s; watchdog auto-stops on expiry)",
    )
    ap.add_argument("--spot-health-path", type=Path, default=None, help="Path to rolling spot_health.json (defaults to runs/spot_health.json)")
    ap.add_argument("--experiment-ledger-path", type=Path, default=None, help="Path to structured EXPERIMENT_LEDGER.jsonl (defaults to runs/EXPERIMENT_LEDGER.jsonl)")
    ap.add_argument("--registry-db-path", type=Path, default=None, help="Path to SQLite scientific_registry.db (defaults to runs/scientific_registry.db)")
    ap.add_argument("--dry-run", action="store_true", help="Validate args, binary/checkpoint paths, env flags, and shard plan without claiming or booting any VMs")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)

    args.binary = validate_binary_path(args.binary)
    if not args.dry_run and Path(args.binary).is_file():
        fc_eval.check_fleet_engine_fow(fc_eval.sha256_file(Path(args.binary)))
    req_seeds = range(int(args.seed_start), int(args.seed_start) + max(0, int(args.n_seeds)))
    if any(900001 <= s <= 900036 for s in req_seeds) and not args.sealed:
        raise SystemExit(
            "REFUSING to boot fleet or touch sealed Deity seeds 900001..900036 without --sealed!"
        )
    if args.mode == "sealed" or args.sealed:
        assert_no_stop_on_seat0_dead()
    raw_temp = getattr(args, "temp", None)
    eff_temp = float(raw_temp) if isinstance(raw_temp, (int, float, str)) else None
    validate_engine_env_contract(os.environ, temp=eff_temp)
    engine_env = collect_forwarded_engine_env()
    if "CIV5_FC_CRITIC_SHA256" in engine_env:
        blob = Path(args.binary).read_bytes()
        if b"CIV5_FC_CRITIC_HEAD" not in blob or engine_env["CIV5_FC_ENSEMBLE_MODE"].encode() not in blob:
            raise ValueError("Requested critic router is absent from the engine binary")
    assert_binary_supports_plan_bias(Path(args.binary), engine_env)

    if args.express:
        args.physical_cores = True
        args.futility_early_stop = True
        args.demote_stockout_vms = True
        if not args.fallback_vms:
            args.fallback_vms = "auto"

    demote_stockout = bool(args.demote_stockout_vms or args.fallback_vms)
    spot_health_path = args.spot_health_path if args.spot_health_path is not None else DEFAULT_SPOT_HEALTH_PATH

    out_dir = Path(args.out_dir)
    ckpt = Path(args.checkpoint)
    champ = Path(args.champion) if args.champion else None
    req_diffs = [fc_eval.normalize_difficulty(d) for d in args.difficulties.split(",") if d.strip()]
    stage1_diffs, stage2_diffs = plan_futility_stages(req_diffs, enabled=bool(args.futility_early_stop))
    if args.dry_run:
        if not ckpt.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
        if champ is not None and not champ.is_file():
            raise FileNotFoundError(f"Champion checkpoint not found: {champ}")
        use_claims = (not args.no_claims) and bool(args.use_claims or args.claim_owner or args.claims_dir.is_dir())
        dry_plan = {
            "dry_run": True,
            "mode": args.mode,
            "sealed": bool(args.sealed),
            "tag": args.tag,
            "binary": args.binary,
            "checkpoint": str(ckpt),
            "champion": str(champ) if champ is not None else "",
            "seed_start": int(args.seed_start),
            "n_seeds": int(args.n_seeds),
            "seed_end": int(args.seed_start) + int(args.n_seeds) - 1,
            "vms": len([x for x in str(args.vms).split(",") if x.strip()]) if not str(args.vms).strip().isdigit() else int(args.vms),
            "chunks": partition_seeds(args.seed_start, args.n_seeds, max(1, len([x for x in str(args.vms).split(",") if x.strip()]) if not str(args.vms).strip().isdigit() else int(args.vms)), align=3),
            "stage1_diffs": stage1_diffs,
            "stage2_diffs": stage2_diffs,
            "maps": args.maps,
            "turns": int(args.turns),
            "temp": float(args.temp),
            "feat_schema": int(args.feat_schema),
            "physical_cores": bool(args.physical_cores),
            "futility_early_stop": bool(args.futility_early_stop),
            "sequential_futility": bool(args.sequential_futility),
            "min_futility_pairs": int(args.min_futility_pairs),
            "n_hypotheses": max(1, int(args.n_hypotheses)),
            "dev_ladder": bool(args.dev_ladder),
            "gate_metric": args.gate_metric,
            "fallback_vms": args.fallback_vms,
            "record_fct1": not bool(args.fast or args.no_record_fct1),
            "use_claims": use_claims,
            "claim_owner": args.claim_owner or f"fc_eval_fleet:{args.tag}:{os.getpid()}",
            "strict_zero_leak": bool(args.strict_zero_leak),
            "stop_on_seat0_dead_off": True,
            "engine_env": engine_env,
            "out_dir": str(out_dir),
        }
        print(json.dumps(dry_plan, indent=2), flush=True)
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"{int(time.time())}_{os.getpid()}"
    use_claims = (not args.no_claims) and bool(args.use_claims or args.claim_owner or args.claims_dir.is_dir())
    claim_owner = args.claim_owner or f"fc_eval_fleet:{args.tag}:{os.getpid()}"
    raw_vms_str = str(args.vms).strip()
    if raw_vms_str.isdigit():
        eff_fleet = DEFAULT_FLEET
        max_useful = max(1, len(partition_seeds(args.seed_start, args.n_seeds, int(raw_vms_str), align=3)))
        eff_vms_cnt = min(int(raw_vms_str), max_useful)
    else:
        wanted = [x.strip() for x in raw_vms_str.split(",") if x.strip()]
        fleet_by_name = {n: z for n, z in DEFAULT_FLEET}
        eff_fleet = tuple((n, fleet_by_name.get(n, "us-central1-a")) for n in wanted)
        max_useful = max(1, len(partition_seeds(args.seed_start, args.n_seeds, len(eff_fleet), align=3)))
        eff_vms_cnt = min(len(eff_fleet), max_useful)
    target_vms, claimed_vms, claim_owner = select_and_claim_vms(
        fleet=eff_fleet,
        vms=eff_vms_cnt,
        fleet_offset=args.fleet_offset,
        use_claims=use_claims,
        claims_dir=args.claims_dir,
        claim_owner=claim_owner,
        claim_ttl_sec=args.claim_ttl,
        pid=os.getpid(),
        note=f"fc_eval_fleet:{args.tag}",
        demote_stockout=demote_stockout,
        spot_health_path=spot_health_path,
    )
    if use_claims and not target_vms:
        raise RuntimeError(f"No unclaimed Spot CPU VMs available in {args.claims_dir}!")
    started_vms: List[Tuple[str, str]] = list(target_vms)
    attempted_vms: Set[str] = {n for n, _z in target_vms}
    failed_vms: List[str] = []
    fallback_pool = parse_fallback_vms(
        args.fallback_vms,
        fleet=DEFAULT_FLEET,
        exclude=attempted_vms,
        spot_health_path=spot_health_path,
    )

    t0 = time.monotonic()
    ready_vms: List[Dict[str, Any]] = []
    prepared_vms: List[Dict[str, Any]] = []
    run_succeeded = False
    eff_keep_warm_sec = max(0.0, min(float(getattr(args, "keep_warm_sec", 0.0) or 0.0), MAX_KEEP_WARM_SEC))
    with _termination_signal_guard("fleet"):
        try:
            with _claim_heartbeat(
                claimed_vms,
                claims_dir=args.claims_dir,
                owner=claim_owner,
                ttl_sec=args.claim_ttl,
                note=f"fc_eval_fleet:{args.tag}",
            ):
                print(
                    f"[fleet] Booting {len(target_vms)} Spot VMs in parallel "
                    f"(ssh_boot_timeout={args.ssh_boot_timeout_sec:.0f}s, physical_cores={args.physical_cores})...",
                    flush=True,
                )
                ready_vms = _boot_fleet_with_backfill(
                    target_vms,
                    desired_vms=len(target_vms),
                    fallback_vms=fallback_pool,
                    binary=args.binary,
                    checkpoint=ckpt,
                    champion=champ,
                    run_id=run_id,
                    ssh_boot_timeout_sec=args.ssh_boot_timeout_sec,
                    use_claims=use_claims,
                    claims_dir=args.claims_dir,
                    claim_owner=claim_owner,
                    claim_ttl_sec=args.claim_ttl,
                    note=f"fc_eval_fleet:{args.tag}",
                    started_vms=started_vms,
                    claimed_vms=claimed_vms,
                    spot_health_path=spot_health_path,
                    attempted_vms=attempted_vms,
                    failed_vms=failed_vms,
                )
                prepared_vms.extend(ready_vms)
                boot_s = max(0.0, time.monotonic() - t0)

                if not ready_vms:
                    raise RuntimeError("No Spot CPU VMs came online with the target binary!")

                if claimed_vms:
                    renew_vm_claims(
                        claimed_vms,
                        claims_dir=args.claims_dir,
                        owner=claim_owner,
                        ttl_sec=args.claim_ttl,
                        note=f"fc_eval_fleet:{args.tag}",
                    )

                vm_weights = [_ready_vm_vcpus(v) for v in ready_vms]
                chunks = partition_seeds_weighted(args.seed_start, args.n_seeds, vm_weights, align=3)
                print(f"[fleet] Sharding {args.n_seeds} seeds across {len(chunks)} VMs (vCPU-weighted): {chunks}", flush=True)

                # Build mid-run preemption backfill queue (uses explicit --fallback-vms if provided, else remaining ordered fleet)
                if args.fallback_vms:
                    preempt_backfill_queue: List[Tuple[str, str]] = [
                        (n, z) for n, z in fallback_pool if n not in attempted_vms
                    ]
                else:
                    preempt_backfill_queue = [
                        (n, z)
                        for n, z in order_candidate_vms(
                            DEFAULT_FLEET,
                            demote_stockout=demote_stockout,
                            spot_health_path=spot_health_path,
                        )
                        if n not in attempted_vms
                    ]

                preempt_lock = threading.Lock()
                shard_durations: List[float] = []
                preempt_retries = 0

                def _record_failed_vm(vm_name: str) -> None:
                    with preempt_lock:
                        if vm_name and vm_name not in failed_vms:
                            failed_vms.append(vm_name)

                def _retire_preempted_vm(vm: Dict[str, Any]) -> None:
                    vm_name = str(vm["name"])
                    vm_zone = str(vm["zone"])
                    record_spot_event(spot_health_path, vm_name, False)
                    _record_failed_vm(vm_name)
                    try:
                        stopped_ok = _stop_vm(vm_name, vm_zone) is not False
                    except Exception as exc:
                        print(
                            f"[fleet] WARN: stop preempted {vm_name} ({vm_zone}) raised {type(exc).__name__}: {exc}",
                            flush=True,
                        )
                        stopped_ok = False
                    if stopped_ok:
                        with preempt_lock:
                            started_vms[:] = [(n, z) for n, z in started_vms if n != vm_name]
                            if use_claims:
                                to_release = [(n, z) for n, z in claimed_vms if n == vm_name]
                                if to_release:
                                    release_vm_claims(to_release, claims_dir=args.claims_dir, owner=claim_owner)
                                    claimed_vms[:] = [(n, z) for n, z in claimed_vms if n != vm_name]

                def _acquire_preempt_backfill_vm() -> Optional[Dict[str, Any]]:
                    while True:
                        cand_pair: Optional[Tuple[str, str]] = None
                        with preempt_lock:
                            fc_lab_coord.require_vm_budget(args.claims_dir)
                            while preempt_backfill_queue:
                                cand_name, cand_zone = preempt_backfill_queue.pop(0)
                                if cand_name in attempted_vms:
                                    continue
                                attempted_vms.add(cand_name)
                                if use_claims:
                                    ok = fc_lab_coord.claim_resource(
                                        args.claims_dir,
                                        cand_name,
                                        owner=claim_owner,
                                        ttl_sec=args.claim_ttl,
                                        pid=os.getpid(),
                                        note=f"fc_eval_fleet:{args.tag}",
                                    )
                                    if not ok:
                                        print(
                                            f"[fleet] Preempt backfill skipping {cand_name} ({cand_zone}) — already claimed.",
                                            flush=True,
                                        )
                                        continue
                                    claimed_vms.append((cand_name, cand_zone))
                                started_vms.append((cand_name, cand_zone))
                                cand_pair = (cand_name, cand_zone)
                                break
                        if cand_pair is None:
                            return None
                        cand_name, cand_zone = cand_pair
                        print(
                            f"[fleet] Booting mid-run preemption backfill VM {cand_name} ({cand_zone})...",
                            flush=True,
                        )
                        try:
                            res = _start_and_prepare_vm(
                                cand_name,
                                cand_zone,
                                binary=args.binary,
                                checkpoint=ckpt,
                                champion=champ,
                                run_id=run_id,
                                ssh_boot_timeout_sec=args.ssh_boot_timeout_sec,
                                claims_dir=args.claims_dir,
                            )
                        except fc_lab_coord.BudgetHalted:
                            raise
                        except Exception as exc:
                            print(
                                f"[fleet] WARN: backfill VM {cand_name} ({cand_zone}) prep failed ({exc}).",
                                flush=True,
                            )
                            res = None
                        if res is not None and res.get("usable"):
                            record_spot_event(spot_health_path, cand_name, True)
                            return res
                        record_spot_event(spot_health_path, cand_name, False)
                        _record_failed_vm(cand_name)

                def _dispatch_stage(
                    *,
                    diffs_list: Sequence[str],
                    stage_label: str = "",
                    skip_h2h: bool = False,
                    chunks_override: Optional[Sequence[Tuple[int, int]]] = None,
                    seed_range: Optional[Tuple[int, int]] = None,
                ) -> List[Path]:
                    nonlocal preempt_retries
                    diffs_csv = ",".join(diffs_list)
                    with preempt_lock:
                        stage_vms = _dedupe_healthy_vms(ready_vms)
                    if not stage_vms:
                        raise RuntimeError("No healthy VMs available for stage dispatch.")
                    stage_weights = [max(1, int(vm.get("vcpus") or 1)) for vm in stage_vms]
                    if seed_range is not None:
                        eff_chunks = partition_seeds_weighted(seed_range[0], seed_range[1], stage_weights, align=3)
                    elif chunks_override is not None:
                        eff_chunks = list(chunks_override)
                        if len(eff_chunks) > len(stage_vms):
                            s0_all = min(c[0] for c in eff_chunks)
                            cnt_all = sum(c[1] for c in eff_chunks)
                            eff_chunks = partition_seeds_weighted(s0_all, cnt_all, stage_weights, align=3)
                    elif len(stage_vms) != len(chunks):
                        eff_chunks = partition_seeds_weighted(args.seed_start, args.n_seeds, stage_weights, align=3)
                    else:
                        eff_chunks = list(chunks)
                    dispatch_vms = list(stage_vms[: len(eff_chunks)])

                    def _run_one(vm: Dict[str, Any], shard_idx: int, s0: int, cnt: int) -> Path:
                        return _run_shard(
                            vm,
                            shard_idx=shard_idx,
                            seed_start=s0,
                            n_seeds=cnt,
                            args=args,
                            checkpoint_name=ckpt.name,
                            champion_name=(champ.name if champ else None),
                            out_dir=out_dir,
                            difficulties_override=diffs_csv,
                            stage_label=stage_label,
                            skip_h2h=skip_h2h,
                        )

                    def _on_acquired(shard_idx: int, replacement: Dict[str, Any], reused_sibling: bool) -> None:
                        with preempt_lock:
                            retired_name = (
                                str(dispatch_vms[shard_idx].get("name") or "")
                                if shard_idx < len(dispatch_vms)
                                else ""
                            )
                            if reused_sibling:
                                if retired_name:
                                    ready_vms[:] = [
                                        vm for vm in ready_vms if str(vm.get("name") or "") != retired_name
                                    ]
                            else:
                                replaced = False
                                if retired_name:
                                    for idx, vm in enumerate(ready_vms):
                                        if str(vm.get("name") or "") == retired_name:
                                            ready_vms[idx] = replacement
                                            replaced = True
                                            break
                                if not replaced:
                                    ready_vms.append(replacement)
                                prepared_vms.append(replacement)

                    def _on_done(_p: Path, dur_s: float) -> None:
                        shard_durations.append(dur_s)
                        if claimed_vms:
                            renew_vm_claims(
                                claimed_vms,
                                claims_dir=args.claims_dir,
                                owner=claim_owner,
                                ttl_sec=args.claim_ttl,
                                note=f"fc_eval_fleet:{args.tag}",
                            )

                    out_paths, _durs, stage_retries = _dispatch_shards_with_preempt_retry(
                        eff_chunks,
                        dispatch_vms,
                        run_shard_fn=_run_one,
                        retire_vm_fn=_retire_preempted_vm,
                        acquire_backfill_fn=_acquire_preempt_backfill_vm,
                        on_backfill_acquired=_on_acquired,
                        on_shard_done=_on_done,
                    )
                    preempt_retries += stage_retries
                    return out_paths

                futility_report: Optional[Dict[str, Any]] = None
                sequential_futility_report: Optional[Dict[str, Any]] = None
                if stage2_diffs:
                    print(
                        f"[fleet] 2-Stage Futility Gate: Stage 1 ({','.join(stage1_diffs)}) -> "
                        f"Stage 2 ({','.join(stage2_diffs)}) on warm VMs.",
                        flush=True,
                    )
                    stage1_jsonls = _dispatch_stage(diffs_list=stage1_diffs, stage_label="stage1", skip_h2h=False)
                    stage1_rows = _load_jsonl_files(stage1_jsonls)
                    eff_futility_fair_drop = (
                        args.max_fair_drop_pp
                        if args.max_fair_drop_pp is not None
                        else 13.9
                    )
                    futility_report = evaluate_stage1_futility(
                        stage1_rows,
                        max_fair_drop_pp=eff_futility_fair_drop,
                        max_bankrupt_delta_turns=args.max_bankrupt_delta_turns,
                    )
                    seq_stop = False
                    if args.sequential_futility and champ is not None:
                        sb, sc, sn = count_paired_outcomes_from_rows(
                            stage1_rows,
                            metric=args.gate_metric,
                            target_difficulty=(args.target_difficulty or None),
                        )
                        sequential_futility_report = evaluate_sequential_futility(
                            sb,
                            sc,
                            sn,
                            min_pairs=args.min_futility_pairs,
                            min_improvement_pp=args.sequential_min_improvement_pp,
                            alpha=args.sequential_alpha,
                            n_hypotheses=args.n_hypotheses,
                        )
                        seq_stop = sequential_futility_report["decision"] == "stop_futile"
                    if futility_report["early_stop"] or seq_stop:
                        stop_why = futility_report["reasons"] if futility_report["early_stop"] else [sequential_futility_report["reason"]]
                        print(
                            f"[fleet] STAGE-1 FUTILITY EARLY-STOP -> NO-PROMOTE "
                            f"(skipping {','.join(stage2_diffs)}): {stop_why}",
                            flush=True,
                        )
                        shard_jsonls = stage1_jsonls
                    else:
                        print(
                            f"[fleet] Stage 1 cleared futility checks; launching Stage 2 "
                            f"({','.join(stage2_diffs)}) on already-warm VMs (zero second boot)...",
                            flush=True,
                        )
                        stage2_jsonls = _dispatch_stage(
                            diffs_list=stage2_diffs,
                            stage_label="stage2",
                            skip_h2h=(args.mode == "fishtest"),
                        )
                        shard_jsonls = stage1_jsonls + stage2_jsonls
                elif args.sequential_futility and champ is not None:
                    n_maps = max(1, len([m for m in str(args.maps).split(",") if m.strip()]))
                    pairs_per_seed = max(1, len(stage1_diffs) * n_maps * (2 if args.mirror_seats else 1))
                    req_waves = int(getattr(args, "sequential_waves", 0) or 0)
                    if req_waves <= 0:
                        est_total_pairs = int(args.n_seeds) * pairs_per_seed
                        req_waves = 2 if (est_total_pairs >= 2 * max(1, int(args.min_futility_pairs)) and int(args.n_seeds) >= 6) else 1
                    seed_waves = plan_sequential_seed_waves(args.seed_start, args.n_seeds, n_waves=req_waves, align=3)
                    if len(seed_waves) <= 1:
                        shard_jsonls = _dispatch_stage(diffs_list=stage1_diffs, stage_label="", skip_h2h=False)
                    else:
                        print(
                            f"[fleet] Progressive Anytime-Valid Sequential Futility: {len(seed_waves)} waves "
                            f"(min_pairs={args.min_futility_pairs}, K={args.n_hypotheses}, alpha={args.sequential_alpha}).",
                            flush=True,
                        )
                        shard_jsonls = []
                        cum_rows: List[Dict[str, Any]] = []
                        for w_idx, (w_s0, w_cnt) in enumerate(seed_waves):
                            w_jsonls = _dispatch_stage(
                                diffs_list=stage1_diffs,
                                stage_label=f"wave{w_idx + 1}",
                                skip_h2h=False,
                                seed_range=(w_s0, w_cnt),
                            )
                            shard_jsonls.extend(w_jsonls)
                            cum_rows.extend(_load_jsonl_files(w_jsonls))
                            sb, sc, sn = count_paired_outcomes_from_rows(
                                cum_rows,
                                metric=args.gate_metric,
                                target_difficulty=(args.target_difficulty or None),
                            )
                            sequential_futility_report = evaluate_sequential_futility(
                                sb,
                                sc,
                                sn,
                                min_pairs=args.min_futility_pairs,
                                min_improvement_pp=args.sequential_min_improvement_pp,
                                alpha=args.sequential_alpha,
                                n_hypotheses=args.n_hypotheses,
                            )
                            print(
                                f"[fleet] Wave {w_idx + 1}/{len(seed_waves)} sequential check: "
                                f"decision={sequential_futility_report['decision']} "
                                f"n_pairs={sn} delta={sequential_futility_report['delta_pp']:+.2f}pp "
                                f"CS=[{sequential_futility_report['cs_lower_pp']:+.2f}, {sequential_futility_report['cs_upper_pp']:+.2f}]pp "
                                f"p_seq={sequential_futility_report['anytime_p']:.5f}",
                                flush=True,
                            )
                            if sequential_futility_report["decision"] == "stop_futile" and w_idx < len(seed_waves) - 1:
                                print(
                                    f"[fleet] ANYTIME-VALID SEQUENTIAL FUTILITY EARLY-STOP after wave {w_idx + 1}/{len(seed_waves)} "
                                    f"-> NO-PROMOTE ({sequential_futility_report['reason']})",
                                    flush=True,
                                )
                                break
                else:
                    shard_jsonls = _dispatch_stage(diffs_list=stage1_diffs, stage_label="", skip_h2h=False)

                wall_s = time.monotonic() - t0
                fleet_overhead = compute_fleet_overhead(
                    requested_vms=eff_vms_cnt,
                    ready_vms=len(ready_vms),
                    boot_s=boot_s,
                    shard_durations=shard_durations,
                    wall_s=wall_s,
                    failed_vms=failed_vms,
                    preempt_retries=preempt_retries,
                    active_shards=len(chunks),
                )
                experiment_ledger_path = (
                    args.experiment_ledger_path
                    if args.experiment_ledger_path is not None
                    else DEFAULT_EXPERIMENT_LEDGER_PATH
                )
                registry_db_path = (
                    args.registry_db_path
                    if args.registry_db_path is not None
                    else DEFAULT_REGISTRY_DB_PATH
                )
                payload = merge_and_summarize(
                    shard_jsonls,
                    out_dir=out_dir,
                    args=args,
                    wall_s=wall_s,
                    fleet_used=[v["name"] for v in ready_vms[: len(chunks)]],
                    futility_report=futility_report,
                    sequential_futility_report=sequential_futility_report,
                    fleet_overhead=fleet_overhead,
                    engine_env=engine_env,
                    experiment_ledger_path=experiment_ledger_path,
                    registry_db_path=registry_db_path,
                )
                if engine_env and not payload.get("engine_env_verified", False):
                    print(
                        "[fleet] ERROR: engine_env verification failed — not all eval_games.jsonl rows matched expected engine_env!",
                        flush=True,
                    )
                    return 3
                audit_passed = payload["promotion_gate"]["checks"].get("cp_leak_zero", False)
                merged_rows = _load_jsonl_files([out_dir / "eval_games.jsonl"]) if (out_dir / "eval_games.jsonl").is_file() else []
                total_games = int(payload.get("total_games", len(merged_rows)) or 0)
                total_cp_leak = sum(max(0, fc_eval.audit_leak_count(r)) for r in merged_rows)
                failed_games = sum(map(fc_eval.invalid_eval_row, merged_rows))
                map_counts = dict(
                    sorted(
                        collections.Counter(
                            str(r.get("map", r.get("map_name", "")) or "").strip()
                            for r in merged_rows
                            if str(r.get("map", r.get("map_name", "")) or "").strip()
                        ).items()
                    )
                )
                ckpt_sha256 = fc_eval.sha256_file(ckpt) if ckpt.is_file() else ""
                engine_sha256 = next(
                    (
                        str(r.get("engine_sha256") or r.get("engine_hash") or "").strip()
                        for r in merged_rows
                        if str(r.get("engine_sha256") or r.get("engine_hash") or "").strip()
                    ),
                    "",
                )
                if not engine_sha256 and Path(args.binary).is_file():
                    engine_sha256 = fc_eval.sha256_file(Path(args.binary))
                receipt = {
                    "ok": bool(
                        total_games == len(merged_rows) > 0
                        and audit_passed
                        and failed_games == 0
                        and total_cp_leak == 0
                        and (not engine_env or bool(payload.get("engine_env_verified", False)))
                    ),
                    "checkpoint_sha256": ckpt_sha256,
                    "engine_sha256": engine_sha256,
                    "total_games": total_games,
                    "failed_games": failed_games,
                    "seed_start": int(args.seed_start),
                    "n_seeds": int(args.n_seeds),
                    "map_counts": map_counts,
                    "cp_leak": total_cp_leak,
                }
                fc_lab_coord.write_json_atomic(out_dir / "eval_receipt.json", receipt)
                if args.strict_zero_leak and not receipt["ok"]:
                    return 2
                run_succeeded = True
                return 0
        finally:
            if prepared_vms:
                try:
                    _cleanup_remote_run_dirs(prepared_vms, run_id=run_id)
                except Exception as exc:
                    print(
                        f"[fleet] WARN: remote /tmp/fc_fleet_{run_id} cleanup failed ({exc}).",
                        flush=True,
                    )
            failed_stop_names: Set[str] = set()
            try:
                if started_vms:
                    warm_keep_names: Set[str] = set()
                    if run_succeeded and eff_keep_warm_sec > 0.0 and ready_vms:
                        warm_keep_pairs = [(v["name"], v["zone"]) for v in ready_vms if v.get("usable")]
                        warm_keep_names = {n for n, _z in warm_keep_pairs}
                        if warm_keep_pairs:
                            mark_vms_warm(
                                warm_keep_pairs,
                                keep_warm_sec=eff_keep_warm_sec,
                                ips={v["name"]: str(v.get("ip", "")) for v in ready_vms},
                                machine_types={v["name"]: str(v.get("machine_type", "")) for v in ready_vms},
                            )
                            print(
                                f"[fleet] Keeping {len(warm_keep_pairs)} healthy Spot CPU VM(s) warm for "
                                f"{eff_keep_warm_sec:.0f}s for back-to-back handoff (watchdog auto-stops on expiry).",
                                flush=True,
                            )
                    vms_to_stop = [(n, z) for n, z in started_vms if n not in warm_keep_names]
                    if vms_to_stop:
                        print(f"[fleet] Unconditionally stopping {len(vms_to_stop)} Spot CPU VMs...", flush=True)
                        stopped_ok, failed_stops = _stop_vms_checked(vms_to_stop)
                        clear_warm_vms([n for n, _z in stopped_ok])
                        failed_stop_names = {n for n, _z in failed_stops}
                        if not failed_stops and not warm_keep_names:
                            print("[fleet] All started Spot CPU VMs STOPPED ($0.00/hr).", flush=True)
                        elif failed_stops:
                            print(
                                f"[fleet] WARNING: {len(failed_stops)}/{len(vms_to_stop)} Spot CPU VM(s) FAILED to stop "
                                f"({sorted(failed_stop_names)}); NOT reporting $0.00/hr and retaining their claims!",
                                flush=True,
                            )
            finally:
                if claimed_vms:
                    releasable = [(n, z) for n, z in claimed_vms if n not in failed_stop_names]
                    retained = [n for n, _z in claimed_vms if n in failed_stop_names]
                    released = release_vm_claims(releasable, claims_dir=args.claims_dir, owner=claim_owner)
                    print(
                        f"[fleet] Released {len(released)}/{len(claimed_vms)} VM claim(s) for owner={claim_owner}"
                        + (f" (retained failed-stop claims: {retained})" if retained else "")
                        + ".",
                        flush=True,
                    )


if __name__ == "__main__":
    raise SystemExit(main())
