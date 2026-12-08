#!/usr/bin/env python3
"""Dependency-free (stdlib + NumPy) statistical evaluation helpers for Civ 5 suites.

Provides:
  - `clustered_bootstrap_ci`: map-seed-clustered percentile bootstrap CIs for
    paired mirror-game suites (e.g., `[even_outcome, odd_outcome]` per seed).
  - `exact_mcnemar_pvalue`: overflow-safe exact two-sided McNemar test for
    binary paired outcomes.
  - `paired_delta_bootstrap_ci`: paired `(B - A)` bootstrap CI over shared map
    seeds plus exact two-sided McNemar p-value and significance flag.
  - `format_metric_ci`: concise metric + CI formatter (`83.3% [74.2, 91.7]`).
  - `summarize_suite_rows`: cleanly separates T200/T360 VTS%, Score%, and
    Completed-Game True Victory% with clustered 95% CIs and optional horizon
    stratification.
  - `elo_from_winrate`: logistic Elo delta from win-score in `(0, 1)`.
  - `paired_wld_summary`: draw-aware paired Win/Loss/Draw summary with
    win-score `(W + 0.5*D)/N`, decisive win-rate `W/(W+L)`, exact two-sided
    McNemar p-value, paired bootstrap 95% CI on score delta, and Elo 95% CI.
  - `holm_bonferroni_adjust`: exact step-down Holm-Bonferroni adjusted p-values.
  - `benjamini_hochberg_adjust`: exact step-up BH-FDR q-values.
  - `multiple_testing_verdict`: raw vs Bonferroni/Holm-adjusted gate verdict.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "clustered_bootstrap_ci",
    "exact_mcnemar_pvalue",
    "paired_delta_bootstrap_ci",
    "format_metric_ci",
    "summarize_suite_rows",
    "elo_from_winrate",
    "paired_wld_summary",
    "holm_bonferroni_adjust",
    "benjamini_hochberg_adjust",
    "multiple_testing_verdict",
]

# Civ 5 BNW victory type IDs (matches CvGameCoreDLL VictoryTypes enum).
_VICTORY_ID_MAP: Dict[int, str] = {
    0: "Time",
    1: "Space Race",
    2: "Domination",
    3: "Cultural",
    4: "Diplomatic",
}

# Labels indicating turn-limit / score adjudication rather than a true victory.
_NON_TRUE_VICTORY_LABELS = frozenset(
    {
        "",
        "none",
        "null",
        "n/a",
        "score",
        "score/turnlimit",
        "turnlimit",
        "turn_limit",
        "turn limit",
        "timeout",
        "time",
        "time victory",
        "victory_time",
        "incomplete",
        "unfinished",
        "limit",
    }
)

_MAX_BOOTSTRAP_CELLS = 2_000_000


def _validate_bootstrap_params(n_boot: int, alpha: float) -> None:
    if int(n_boot) < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")


def _sort_seed_keys(keys: Sequence[Any]) -> List[Any]:
    """Sort mixed seed keys deterministically for reproducible RNG sampling."""

    def _key_fn(k: Any) -> Tuple[int, float, str]:
        if isinstance(k, (int, float)) and not isinstance(k, bool):
            return (0, float(k), "")
        return (1, 0.0, str(k))

    return sorted(keys, key=_key_fn)


def _sample_ratio_bootstrap(
    sums: np.ndarray,
    counts: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Cluster-resampled ratio estimator `sum(s_i) / sum(k_i)` in bounded RAM."""
    n_seeds = int(sums.shape[0])
    out = np.empty(n_boot, dtype=np.float64)
    chunk = max(1, _MAX_BOOTSTRAP_CELLS // max(1, n_seeds))
    pos = 0
    while pos < n_boot:
        b = min(chunk, n_boot - pos)
        idx = rng.integers(0, n_seeds, size=(b, n_seeds))
        out[pos : pos + b] = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
        pos += b
    return out


def clustered_bootstrap_ci(
    seed_outcomes: Mapping[Any, Sequence[float]],
    n_boot: int = 5000,
    alpha: float = 0.05,
    rng_seed: int = 42,
) -> Tuple[float, float, float, int, int]:
    """Compute a map-seed-clustered percentile bootstrap confidence interval.

    Parameters
    ----------
    seed_outcomes:
        Mapping `seed_id -> sequence of game outcomes` (e.g., paired mirror
        games `[0.0, 1.0]` on the same map seed). Empty sequences are ignored.
    n_boot:
        Number of bootstrap replicates (default 5000).
    alpha:
        Two-sided significance level (default 0.05 -> 95% CI).
    rng_seed:
        Seed for `numpy.random.default_rng` to keep intervals reproducible.

    Returns
    -------
    tuple
        `(mean, ci_lo, ci_hi, n_games, n_seeds)`. Returns `(nan, nan, nan, 0, 0)`
        when `seed_outcomes` contains no non-empty clusters.
    """
    _validate_bootstrap_params(n_boot, alpha)

    valid_keys = _sort_seed_keys([k for k, vals in seed_outcomes.items() if len(vals) > 0])
    n_seeds = len(valid_keys)
    if n_seeds == 0:
        return (float("nan"), float("nan"), float("nan"), 0, 0)

    sums = np.empty(n_seeds, dtype=np.float64)
    counts = np.empty(n_seeds, dtype=np.float64)
    for i, k in enumerate(valid_keys):
        arr = np.asarray(seed_outcomes[k], dtype=np.float64)
        sums[i] = float(arr.sum())
        counts[i] = float(arr.size)

    n_games = int(counts.sum())
    mean = float(sums.sum() / counts.sum())

    if n_seeds == 1:
        return (mean, mean, mean, n_games, 1)

    rng = np.random.default_rng(rng_seed)
    boot_means = _sample_ratio_bootstrap(sums, counts, int(n_boot), rng)
    q_lo = float(alpha) / 2.0
    q_hi = 1.0 - q_lo
    ci_lo = float(np.quantile(boot_means, q_lo))
    ci_hi = float(np.quantile(boot_means, q_hi))
    return (mean, ci_lo, ci_hi, n_games, n_seeds)


def exact_mcnemar_pvalue(n01: int, n10: int) -> float:
    """Exact two-sided McNemar p-value via binomial tail `Binomial(n01 + n10, 0.5)`.

    Uses exact big-integer combinatorics for `n <= 1000` and log-gamma
    summation for larger `n` so it never overflows `float64`.
    """
    a = int(n01)
    b = int(n10)
    if a < 0 or b < 0:
        raise ValueError(f"Discordant counts must be non-negative, got n01={a}, n10={b}")
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    if n <= 1000:
        tail_comb = sum(math.comb(n, i) for i in range(k + 1))
        # Exact Python int/int division avoids float overflow even near n=1000.
        p = 2.0 * (tail_comb / (1 << n))
        return float(min(1.0, p))

    log_denom = n * math.log(2.0)
    log_n_fact = math.lgamma(n + 1)
    log_terms = [
        log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_denom
        for i in range(k + 1)
    ]
    max_lt = max(log_terms)
    tail_prob = math.exp(max_lt) * sum(math.exp(lt - max_lt) for lt in log_terms)
    return float(min(1.0, 2.0 * tail_prob))


def _is_binary_value(val: float) -> bool:
    return math.isfinite(val) and (abs(val) <= 1e-9 or abs(val - 1.0) <= 1e-9)


def paired_delta_bootstrap_ci(
    seed_a: Mapping[Any, Sequence[float]],
    seed_b: Mapping[Any, Sequence[float]],
    n_boot: int = 5000,
    alpha: float = 0.05,
    rng_seed: int = 42,
) -> Dict[str, Any]:
    """Compute paired `(B - A)` clustered bootstrap CI and exact McNemar p-value.

    Resamples shared map seeds with replacement using identical seed indices
    for A and B so map-difficulty variance cancels out.

    Parameters
    ----------
    seed_a:
        Baseline mapping `seed_id -> list[float]`.
    seed_b:
        Candidate mapping `seed_id -> list[float]`.
    n_boot:
        Number of bootstrap replicates (default 5000).
    alpha:
        Two-sided significance level (default 0.05 -> 95% CI).
    rng_seed:
        Seed for `numpy.random.default_rng`.

    Returns
    -------
    dict
        Keys: `mean_a`, `mean_b`, `delta`, `ci_lo`, `ci_hi`, `n_seeds`,
        `n_games_a`, `n_games_b`, `n_pairs`, `n01`, `n10`, `mcnemar_p`,
        `significant`, `alpha`.
    """
    _validate_bootstrap_params(n_boot, alpha)

    shared = _sort_seed_keys(
        [
            k
            for k in seed_a.keys()
            if k in seed_b and len(seed_a[k]) > 0 and len(seed_b[k]) > 0
        ]
    )
    n_seeds = len(shared)
    if n_seeds == 0:
        return {
            "mean_a": float("nan"),
            "mean_b": float("nan"),
            "delta": float("nan"),
            "ci_lo": float("nan"),
            "ci_hi": float("nan"),
            "n_seeds": 0,
            "n_games_a": 0,
            "n_games_b": 0,
            "n_pairs": 0,
            "n01": 0,
            "n10": 0,
            "mcnemar_p": None,
            "significant": False,
            "alpha": float(alpha),
        }

    sums_a = np.empty(n_seeds, dtype=np.float64)
    counts_a = np.empty(n_seeds, dtype=np.float64)
    sums_b = np.empty(n_seeds, dtype=np.float64)
    counts_b = np.empty(n_seeds, dtype=np.float64)

    all_binary_paired = True
    n_pairs = 0
    n01 = 0
    n10 = 0

    for i, k in enumerate(shared):
        arr_a = np.asarray(seed_a[k], dtype=np.float64)
        arr_b = np.asarray(seed_b[k], dtype=np.float64)
        sums_a[i] = float(arr_a.sum())
        counts_a[i] = float(arr_a.size)
        sums_b[i] = float(arr_b.sum())
        counts_b[i] = float(arr_b.size)

        if arr_a.size != arr_b.size:
            all_binary_paired = False
        elif all_binary_paired:
            for va, vb in zip(arr_a.tolist(), arr_b.tolist()):
                if not (_is_binary_value(va) and _is_binary_value(vb)):
                    all_binary_paired = False
                    break
                ba = int(round(va))
                bb = int(round(vb))
                n_pairs += 1
                if ba == 0 and bb == 1:
                    n01 += 1
                elif ba == 1 and bb == 0:
                    n10 += 1

    if not all_binary_paired:
        n_pairs = 0
        n01 = 0
        n10 = 0
        mcnemar_p: Optional[float] = None
    else:
        mcnemar_p = exact_mcnemar_pvalue(n01, n10)

    n_games_a = int(counts_a.sum())
    n_games_b = int(counts_b.sum())
    mean_a = float(sums_a.sum() / counts_a.sum())
    mean_b = float(sums_b.sum() / counts_b.sum())
    delta = mean_b - mean_a

    if n_seeds == 1:
        ci_lo = delta
        ci_hi = delta
    else:
        rng = np.random.default_rng(rng_seed)
        boot_deltas = np.empty(int(n_boot), dtype=np.float64)
        chunk = max(1, _MAX_BOOTSTRAP_CELLS // max(1, n_seeds))
        pos = 0
        while pos < int(n_boot):
            b = min(chunk, int(n_boot) - pos)
            idx = rng.integers(0, n_seeds, size=(b, n_seeds))
            ba_hat = sums_a[idx].sum(axis=1) / counts_a[idx].sum(axis=1)
            bb_hat = sums_b[idx].sum(axis=1) / counts_b[idx].sum(axis=1)
            boot_deltas[pos : pos + b] = bb_hat - ba_hat
            pos += b
        q_lo = float(alpha) / 2.0
        q_hi = 1.0 - q_lo
        ci_lo = float(np.quantile(boot_deltas, q_lo))
        ci_hi = float(np.quantile(boot_deltas, q_hi))

    significant = bool(math.isfinite(ci_lo) and math.isfinite(ci_hi) and (ci_lo > 0.0 or ci_hi < 0.0))
    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "delta": delta,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "n_seeds": n_seeds,
        "n_games_a": n_games_a,
        "n_games_b": n_games_b,
        "n_pairs": n_pairs,
        "n01": n01,
        "n10": n10,
        "mcnemar_p": mcnemar_p,
        "significant": significant,
        "alpha": float(alpha),
    }


def format_metric_ci(
    mean: float,
    lo: float,
    hi: float,
    as_pct: bool = True,
    *,
    decimals: Optional[int] = None,
    signed: bool = False,
) -> str:
    """Format a metric and its confidence interval cleanly.

    Examples
    --------
    >>> format_metric_ci(0.8333, 0.742, 0.917)
    '83.3% [74.2, 91.7]'
    >>> format_metric_ci(0.083, 0.012, 0.154, as_pct=True, signed=True)
    '+8.3% [+1.2, +15.4]'
    >>> format_metric_ci(0.833, 0.742, 0.917, as_pct=False)
    '0.833 [0.742, 0.917]'
    """
    if mean is None or lo is None or hi is None:
        return "n/a"
    m_f = float(mean)
    lo_f = float(lo)
    hi_f = float(hi)
    if not (math.isfinite(m_f) and math.isfinite(lo_f) and math.isfinite(hi_f)):
        return "n/a"

    d = (1 if as_pct else 3) if decimals is None else int(decimals)
    scale = 100.0 if as_pct else 1.0
    sign_fmt = "+" if signed else ""
    suffix = "%" if as_pct else ""
    return (
        f"{m_f * scale:{sign_fmt}.{d}f}{suffix} "
        f"[{lo_f * scale:{sign_fmt}.{d}f}, {hi_f * scale:{sign_fmt}.{d}f}]"
    )


# ---------------------------------------------------------------------------
# Suite Row Summarization (VTS% / Score% / Completed-Game True Victory%)
# ---------------------------------------------------------------------------
def _parse_bitmask(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return int(val)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            return int(s, 0)
        except ValueError:
            return None
    if isinstance(val, (list, tuple, set, frozenset)):
        mask = 0
        for p in val:
            mask |= 1 << int(p)
        return mask
    return None


def _parse_pid(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool) or val == "":
        return None
    try:
        pid = int(val)
    except (TypeError, ValueError):
        return None
    return pid if pid >= 0 else None


def _first_pid(row: Mapping[str, Any], *keys: str) -> Optional[int]:
    for k in keys:
        if k in row:
            pid = _parse_pid(row[k])
            if pid is not None:
                return pid
    return None


def _first_flag(row: Mapping[str, Any], *keys: str) -> Optional[float]:
    for k in keys:
        if k in row and row[k] is not None and row[k] != "":
            val = row[k]
            if isinstance(val, bool):
                return 1.0 if val else 0.0
            try:
                return float(val)
            except (TypeError, ValueError):
                continue
    return None


def _won_from_pid(pid: Optional[int], mask: Optional[int]) -> Optional[float]:
    if pid is None or mask is None:
        return None
    return 1.0 if ((mask >> pid) & 1) else 0.0


def _victory_id_to_status(vid: int) -> Tuple[bool, str]:
    if vid < 0:
        return (False, "Score/TurnLimit")
    if vid == 0:
        return (False, _VICTORY_ID_MAP[0])
    return (True, _VICTORY_ID_MAP.get(vid, f"Victory_{vid}"))


def _classify_victory(row: Mapping[str, Any]) -> Tuple[bool, str]:
    """Return `(is_true_victory, victory_label)` for one game row."""
    explicit_bool = row.get("is_true_victory")
    if explicit_bool is None:
        explicit_bool = row.get("true_victory")

    vt = row.get("victory_type")
    if vt is None:
        vt = row.get("victory")

    if vt is not None and vt != "":
        if isinstance(vt, int) and not isinstance(vt, bool):
            is_tv, label = _victory_id_to_status(vt)
        else:
            s = str(vt).strip()
            try:
                vid = int(s)
                is_tv, label = _victory_id_to_status(vid)
            except ValueError:
                low = s.lower()
                if low in _NON_TRUE_VICTORY_LABELS:
                    is_tv, label = (False, s or "Score/TurnLimit")
                else:
                    is_tv, label = (True, s)
        if explicit_bool is not None:
            is_tv = bool(explicit_bool)
        return (is_tv, label)

    vid_raw = row.get("victory_id")
    if vid_raw is not None and vid_raw != "" and not isinstance(vid_raw, bool):
        try:
            is_tv, label = _victory_id_to_status(int(vid_raw))
            if explicit_bool is not None:
                is_tv = bool(explicit_bool)
            return (is_tv, label)
        except (TypeError, ValueError):
            pass

    if explicit_bool is not None:
        flag = bool(explicit_bool)
        return (flag, "TrueVictory" if flag else "Score/TurnLimit")

    completed = row.get("completed")
    if completed is not None:
        flag = bool(completed)
        return (flag, "TrueVictory" if flag else "Score/TurnLimit")

    return (False, "Score/TurnLimit")


def _extract_seed_id(row: Mapping[str, Any], idx: int, seed_key: Optional[str] = None) -> Any:
    if seed_key is not None and seed_key in row and row[seed_key] not in (None, ""):
        return row[seed_key]
    pk = row.get("pair_key")
    if pk not in (None, ""):
        return str(pk)
    for k in ("seed", "map_seed", "seed_id"):
        if k in row and row[k] not in (None, ""):
            seed_val = row[k]
            map_val = row.get("map")
            if map_val not in (None, ""):
                return f"s{seed_val}_{str(map_val).strip().lower()}"
            return seed_val
    return f"row_{idx}"


def _extract_horizon(row: Mapping[str, Any]) -> Optional[Tuple[int, str]]:
    for k in ("horizon", "turns", "max_turns", "turn_limit"):
        val = row.get(k)
        if val is None or val == "" or isinstance(val, bool):
            continue
        if isinstance(val, (int, float)):
            t = int(val)
            return (t, f"T{t}")
        s = str(val).strip()
        if s.upper().startswith("T") and s[1:].isdigit():
            t = int(s[1:])
            return (t, f"T{t}")
        if s.isdigit():
            t = int(s)
            return (t, f"T{t}")
        return (0, s)
    return None


def _extract_row_outcomes(
    row: Mapping[str, Any],
    nn_mask_key: str = "mask",
) -> Tuple[Optional[float], Optional[float], Optional[float], bool, str]:
    """Extract `(vts_win, score_win, true_victory_win, is_true_victory, victory_label)`."""
    explicit_mask_val = _parse_bitmask(row.get(nn_mask_key)) if nn_mask_key in row else None
    mask = explicit_mask_val
    if mask is None:
        env = row.get("env")
        if isinstance(env, Mapping):
            mask = _parse_bitmask(env.get("CIV5_NN_MASK"))
            if mask is None:
                mask = _parse_bitmask(env.get("CIV5_VARIANT_MASK"))

    explicit_mask = explicit_mask_val is not None
    is_tv, vic_label = _classify_victory(row)

    vts_pid = _first_pid(row, "vts_winner_pid", "vts_winner", "vts_leader")
    score_pid = _first_pid(row, "score_winner_pid", "score_winner", "score_leader")
    true_pid = _first_pid(
        row,
        "true_victory_winner_pid",
        "true_winner_pid",
        "true_winner",
        "victory_winner_pid",
        "victory_winner",
        "winning_team",
    )
    generic_pid = _first_pid(row, "winner_pid", "winner")

    # 1) Completed-Game True Victory% (strictly conditioned on true victories)
    tv_win: Optional[float] = None
    if is_tv:
        tv_pid = true_pid if true_pid is not None else generic_pid
        if explicit_mask and tv_pid is not None:
            tv_win = _won_from_pid(tv_pid, mask)
        else:
            tv_win = _first_flag(row, "true_victory_nn_won", "victory_nn_won")
            if tv_win is None:
                tv_win = _won_from_pid(tv_pid, mask)
            if tv_win is None:
                tv_win = _first_flag(row, "nn_won")

    # 2) Score% (pure score leader if provided, else generic winner / nn_won)
    sc_pid = score_pid if score_pid is not None else generic_pid
    if explicit_mask and sc_pid is not None:
        score_win = _won_from_pid(sc_pid, mask)
    else:
        score_win = _first_flag(row, "score_nn_won", "nn_score_won", "nn_won")
        if score_win is None:
            score_win = _won_from_pid(sc_pid, mask)

    # 3) VTS% (real-empire zero-wonder winner, or true victory winner if game ended early)
    if explicit_mask and vts_pid is not None:
        vts_win = _won_from_pid(vts_pid, mask)
    elif (not explicit_mask) and (_first_flag(row, "vts_nn_won", "nn_vts_won") is not None):
        vts_win = _first_flag(row, "vts_nn_won", "nn_vts_won")
    elif vts_pid is not None and mask is not None:
        vts_win = _won_from_pid(vts_pid, mask)
    else:
        vts_win = _first_flag(row, "vts_nn_won", "nn_vts_won")
        if vts_win is None and is_tv and tv_win is not None:
            vts_win = tv_win

    return (vts_win, score_win, tv_win, is_tv, vic_label)


def _metric_block(
    seed_outcomes: Dict[Any, List[float]],
    *,
    n_boot: int,
    alpha: float,
    rng_seed: int,
) -> Dict[str, Any]:
    mean, lo, hi, n_games, n_seeds = clustered_bootstrap_ci(
        seed_outcomes,
        n_boot=n_boot,
        alpha=alpha,
        rng_seed=rng_seed,
    )
    wins = int(round(sum(sum(vs) for vs in seed_outcomes.values()))) if n_games > 0 else 0
    return {
        "mean": mean,
        "ci_lo": lo,
        "ci_hi": hi,
        "n_games": n_games,
        "n_seeds": n_seeds,
        "wins": wins,
        "formatted": format_metric_ci(mean, lo, hi, as_pct=True),
        "seed_outcomes": {k: list(v) for k, v in seed_outcomes.items()},
    }


def _summarize_rows_core(
    rows: Sequence[Mapping[str, Any]],
    nn_mask_key: str,
    *,
    seed_key: Optional[str],
    n_boot: int,
    alpha: float,
    rng_seed: int,
) -> Dict[str, Any]:
    all_seeds: set = set()
    vts_by_seed: Dict[Any, List[float]] = {}
    score_by_seed: Dict[Any, List[float]] = {}
    tv_by_seed: Dict[Any, List[float]] = {}
    victory_breakdown: Dict[str, int] = {}
    n_completed = 0

    for idx, row in enumerate(rows):
        sid = _extract_seed_id(row, idx, seed_key=seed_key)
        all_seeds.add(sid)
        vts_w, score_w, tv_w, is_tv, vic_label = _extract_row_outcomes(row, nn_mask_key=nn_mask_key)

        victory_breakdown[vic_label] = victory_breakdown.get(vic_label, 0) + 1
        if vts_w is not None:
            vts_by_seed.setdefault(sid, []).append(float(vts_w))
        if score_w is not None:
            score_by_seed.setdefault(sid, []).append(float(score_w))
        if is_tv and tv_w is not None:
            n_completed += 1
            tv_by_seed.setdefault(sid, []).append(float(tv_w))

    n_games = len(rows)
    completion_rate = float(n_completed / n_games) if n_games > 0 else 0.0

    vts_block = _metric_block(vts_by_seed, n_boot=n_boot, alpha=alpha, rng_seed=rng_seed)
    score_block = _metric_block(score_by_seed, n_boot=n_boot, alpha=alpha, rng_seed=rng_seed)
    tv_block = _metric_block(tv_by_seed, n_boot=n_boot, alpha=alpha, rng_seed=rng_seed)
    tv_block["total_games"] = n_games
    tv_block["completion_rate"] = completion_rate

    return {
        "n_games": n_games,
        "n_seeds": len(all_seeds),
        "n_completed": n_completed,
        "completion_rate": completion_rate,
        "vts": vts_block,
        "score": score_block,
        "true_victory": tv_block,
        "victory_breakdown": dict(sorted(victory_breakdown.items())),
    }


def summarize_suite_rows(
    rows: Sequence[Mapping[str, Any]],
    nn_mask_key: str = "mask",
    *,
    seed_key: Optional[str] = None,
    n_boot: int = 5000,
    alpha: float = 0.05,
    rng_seed: int = 42,
) -> Dict[str, Any]:
    """Summarize an evaluation suite into VTS%, Score%, and Completed-Game True Victory%.

    Computes map-seed-clustered 95% CIs (or `1 - alpha` CIs) separately for:
      - `vts`: Real-Empire VTS win rate across all games with VTS adjudication.
      - `score`: Civ 5 Score win rate across all games with Score adjudication.
      - `true_victory`: Win rate conditioned strictly on completed games ending
        in a non-timeout true victory (Domination, Space Race, Cultural,
        Diplomatic), along with `completion_rate` (`n_completed / n_games`).

    When rows carry a turn-horizon key (`turns`, `max_turns`, `turn_limit`, or
    `horizon`, e.g., `200` / `360`), `by_horizon` is also populated (`"T200"`,
    `"T360"`, etc.) so mixed T200/T360 suites stay cleanly separated.

    Supports both raw suite rows using a seat bitmask (`row[nn_mask_key]` +
    `vts_winner`/`score_winner`/`winner_pid`) and pre-parsed `eval_chains`
    rows (`vts_nn_won`, `nn_won`, `victory_type`).
    """
    _validate_bootstrap_params(n_boot, alpha)

    summary = _summarize_rows_core(
        rows,
        nn_mask_key=nn_mask_key,
        seed_key=seed_key,
        n_boot=n_boot,
        alpha=alpha,
        rng_seed=rng_seed,
    )

    horizon_groups: Dict[Tuple[int, str], List[Mapping[str, Any]]] = {}
    for row in rows:
        h = _extract_horizon(row)
        if h is not None:
            horizon_groups.setdefault(h, []).append(row)

    by_horizon: Dict[str, Dict[str, Any]] = {}
    for key in sorted(horizon_groups.keys()):
        _, label = key
        by_horizon[label] = _summarize_rows_core(
            horizon_groups[key],
            nn_mask_key=nn_mask_key,
            seed_key=seed_key,
            n_boot=n_boot,
            alpha=alpha,
            rng_seed=rng_seed,
        )

    if len(by_horizon) == 1:
        horizon_name: Optional[str] = next(iter(by_horizon.keys()))
    elif len(by_horizon) > 1:
        horizon_name = "mixed"
    else:
        horizon_name = None

    summary["horizon"] = horizon_name
    summary["by_horizon"] = by_horizon
    return summary


# ---------------------------------------------------------------------------
# Draw-Aware Paired W/L/D Summary & Multiple-Comparison Control
# ---------------------------------------------------------------------------
def elo_from_winrate(p: float, eps: float = 1e-6) -> float:
    """Logistic Elo delta corresponding to win-score `p` in `(0, 1)`."""
    pf = float(p)
    if not math.isfinite(pf):
        return float("nan")
    eps_f = float(eps)
    if not (0.0 < eps_f < 0.5):
        raise ValueError(f"eps must be in (0, 0.5), got {eps}")
    p_c = max(eps_f, min(1.0 - eps_f, pf))
    return 400.0 * math.log10(p_c / (1.0 - p_c))


def paired_wld_summary(
    wins: int,
    losses: int,
    draws: int,
    n_boot: int = 4000,
    seed: int = 42,
    *,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Compute a draw-aware paired Win/Loss/Draw summary with bootstrap & Elo CIs.

    Parameters
    ----------
    wins, losses, draws:
        Non-negative integer counts of paired match outcomes (`W`, `L`, `D`).
    n_boot:
        Number of paired multinomial bootstrap replicates (default 4000).
    seed:
        RNG seed for `numpy.random.default_rng` (default 42).
    alpha:
        Two-sided significance level (default 0.05 -> 95% CI).

    Returns
    -------
    dict
        Keys:
          - `wins`, `losses`, `draws`, `n_total`, `n_decisive`
          - `win_score`: `(W + 0.5 * D) / N`
          - `win_score_ci_lo`, `win_score_ci_hi`
          - `decisive_win_rate`: `W / (W + L)` (NaN when `W + L == 0`)
          - `score_delta`: `win_score - 0.5` (`= 0.5 * (W - L) / N`)
          - `score_delta_ci_lo`, `score_delta_ci_hi`
          - `net_delta`: `(W - L) / N` (`= 2 * score_delta`, paired `B - A`)
          - `net_delta_ci_lo`, `net_delta_ci_hi`
          - `mcnemar_p`: exact two-sided McNemar p-value on decisive pairs `(W, L)`
          - `elo_delta`, `elo_ci_lo`, `elo_ci_hi`
          - `significant`: `True` iff bootstrap CI on `score_delta` excludes `0.0`
          - `alpha`
    """
    _validate_bootstrap_params(n_boot, alpha)
    w = int(wins)
    l = int(losses)
    d = int(draws)
    if w < 0 or l < 0 or d < 0:
        raise ValueError(f"W/L/D counts must be non-negative, got W={w}, L={l}, D={d}")

    n_total = w + l + d
    n_decisive = w + l
    mcnemar_p = exact_mcnemar_pvalue(w, l)

    if n_total == 0:
        nan = float("nan")
        return {
            "wins": 0,
            "losses": 0,
            "draws": 0,
            "n_total": 0,
            "n_decisive": 0,
            "win_score": nan,
            "win_score_ci_lo": nan,
            "win_score_ci_hi": nan,
            "decisive_win_rate": nan,
            "score_delta": nan,
            "score_delta_ci_lo": nan,
            "score_delta_ci_hi": nan,
            "net_delta": nan,
            "net_delta_ci_lo": nan,
            "net_delta_ci_hi": nan,
            "mcnemar_p": 1.0,
            "elo_delta": nan,
            "elo_ci_lo": nan,
            "elo_ci_hi": nan,
            "significant": False,
            "alpha": float(alpha),
        }

    win_score = float((w + 0.5 * d) / n_total)
    decisive_win_rate = float(w / n_decisive) if n_decisive > 0 else float("nan")
    score_delta = win_score - 0.5
    net_delta = float((w - l) / n_total)

    if n_total == 1:
        ws_lo = ws_hi = win_score
    else:
        rng = np.random.default_rng(int(seed))
        probs = np.array([w / n_total, l / n_total, d / n_total], dtype=np.float64)
        # Multinomial resampling of (W, L, D) is exact for i.i.d. pair resampling with replacement.
        draws_m = rng.multinomial(n_total, probs, size=int(n_boot))
        boot_scores = (draws_m[:, 0] + 0.5 * draws_m[:, 2]) / float(n_total)
        q_lo = float(alpha) / 2.0
        q_hi = 1.0 - q_lo
        ws_lo = float(np.quantile(boot_scores, q_lo))
        ws_hi = float(np.quantile(boot_scores, q_hi))

    sd_lo = ws_lo - 0.5
    sd_hi = ws_hi - 0.5
    nd_lo = 2.0 * sd_lo
    nd_hi = 2.0 * sd_hi

    elo_delta = elo_from_winrate(win_score)
    elo_ci_lo = elo_from_winrate(ws_lo)
    elo_ci_hi = elo_from_winrate(ws_hi)

    significant = bool(math.isfinite(sd_lo) and math.isfinite(sd_hi) and (sd_lo > 0.0 or sd_hi < 0.0))
    return {
        "wins": w,
        "losses": l,
        "draws": d,
        "n_total": n_total,
        "n_decisive": n_decisive,
        "win_score": win_score,
        "win_score_ci_lo": ws_lo,
        "win_score_ci_hi": ws_hi,
        "decisive_win_rate": decisive_win_rate,
        "score_delta": score_delta,
        "score_delta_ci_lo": sd_lo,
        "score_delta_ci_hi": sd_hi,
        "net_delta": net_delta,
        "net_delta_ci_lo": nd_lo,
        "net_delta_ci_hi": nd_hi,
        "mcnemar_p": mcnemar_p,
        "elo_delta": elo_delta,
        "elo_ci_lo": elo_ci_lo,
        "elo_ci_hi": elo_ci_hi,
        "significant": significant,
        "alpha": float(alpha),
    }


def _validate_p_values(p_values: Sequence[float]) -> List[float]:
    ps: List[float] = []
    for i, val in enumerate(p_values):
        pf = float(val)
        if not math.isfinite(pf) or pf < 0.0 or pf > 1.0:
            raise ValueError(f"p_values[{i}] must be finite and in [0, 1], got {val}")
        ps.append(pf)
    return ps


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """Exact step-down Holm-Bonferroni adjusted p-values (FWER control).

    Matches R's `p.adjust(p, method="holm")`:
      1. Sort raw p-values ascending: `p_(0) <= p_(1) <= ... <= p_(m-1)`.
      2. Compute `adj_(r) = min(1.0, max_{j <= r} (m - j) * p_(j))`.
      3. Return adjusted p-values in the original input order.
    """
    ps = _validate_p_values(p_values)
    m = len(ps)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda idx: ps[idx])
    out = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        scaled = (m - rank) * ps[idx]
        if scaled > running_max:
            running_max = scaled
        out[idx] = min(1.0, running_max)
    return out


def benjamini_hochberg_adjust(p_values: Sequence[float]) -> List[float]:
    """Exact step-up Benjamini-Hochberg adjusted q-values (FDR control).

    Matches R's `p.adjust(p, method="BH")`:
      1. Sort raw p-values ascending: `p_(1) <= p_(2) <= ... <= p_(m)`.
      2. Compute `q_(k) = min(1.0, min_{j >= k} (m / j) * p_(j))`.
      3. Return q-values in the original input order.
    """
    ps = _validate_p_values(p_values)
    m = len(ps)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda idx: ps[idx])
    out = [0.0] * m
    running_min = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        scaled = (m / float(rank + 1)) * ps[idx]
        if scaled < running_min:
            running_min = scaled
        out[idx] = min(1.0, running_min)
    return out


def multiple_testing_verdict(
    raw_p: float,
    n_screened: int,
    alpha: float = 0.05,
    *,
    rank: int = 1,
) -> Dict[str, Any]:
    """Evaluate raw vs Bonferroni/Holm-adjusted significance across `n_screened` candidates.

    Prevents promoting an exploratory discovery candidate whose unadjusted p-value
    (e.g. `p = 0.065` or `p = 0.02` out of `M = 20` screened arms) does not
    survive family-wise error rate control.
    """
    p_val = float(raw_p)
    if not math.isfinite(p_val) or p_val < 0.0 or p_val > 1.0:
        raise ValueError(f"raw_p must be finite and in [0, 1], got {raw_p}")
    m = int(n_screened)
    if m < 1:
        raise ValueError(f"n_screened must be >= 1, got {n_screened}")
    a = float(alpha)
    if not (0.0 < a < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    r = int(rank)
    if r < 1 or r > m:
        raise ValueError(f"rank must be in [1, {m}], got {rank}")

    holm_mult = m - r + 1
    bonferroni_p = min(1.0, p_val * m)
    holm_p = min(1.0, p_val * holm_mult)
    bonferroni_alpha = a / float(m)
    holm_alpha = a / float(holm_mult)

    raw_sig = bool(p_val < a)
    bonf_sig = bool(bonferroni_p < a)
    holm_sig = bool(holm_p < a)
    confirmed = holm_sig

    if confirmed:
        verdict = "CONFIRMED"
        reason = (
            f"Confirmed after screening {m} candidate(s): "
            f"raw_p={p_val:.4g}, holm_p={holm_p:.4g} < alpha={a:.4g}"
        )
    elif raw_sig:
        verdict = "RAW_ONLY_UNCONFIRMED"
        reason = (
            f"Raw p={p_val:.4g} < {a:.4g} does NOT survive multiple-testing control "
            f"across {m} screened candidate(s) (bonferroni_p={bonferroni_p:.4g}, holm_p={holm_p:.4g})"
        )
    else:
        verdict = "NOT_SIGNIFICANT"
        reason = (
            f"Not significant even before adjustment (raw_p={p_val:.4g} >= {a:.4g}; "
            f"across {m} screened candidate(s): bonferroni_p={bonferroni_p:.4g}, holm_p={holm_p:.4g})"
        )

    return {
        "raw_p": p_val,
        "n_screened": m,
        "rank": r,
        "alpha": a,
        "bonferroni_p": bonferroni_p,
        "holm_p": holm_p,
        "bonferroni_alpha": bonferroni_alpha,
        "holm_alpha": holm_alpha,
        "raw_significant": raw_sig,
        "bonferroni_significant": bonf_sig,
        "holm_significant": holm_sig,
        "confirmed": confirmed,
        "verdict": verdict,
        "reason": reason,
    }


def fit_plackett_luce_elo(
    finish_orders: Sequence[Sequence[str]],
    *,
    anchor_name: Optional[str] = None,
    anchor_elo: float = 1500.0,
    max_iter: int = 500,
    tol: float = 1e-8,
    prior_strength: float = 1e-3,
) -> Dict[str, float]:
    """Fit multiplayer Plackett-Luce / Bradley-Terry MLE Elo ratings over finish rankings.

    Each element of `finish_orders` is an ordered list of player/model names from 1st place
    to last place (e.g., 6-seat multiplayer Civ V finish order = 15 pairwise comparisons/game).
    Uses Hunter's (2004) MM algorithm with tiny symmetric Dirichlet/L2 regularization so
    undefeated/winless models remain finite and exact.
    """
    players = sorted({str(p) for order in finish_orders for p in order})
    if not players:
        return {}
    if len(players) == 1:
        return {players[0]: float(anchor_elo)}

    idx = {p: i for i, p in enumerate(players)}
    n = len(players)
    indexed_orders = [[idx[str(p)] for p in order] for order in finish_orders if len(order) >= 2]
    if not indexed_orders:
        return {p: float(anchor_elo) for p in players}

    # Count non-last appearances (wins of each choice stage)
    wins = [float(prior_strength)] * n
    for order in indexed_orders:
        for pos in range(len(order) - 1):
            wins[order[pos]] += 1.0

    gamma = [1.0] * n
    for _ in range(max_iter):
        denom = [float(prior_strength)] * n
        for order in indexed_orders:
            m = len(order)
            # Suffix sums of remaining strengths
            suffix = [0.0] * m
            acc = 0.0
            for pos in range(m - 1, -1, -1):
                acc += gamma[order[pos]]
                suffix[pos] = acc
            for pos in range(m - 1):
                inv_s = 1.0 / max(1e-15, suffix[pos])
                for j in range(pos, m):
                    denom[order[j]] += inv_s

        new_gamma = [wins[i] / max(1e-15, denom[i]) for i in range(n)]
        # Normalize geometric mean to 1 for numerical stability
        log_mean = sum(math.log(max(1e-15, g)) for g in new_gamma) / n
        scale = math.exp(-log_mean)
        new_gamma = [g * scale for g in new_gamma]
        diff = max(abs(new_gamma[i] - gamma[i]) for i in range(n))
        gamma = new_gamma
        if diff < tol:
            break

    raw_elo = {players[i]: (400.0 / math.log(10.0)) * math.log(max(1e-15, gamma[i])) for i in range(n)}
    if anchor_name is not None and anchor_name in raw_elo:
        shift = float(anchor_elo) - raw_elo[anchor_name]
    else:
        shift = float(anchor_elo) - (sum(raw_elo.values()) / n)
    return {p: round(v + shift, 2) for p, v in raw_elo.items()}


def spearman_rank_correlation(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute exact tie-aware Spearman rank correlation rho (returns NaN if <2 valid pairs)."""
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys) if math.isfinite(float(x)) and math.isfinite(float(y))]
    n = len(pairs)
    if n < 2:
        return float("nan")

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
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    dx = math.sqrt(sum((rx[i] - mx) ** 2 for i in range(n)))
    dy = math.sqrt(sum((ry[i] - my) ** 2 for i in range(n)))
    if dx <= 0.0 or dy <= 0.0:
        return float("nan")
    return round(num / (dx * dy), 4)
