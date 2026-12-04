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
]

# Civ 5 Vox Populi victory IDs matching `eval_chains.VICTORY_ID_MAP`.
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
