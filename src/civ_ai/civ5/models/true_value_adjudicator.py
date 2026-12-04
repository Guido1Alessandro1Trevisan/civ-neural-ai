"""Wave 9 Learned Terminal Value Adjudicator `V_true(s_T200)`.

Replaces hand-weighted Turn-200 heuristic scoring (VTS) with a learned,
permutation-equivariant terminal win-probability adjudicator trained on full
T380 rollouts (where true victory outcomes are known) and gated strictly
against VTS on held-out Brier score and ROC-AUC.

Architecture & Components:
  1. Zero-Torch Feature Extractor (`extract_adjudicator_features`):
     Pure-NumPy extraction of `[N_civs, D_F]` human-fair relative features at
     `target_turn` plus 30-turn pace deltas (`target_turn - 30 -> target_turn`)
     from `summary.csv`, `wars.csv`, and `events.csv`. Zero future leakage
     (`turn > target_turn` strictly ignored) and zero hand-picked VTS weights.
  2. Permutation-Equivariant DeepSets (`TrueValueDeepSets`, ~16K params) +
     L2 Multinomial Ridge Baseline (`TrueValueRidge`):
     `phi(x_i) -> alive-only mean/max pool -> psi([phi(x_i), pool]) -> logit_i`,
     with dead civs masked to `-inf`, trained with 6-civ cross-entropy on the
     true T380 winner plus post-hoc validation temperature scaling.
  3. Strict Promotion Gate (`train_adjudicator`):
     Computes held-out Brier score and ROC-AUC for DeepSets, Ridge, and
     temperature-calibrated VTS; only sets `promoted=True` when
     `Brier(V_true) < Brier(VTS) and AUC(V_true) > AUC(VTS)`.
  4. Pure-NumPy Inference & Serialization (`save_adjudicator_npz`,
     `load_adjudicator_npz`, `predict_win_probs_np`,
     `score_to_terminal_reward_np`):
     Zero-Torch CPU actor inference (`< 0.1 ms/game`) and zero-sum centered
     terminal reward mapping strictly inside `[-1.25, +1.35]`.
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False


# ---------------------------------------------------------------------------
# Constants & Feature Schema (Zero-Torch)
# ---------------------------------------------------------------------------
ADJUDICATOR_FORMAT_VERSION = 1

# 15 core human-fair summary metrics (zero raw Civ5 score / zero VTS weights)
SHARE_METRICS: Tuple[str, ...] = (
    "science",
    "techs",
    "production",
    "food",
    "population",
    "cities",
    "land",
    "policies",
    "wonders",
    "military_might",
    "military_units",
    "workers",
    "improved_plots",
    "gold",
    "gold_per_turn",
)

# 10 compounding trajectory metrics for 30-turn net-gain shares
GROWTH_METRICS: Tuple[str, ...] = (
    "science",
    "techs",
    "production",
    "food",
    "population",
    "cities",
    "land",
    "policies",
    "military_might",
    "improved_plots",
)

STRUCTURAL_FEATURES: Tuple[str, ...] = (
    "tall_pop_per_city_share",
    "tall_pop_per_city_rank",
    "sci_per_city_share",
    "prod_per_city_share",
    "supply_cap_util",
    "over_supply_flag",
    "workers_per_city",
    "improved_per_pop",
)

SOLVENCY_FEATURES: Tuple[str, ...] = (
    "happiness_tanh",
    "happiness_rank",
    "d30_happiness_tanh",
    "unhappy_flag",
    "severe_unhappy_flag",
    "bankrupt_flag",
    "neg_gpt_flag",
    "gpt_tanh",
)

WAR_EVENT_FEATURES: Tuple[str, ...] = (
    "active_wars_tanh",
    "active_major_wars_tanh",
    "recent_war_turns_tanh",
    "warscore_tanh",
    "d30_warscore_tanh",
    "warvalue_lost_share",
    "warvalue_net_tanh",
    "d30_warvalue_net_tanh",
    "cities_captured_tanh",
    "cities_lost_tanh",
    "d30_cities_captured_tanh",
    "d30_cities_lost_tanh",
)

FEATURE_NAMES: Tuple[str, ...] = (
    ("alive",)
    + tuple(f"share_{m}" for m in SHARE_METRICS)
    + tuple(f"rank_{m}" for m in SHARE_METRICS)
    + tuple(f"d30_share_{m}" for m in SHARE_METRICS)
    + tuple(f"d30_gain_share_{m}" for m in GROWTH_METRICS)
    + STRUCTURAL_FEATURES
    + SOLVENCY_FEATURES
    + WAR_EVENT_FEATURES
)

D_F: int = len(FEATURE_NAMES)  # 1 + 15 + 15 + 15 + 10 + 8 + 8 + 12 = 84
FEATURE_INDEX: Dict[str, int] = {name: i for i, name in enumerate(FEATURE_NAMES)}

DEFAULT_HIDDEN_DIM = 64
DEFAULT_PSI_DIM = 32

CsvOrRows = Union[
    Sequence[Mapping[str, Any]],
    str,
    Path,
    bytes,
    bytearray,
    memoryview,
    io.BytesIO,
    io.StringIO,
]


# ---------------------------------------------------------------------------
# Safe Parsing Helpers (Zero-Torch)
# ---------------------------------------------------------------------------
def _safe_float(row: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    val = row.get(key)
    if val is None or val == "":
        return default
    try:
        out = float(val)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _safe_int(row: Mapping[str, Any], key: str, default: int = 0) -> int:
    val = row.get(key)
    if val is None or val == "":
        return default
    try:
        out = float(val)
        return int(out) if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


@contextlib.contextmanager
def _open_csv_text(src: Union[str, Path, bytes, bytearray, memoryview, io.BytesIO, io.StringIO]):
    if isinstance(src, (bytes, bytearray, memoryview)):
        yield io.StringIO(bytes(src).decode("utf-8", errors="replace"))
    elif isinstance(src, io.BytesIO):
        yield io.StringIO(src.getvalue().decode("utf-8", errors="replace"))
    elif isinstance(src, io.StringIO):
        src.seek(0)
        yield src
    elif isinstance(src, str) and ("\n" in src or "\r" in src):
        yield io.StringIO(src)
    else:
        with open(src, "r", newline="", encoding="utf-8") as f:
            yield f


def _coerce_rows(src: Optional[CsvOrRows]) -> List[Mapping[str, Any]]:
    """Accept either an iterable of dict-like rows or a CSV path/bytes/StringIO."""
    if src is None:
        return []
    if isinstance(src, (str, Path, bytes, bytearray, memoryview, io.BytesIO, io.StringIO)):
        if isinstance(src, (bytes, bytearray, memoryview)) and len(src) == 0:
            return []
        if isinstance(src, Path) and not src.exists():
            return []
        if isinstance(src, str) and ("\n" not in src and "\r" not in src) and not Path(src).exists():
            return []
        with _open_csv_text(src) as f:
            return list(csv.DictReader(f))
    return list(src)


# ---------------------------------------------------------------------------
# Pure-NumPy Relative Feature Helpers
# ---------------------------------------------------------------------------
def _centered_alive_shares(values: np.ndarray, alive_mask: np.ndarray) -> np.ndarray:
    """Compute centered relative shares among alive civs: clip(share / uniform - 1, -1.5, 2.5)."""
    n = values.shape[0]
    out = np.zeros(n, dtype=np.float32)
    alive_idx = np.flatnonzero(alive_mask)
    n_alive = int(alive_idx.size)
    if n_alive == 0:
        return out
    pos_vals = np.maximum(values[alive_idx].astype(np.float64), 0.0)
    tot = float(pos_vals.sum())
    if tot <= 1e-8:
        return out
    uniform = 1.0 / float(n_alive)
    shares = pos_vals / tot
    centered = np.clip(shares / uniform - 1.0, -1.5, 2.5)
    out[alive_idx] = centered.astype(np.float32)
    return out


def _alive_ranks(values: np.ndarray, alive_mask: np.ndarray) -> np.ndarray:
    """Compute average-tie ranks in [-1, +1] across alive civs (dead civs = -1.0)."""
    n = values.shape[0]
    out = np.full(n, -1.0, dtype=np.float32)
    alive_idx = np.flatnonzero(alive_mask)
    n_alive = int(alive_idx.size)
    if n_alive == 0:
        return out
    if n_alive == 1:
        out[alive_idx[0]] = 0.0
        return out
    vals = values[alive_idx].astype(np.float64)
    order = np.argsort(vals, kind="mergesort")
    pos = 0
    while pos < n_alive:
        end = pos + 1
        while end < n_alive and vals[order[end]] == vals[order[pos]]:
            end += 1
        avg_idx = 0.5 * (pos + end - 1)
        rk = 2.0 * (avg_idx / float(n_alive - 1)) - 1.0
        for j in range(pos, end):
            out[alive_idx[order[j]]] = float(rk)
        pos = end
    return out


def _select_turn_le(sorted_turns: Sequence[int], target_turn: int) -> int:
    """Pick the largest recorded turn <= target_turn (or earliest turn if all > target_turn)."""
    if not sorted_turns:
        raise ValueError("No turns found in summary_rows")
    best = sorted_turns[0]
    for t in sorted_turns:
        if t <= target_turn:
            best = t
        else:
            break
    return best


def _select_nearest_turn_le(sorted_turns: Sequence[int], target_turn: int, max_turn: int) -> int:
    """Pick the recorded turn <= max_turn closest to target_turn."""
    eligible = [t for t in sorted_turns if t <= max_turn]
    if not eligible:
        return sorted_turns[0]
    return min(eligible, key=lambda t: (abs(t - target_turn), t))


def _parse_summary_by_turn(
    summary_rows: CsvOrRows,
) -> Tuple[Dict[int, Dict[int, Dict[str, float]]], List[int], List[int], Dict[str, bool]]:
    """Parse summary rows into `{turn: {player: metrics}}`, sorted turns, sorted players, col flags."""
    rows = _coerce_rows(summary_rows)
    if not rows:
        raise ValueError("Empty summary_rows")

    by_turn: Dict[int, Dict[int, Dict[str, float]]] = {}
    players_set = set()
    col_flags = {
        "has_production": False,
        "has_culture": False,
        "has_happiness": False,
        "has_gold": False,
        "has_gpt": False,
        "has_soft_supply": False,
    }

    for row in rows:
        if "production" in row and row.get("production") not in (None, ""):
            col_flags["has_production"] = True
        if ("culture" in row and row.get("culture") not in (None, "")) or (
            "culture_per_turn" in row and row.get("culture_per_turn") not in (None, "")
        ):
            col_flags["has_culture"] = True
        if "happiness" in row and row.get("happiness") not in (None, ""):
            col_flags["has_happiness"] = True
        if "gold" in row and row.get("gold") not in (None, ""):
            col_flags["has_gold"] = True
        if "gold_per_turn" in row and row.get("gold_per_turn") not in (None, ""):
            col_flags["has_gpt"] = True
        if "soft_supply_cap" in row and row.get("soft_supply_cap") not in (None, ""):
            col_flags["has_soft_supply"] = True

        t = _safe_int(row, "turn")
        p = _safe_int(row, "player")
        players_set.add(p)

        mil_units = _safe_float(row, "military_units", -1.0)
        if mil_units < 0.0:
            mil_units = max(_safe_float(row, "units", 0.0), 0.0)

        culture_val = _safe_float(row, "culture", _safe_float(row, "culture_per_turn", 0.0))

        by_turn.setdefault(t, {})[p] = {
            "alive": 1.0 if _safe_float(row, "alive", 1.0) > 0.5 else 0.0,
            "science": max(_safe_float(row, "science"), 0.0),
            "techs": max(_safe_float(row, "techs"), 0.0),
            "production": max(_safe_float(row, "production"), 0.0),
            "food": max(_safe_float(row, "food"), 0.0),
            "population": max(_safe_float(row, "population"), 0.0),
            "cities": max(_safe_float(row, "cities"), 0.0),
            "land": max(_safe_float(row, "land"), 0.0),
            "policies": max(_safe_float(row, "policies"), 0.0),
            "culture": max(culture_val, 0.0),
            "wonders": max(_safe_float(row, "wonders"), 0.0),
            "military_might": max(_safe_float(row, "military_might"), 0.0),
            "military_units": max(mil_units, 0.0),
            "soft_supply_cap": max(_safe_float(row, "soft_supply_cap"), 0.0),
            "workers": max(_safe_float(row, "workers"), 0.0),
            "improved_plots": max(_safe_float(row, "improved_plots"), 0.0),
            "gold": max(_safe_float(row, "gold"), 0.0),
            "gold_raw": _safe_float(row, "gold"),
            "gold_per_turn": max(_safe_float(row, "gold_per_turn"), 0.0),
            "gpt_raw": _safe_float(row, "gold_per_turn"),
            "happiness": _safe_float(row, "happiness"),
            "wars": max(_safe_float(row, "wars"), 0.0),
        }

    sorted_turns = sorted(by_turn.keys())
    players = sorted(players_set)
    return by_turn, sorted_turns, players, col_flags


def compute_vts_baseline_scores(
    summary_rows: CsvOrRows,
    target_turn: int = 200,
    players: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Compute the exact Wave 9A solvency-gated VTS vector at `target_turn` (matching dataset.py).

    Returns float32 array `[N_civs]` aligned with `players` (or sorted players in `summary_rows`).
    Dead civs receive `-1.0`.
    """
    from civ_ai.civ5.training.dataset import (
        VTS_CORE_WEIGHTS,
        VTS_PROD_WEIGHT,
        compute_vts_bankrupt_penalty,
        compute_vts_unhappy_penalty,
    )

    by_turn, sorted_turns, parsed_players, col_flags = _parse_summary_by_turn(summary_rows)
    plist = list(players) if players is not None else parsed_players
    n_players = len(plist)
    t_cur = _select_turn_le(sorted_turns, target_turn)
    cur_rows = by_turn[t_cur]

    alive_mask = np.array(
        [(p in cur_rows and cur_rows[p]["alive"] > 0.5) for p in plist],
        dtype=bool,
    )
    alive_players = [p for p, a in zip(plist, alive_mask) if a]
    out = np.full(n_players, -1.0, dtype=np.float32)
    if not alive_players:
        return out

    metric_maps: Dict[str, Dict[int, float]] = {}
    metric_totals: Dict[str, float] = {}
    active_weights: List[Tuple[str, float]] = []

    for k, w in VTS_CORE_WEIGHTS:
        m = {p: max(cur_rows[p][k], 0.0) for p in alive_players}
        tot = sum(m.values())
        if tot > 1e-6:
            metric_maps[k] = m
            metric_totals[k] = tot
            active_weights.append((k, w))

    if col_flags["has_production"]:
        m_prod = {p: max(cur_rows[p]["production"], 0.0) for p in alive_players}
        tot_prod = sum(m_prod.values())
        if tot_prod > 1e-6:
            metric_maps["production"] = m_prod
            metric_totals["production"] = tot_prod
            active_weights.append(("production", VTS_PROD_WEIGHT))

    if not active_weights:
        out[alive_mask] = 0.0
        return out

    w_sum = sum(w for _, w in active_weights)
    norm_weights = [(k, w / w_sum) for k, w in active_weights]
    uniform_alive = 1.0 / float(len(alive_players))

    for idx, p in enumerate(plist):
        if not alive_mask[idx]:
            out[idx] = -1.0
            continue
        vts_val = 0.0
        for k, w_k in norm_weights:
            share_k = metric_maps[k][p] / metric_totals[k]
            vts_val += w_k * (share_k / uniform_alive - 1.0)
        if col_flags["has_happiness"]:
            vts_val -= compute_vts_unhappy_penalty(cur_rows[p]["happiness"])
        if col_flags["has_gold"] and col_flags["has_gpt"]:
            vts_val -= compute_vts_bankrupt_penalty(
                cur_rows[p]["gold_raw"],
                cur_rows[p]["gpt_raw"],
            )
        out[idx] = float(vts_val)
    return out


def compute_vts_from_features(features: np.ndarray) -> np.ndarray:
    """Reconstruct Wave 9A solvency-gated VTS directly from `[N, D_F]` adjudicator features.

    Synced with `dataset.py::_compute_vts_raw_from_maps`:
      - Renormalizes weights over the 5 core metrics when `production` is absent / all-zero.
      - Smooth happiness penalty strictly below -4 up to 0.20 at <= -14.
      - Smooth bankruptcy penalty strictly below -3 GPT when gold <= 0 up to 0.20 at <= -23 GPT.
    """
    feats = np.asarray(features, dtype=np.float32)
    alive = feats[:, FEATURE_INDEX["alive"]] > 0.5
    # Wave 9A Deity-Breaker VTS weights (zero Wonder points, zero culture distraction)
    core_items = (
        ("share_science", 0.24),
        ("share_techs", 0.10),
        ("share_population", 0.15),
        ("share_cities", 0.18),
        ("share_military_might", 0.18),
    )
    has_prod = bool(
        np.any(alive)
        and (
            np.any(np.abs(feats[alive, FEATURE_INDEX["share_production"]]) > 1e-7)
            or np.any(np.abs(feats[alive, FEATURE_INDEX["d30_share_production"]]) > 1e-7)
            or np.any(np.abs(feats[alive, FEATURE_INDEX["d30_gain_share_production"]]) > 1e-7)
            or np.any(np.abs(feats[alive, FEATURE_INDEX["prod_per_city_share"]]) > 1e-7)
        )
    )
    w_items = core_items + ((("share_production", 0.15),) if has_prod else ())
    w_sum = sum(w for _, w in w_items)
    vts = np.zeros(feats.shape[0], dtype=np.float32)
    for fname, w in w_items:
        vts += (w / w_sum) * feats[:, FEATURE_INDEX[fname]]
    hap_tanh = np.clip(feats[:, FEATURE_INDEX["happiness_tanh"]], -0.99999, 0.99999)
    hap_est = 15.0 * np.arctanh(hap_tanh)
    unhappy_pen = 0.20 * np.clip((-4.0 - hap_est) / 10.0, 0.0, 1.0)
    vts -= unhappy_pen.astype(np.float32)
    gpt_tanh = np.clip(feats[:, FEATURE_INDEX["gpt_tanh"]], -0.99999, 0.99999)
    gpt_est = 50.0 * np.arctanh(gpt_tanh)
    bankrupt_pen = (
        0.20
        * feats[:, FEATURE_INDEX["bankrupt_flag"]]
        * np.clip((-gpt_est - 3.0) / 20.0, 0.0, 1.0)
    )
    vts -= bankrupt_pen.astype(np.float32)
    vts = np.where(alive, vts, -1.0).astype(np.float32)
    return vts


def extract_adjudicator_features(
    summary_rows: CsvOrRows,
    wars_rows: Optional[CsvOrRows] = None,
    events_rows: Optional[CsvOrRows] = None,
    target_turn: int = 200,
    delta_window: int = 30,
    players: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Zero-Torch Pure-NumPy feature extractor producing `[N_civs, D_F]` at `target_turn`.

    Extracts human-fair relative shares, ranks, 30-turn pace deltas, structural
    efficiency ratios, solvency signals, and war/capture history from
    `summary.csv`, `wars.csv`, and `events.csv` with strictly zero future
    leakage (`turn > target_turn` ignored) and zero hand-picked VTS weights.
    """
    by_turn, sorted_turns, parsed_players, _ = _parse_summary_by_turn(summary_rows)
    plist = list(players) if players is not None else parsed_players
    n = len(plist)
    if n == 0:
        raise ValueError("No players found in summary_rows")
    p_to_idx = {p: i for i, p in enumerate(plist)}

    t_cur = _select_turn_le(sorted_turns, int(target_turn))
    t_prev = _select_nearest_turn_le(sorted_turns, max(0, t_cur - int(delta_window)), t_cur)
    cur_rows = by_turn[t_cur]
    prev_rows = by_turn[t_prev]

    alive_cur = np.array(
        [(p in cur_rows and cur_rows[p]["alive"] > 0.5) for p in plist],
        dtype=bool,
    )
    alive_prev = np.array(
        [(p in prev_rows and prev_rows[p]["alive"] > 0.5) for p in plist],
        dtype=bool,
    )

    def _vec(rows_at_t: Mapping[int, Mapping[str, float]], key: str, default: float = 0.0) -> np.ndarray:
        return np.array(
            [rows_at_t[p].get(key, default) if p in rows_at_t else default for p in plist],
            dtype=np.float32,
        )

    feats = np.zeros((n, D_F), dtype=np.float32)
    feats[:, FEATURE_INDEX["alive"]] = alive_cur.astype(np.float32)

    # 1. Core relative shares, ranks, and 30-turn share deltas (45 features)
    for m in SHARE_METRICS:
        v_cur = _vec(cur_rows, m, 0.0)
        v_prev = _vec(prev_rows, m, 0.0)
        sh_cur = _centered_alive_shares(v_cur, alive_cur)
        sh_prev = _centered_alive_shares(v_prev, alive_prev)
        rk_cur = _alive_ranks(v_cur, alive_cur)
        d_sh = np.clip(sh_cur - sh_prev, -2.5, 2.5)
        d_sh = np.where(alive_cur, d_sh, 0.0)

        feats[:, FEATURE_INDEX[f"share_{m}"]] = sh_cur
        feats[:, FEATURE_INDEX[f"rank_{m}"]] = rk_cur
        feats[:, FEATURE_INDEX[f"d30_share_{m}"]] = d_sh

    # 2. 30-turn positive growth-share features (10 features)
    for m in GROWTH_METRICS:
        v_cur = _vec(cur_rows, m, 0.0)
        v_prev = _vec(prev_rows, m, 0.0)
        gain = np.maximum(v_cur - v_prev, 0.0)
        feats[:, FEATURE_INDEX[f"d30_gain_share_{m}"]] = _centered_alive_shares(gain, alive_cur)

    # 3. Structural & efficiency ratios (8 features)
    cities_cur = _vec(cur_rows, "cities", 0.0)
    pop_cur = _vec(cur_rows, "population", 0.0)
    sci_cur = _vec(cur_rows, "science", 0.0)
    prod_cur = _vec(cur_rows, "production", 0.0)
    mil_u_cur = _vec(cur_rows, "military_units", 0.0)
    sup_cur = _vec(cur_rows, "soft_supply_cap", 0.0)
    wrk_cur = _vec(cur_rows, "workers", 0.0)
    imp_cur = _vec(cur_rows, "improved_plots", 0.0)

    safe_cities = np.maximum(cities_cur, 1.0)
    safe_pop = np.maximum(pop_cur, 1.0)
    pop_per_city = np.where(alive_cur & (cities_cur > 0.0), pop_cur / safe_cities, 0.0)
    sci_per_city = np.where(alive_cur & (cities_cur > 0.0), sci_cur / safe_cities, 0.0)
    prod_per_city = np.where(alive_cur & (cities_cur > 0.0), prod_cur / safe_cities, 0.0)

    feats[:, FEATURE_INDEX["tall_pop_per_city_share"]] = _centered_alive_shares(pop_per_city, alive_cur)
    feats[:, FEATURE_INDEX["tall_pop_per_city_rank"]] = _alive_ranks(pop_per_city, alive_cur)
    feats[:, FEATURE_INDEX["sci_per_city_share"]] = _centered_alive_shares(sci_per_city, alive_cur)
    feats[:, FEATURE_INDEX["prod_per_city_share"]] = _centered_alive_shares(prod_per_city, alive_cur)

    has_sup = alive_cur & (sup_cur > 0.0)
    sup_ratio = np.where(has_sup, mil_u_cur / np.maximum(sup_cur, 1.0), 0.0)
    feats[:, FEATURE_INDEX["supply_cap_util"]] = np.where(has_sup, np.tanh(sup_ratio), 0.0)
    feats[:, FEATURE_INDEX["over_supply_flag"]] = np.where(has_sup & (mil_u_cur > sup_cur), 1.0, 0.0)
    feats[:, FEATURE_INDEX["workers_per_city"]] = np.where(
        alive_cur, np.tanh((wrk_cur / safe_cities) / 2.0), 0.0
    )
    feats[:, FEATURE_INDEX["improved_per_pop"]] = np.where(
        alive_cur, np.tanh(imp_cur / safe_pop), 0.0
    )

    # 4. Solvency & fiscal features (8 features)
    hap_cur = _vec(cur_rows, "happiness", 0.0)
    hap_prev = _vec(prev_rows, "happiness", 0.0)
    gold_raw_cur = _vec(cur_rows, "gold_raw", 0.0)
    gpt_raw_cur = _vec(cur_rows, "gpt_raw", 0.0)

    feats[:, FEATURE_INDEX["happiness_tanh"]] = np.where(alive_cur, np.tanh(hap_cur / 15.0), 0.0)
    feats[:, FEATURE_INDEX["happiness_rank"]] = _alive_ranks(hap_cur, alive_cur)
    feats[:, FEATURE_INDEX["d30_happiness_tanh"]] = np.where(
        alive_cur, np.tanh((hap_cur - hap_prev) / 10.0), 0.0
    )
    feats[:, FEATURE_INDEX["unhappy_flag"]] = np.where(alive_cur & (hap_cur < 0.0), 1.0, 0.0)
    feats[:, FEATURE_INDEX["severe_unhappy_flag"]] = np.where(alive_cur & (hap_cur <= -10.0), 1.0, 0.0)
    feats[:, FEATURE_INDEX["bankrupt_flag"]] = np.where(
        alive_cur & (gold_raw_cur <= 0.0) & (gpt_raw_cur < 0.0), 1.0, 0.0
    )
    feats[:, FEATURE_INDEX["neg_gpt_flag"]] = np.where(alive_cur & (gpt_raw_cur < 0.0), 1.0, 0.0)
    feats[:, FEATURE_INDEX["gpt_tanh"]] = np.where(alive_cur, np.tanh(gpt_raw_cur / 50.0), 0.0)

    # 5. Wars & Events (12 features, strictly <= t_cur)
    w_rows = _coerce_rows(wars_rows)
    e_rows = _coerce_rows(events_rows)

    active_wars_at_t = np.zeros(n, dtype=np.float32)
    active_major_wars_at_t = np.zeros(n, dtype=np.float32)
    recent_war_turns = np.zeros(n, dtype=np.float32)
    ws_cur_sum = np.zeros(n, dtype=np.float64)
    ws_cur_cnt = np.zeros(n, dtype=np.int32)
    ws_prev_sum = np.zeros(n, dtype=np.float64)
    ws_prev_cnt = np.zeros(n, dtype=np.int32)
    wvl_lost_total = np.zeros(n, dtype=np.float64)
    wvl_inflicted_total = np.zeros(n, dtype=np.float64)
    wvl_lost_recent = np.zeros(n, dtype=np.float64)
    wvl_inflicted_recent = np.zeros(n, dtype=np.float64)

    if w_rows:
        # Sort war rows by turn to accurately track war episodes & counter resets
        parsed_wars: List[Tuple[int, int, int, float, float, float, float]] = []
        for row in w_rows:
            t = _safe_int(row, "turn", -1)
            if t < 0 or t > t_cur:
                continue
            pa = _safe_int(row, "a", -1)
            pb = _safe_int(row, "b", -1)
            ws_a = _safe_float(row, "a_warscore", 0.0)
            ws_b = _safe_float(row, "b_warscore", 0.0)
            wvl_a = max(_safe_float(row, "a_warvalue_lost", 0.0), 0.0)
            wvl_b = max(_safe_float(row, "b_warvalue_lost", 0.0), 0.0)
            parsed_wars.append((t, pa, pb, ws_a, ws_b, wvl_a, wvl_b))

        parsed_wars.sort(key=lambda item: item[0])

        # Track per-pair cumulative warvalue_lost without turn-by-turn double counting
        pair_state: Dict[Tuple[int, int], Tuple[int, float, float]] = {}
        recent_turn_seen: Dict[int, set] = {i: set() for i in range(n)}
        # Use nearest logged war turn <= t_cur (and nearest <= t_prev) instead of requiring exact t == t_cur
        war_turns_sorted = sorted({item[0] for item in parsed_wars})
        cur_war_le = [wt for wt in war_turns_sorted if wt <= t_cur]
        t_war_cur = cur_war_le[-1] if cur_war_le else -1
        prev_war_le = [wt for wt in war_turns_sorted if wt <= t_prev]
        t_war_prev = prev_war_le[-1] if prev_war_le else -1

        for t, pa, pb, ws_a, ws_b, wvl_a, wvl_b in parsed_wars:
            ia = p_to_idx.get(pa)
            ib = p_to_idx.get(pb)
            is_major_war = (ia is not None) and (ib is not None)

            if t_war_cur >= 0 and t == t_war_cur:
                if ia is not None:
                    active_wars_at_t[ia] += 1.0
                    ws_cur_sum[ia] += ws_a
                    ws_cur_cnt[ia] += 1
                    if is_major_war:
                        active_major_wars_at_t[ia] += 1.0
                if ib is not None:
                    active_wars_at_t[ib] += 1.0
                    ws_cur_sum[ib] += ws_b
                    ws_cur_cnt[ib] += 1
                    if is_major_war:
                        active_major_wars_at_t[ib] += 1.0

            if t_war_prev >= 0 and t == t_war_prev:
                if ia is not None:
                    ws_prev_sum[ia] += ws_a
                    ws_prev_cnt[ia] += 1
                if ib is not None:
                    ws_prev_sum[ib] += ws_b
                    ws_prev_cnt[ib] += 1

            if t > t_prev:
                if ia is not None:
                    recent_turn_seen[ia].add(t)
                if ib is not None:
                    recent_turn_seen[ib].add(t)

            # Canonicalize pair for cumulative delta tracking
            if pa <= pb:
                key = (pa, pb)
                cur_la, cur_lb = wvl_a, wvl_b
                idx_lo, idx_hi = ia, ib
            else:
                key = (pb, pa)
                cur_la, cur_lb = wvl_b, wvl_a
                idx_lo, idx_hi = ib, ia

            prev_st = pair_state.get(key)
            if prev_st is None or (t - prev_st[0] > 2) or (cur_la < prev_st[1]) or (cur_lb < prev_st[2]):
                d_lo = cur_la
                d_hi = cur_lb
            else:
                d_lo = max(cur_la - prev_st[1], 0.0)
                d_hi = max(cur_lb - prev_st[2], 0.0)
            pair_state[key] = (t, cur_la, cur_lb)

            if idx_lo is not None:
                wvl_lost_total[idx_lo] += d_lo
                wvl_inflicted_total[idx_lo] += d_hi
                if t > t_prev:
                    wvl_lost_recent[idx_lo] += d_lo
                    wvl_inflicted_recent[idx_lo] += d_hi
            if idx_hi is not None:
                wvl_lost_total[idx_hi] += d_hi
                wvl_inflicted_total[idx_hi] += d_lo
                if t > t_prev:
                    wvl_lost_recent[idx_hi] += d_hi
                    wvl_inflicted_recent[idx_hi] += d_lo

        for i in range(n):
            recent_war_turns[i] = float(len(recent_turn_seen[i]))
    else:
        # Fallback to summary.csv `wars` column if wars.csv not provided
        active_wars_at_t = _vec(cur_rows, "wars", 0.0)
        active_major_wars_at_t = active_wars_at_t.copy()

    ws_cur = np.where(ws_cur_cnt > 0, ws_cur_sum / np.maximum(ws_cur_cnt, 1), 0.0)
    ws_prev = np.where(ws_prev_cnt > 0, ws_prev_sum / np.maximum(ws_prev_cnt, 1), 0.0)

    cap_total = np.zeros(n, dtype=np.float32)
    loss_total = np.zeros(n, dtype=np.float32)
    cap_recent = np.zeros(n, dtype=np.float32)
    loss_recent = np.zeros(n, dtype=np.float32)

    for row in e_rows:
        t = _safe_int(row, "turn", -1)
        if t < 0 or t > t_cur:
            continue
        etype = str(row.get("type") or "").strip().lower()
        if etype == "capture":
            pa = _safe_int(row, "a", -1)
            pb = _safe_int(row, "b", -1)
            ia = p_to_idx.get(pa)
            ib = p_to_idx.get(pb)
            if ia is not None:
                cap_total[ia] += 1.0
                if t > t_prev:
                    cap_recent[ia] += 1.0
            if ib is not None:
                loss_total[ib] += 1.0
                if t > t_prev:
                    loss_recent[ib] += 1.0

    feats[:, FEATURE_INDEX["active_wars_tanh"]] = np.where(alive_cur, np.tanh(active_wars_at_t / 3.0), 0.0)
    feats[:, FEATURE_INDEX["active_major_wars_tanh"]] = np.where(
        alive_cur, np.tanh(active_major_wars_at_t / 3.0), 0.0
    )
    feats[:, FEATURE_INDEX["recent_war_turns_tanh"]] = np.where(
        alive_cur, np.tanh(recent_war_turns / max(float(delta_window), 1.0)), 0.0
    )
    feats[:, FEATURE_INDEX["warscore_tanh"]] = np.where(alive_cur, np.tanh(ws_cur / 50.0), 0.0)
    feats[:, FEATURE_INDEX["d30_warscore_tanh"]] = np.where(
        alive_cur, np.tanh((ws_cur - ws_prev) / 50.0), 0.0
    )
    feats[:, FEATURE_INDEX["warvalue_lost_share"]] = _centered_alive_shares(
        wvl_lost_total.astype(np.float32), alive_cur
    )
    feats[:, FEATURE_INDEX["warvalue_net_tanh"]] = np.where(
        alive_cur, np.tanh((wvl_inflicted_total - wvl_lost_total) / 500.0), 0.0
    )
    feats[:, FEATURE_INDEX["d30_warvalue_net_tanh"]] = np.where(
        alive_cur, np.tanh((wvl_inflicted_recent - wvl_lost_recent) / 250.0), 0.0
    )
    feats[:, FEATURE_INDEX["cities_captured_tanh"]] = np.where(alive_cur, np.tanh(cap_total / 4.0), 0.0)
    feats[:, FEATURE_INDEX["cities_lost_tanh"]] = np.where(alive_cur, np.tanh(loss_total / 4.0), 0.0)
    feats[:, FEATURE_INDEX["d30_cities_captured_tanh"]] = np.where(
        alive_cur, np.tanh(cap_recent / 3.0), 0.0
    )
    feats[:, FEATURE_INDEX["d30_cities_lost_tanh"]] = np.where(
        alive_cur, np.tanh(loss_recent / 3.0), 0.0
    )

    # Guarantee dead civs are cleanly zeroed (except rank features already -1.0 -> zeroed for cleanliness)
    feats[~alive_cur, :] = 0.0
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return feats


# ---------------------------------------------------------------------------
# Sample Dataclass & Evaluation Metrics (Pure NumPy)
# ---------------------------------------------------------------------------
@dataclass
class AdjudicatorSample:
    """Single training/validation game sample pairing `s_T200` features with true T380 winner."""

    features: np.ndarray  # [N_civs, D_F] float32
    winner_idx: int  # index in 0..N_civs-1
    alive_mask: Optional[np.ndarray] = None  # [N_civs] bool (default: features[:, 0] > 0.5)
    vts_scores: Optional[np.ndarray] = None  # [N_civs] float32 baseline VTS at target_turn
    game_id: str = ""

    def resolved_alive_mask(self) -> np.ndarray:
        if self.alive_mask is not None:
            return np.asarray(self.alive_mask, dtype=bool).reshape(-1)
        return (np.asarray(self.features, dtype=np.float32)[:, FEATURE_INDEX["alive"]] > 0.5)

    def resolved_vts_scores(self) -> np.ndarray:
        if self.vts_scores is not None:
            return np.asarray(self.vts_scores, dtype=np.float32).reshape(-1)
        return compute_vts_from_features(self.features)


def build_adjudicator_sample(
    summary_rows: CsvOrRows,
    winner_player: int,
    wars_rows: Optional[CsvOrRows] = None,
    events_rows: Optional[CsvOrRows] = None,
    target_turn: int = 200,
    delta_window: int = 30,
    players: Optional[Sequence[int]] = None,
    game_id: str = "",
) -> AdjudicatorSample:
    """Convenience builder extracting features + exact VTS baseline + winner index from CSVs."""
    _, _, parsed_players, _ = _parse_summary_by_turn(summary_rows)
    plist = list(players) if players is not None else parsed_players
    if winner_player not in plist:
        raise ValueError(f"winner_player={winner_player} not in players={plist}")
    feats = extract_adjudicator_features(
        summary_rows=summary_rows,
        wars_rows=wars_rows,
        events_rows=events_rows,
        target_turn=target_turn,
        delta_window=delta_window,
        players=plist,
    )
    vts = compute_vts_baseline_scores(summary_rows, target_turn=target_turn, players=plist)
    alive_mask = feats[:, FEATURE_INDEX["alive"]] > 0.5
    return AdjudicatorSample(
        features=feats,
        winner_idx=plist.index(winner_player),
        alive_mask=alive_mask,
        vts_scores=vts,
        game_id=game_id,
    )


@dataclass
class AdjudicatorMetrics:
    """Held-out evaluation metrics for a single adjudicator candidate."""

    brier: float
    auc: float
    nll: float
    top1_acc: float
    temperature: float
    num_games: int


def _masked_softmax_np(logits: np.ndarray, alive_mask: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable masked softmax along axis=-1; dead civs receive exact 0.0."""
    logits_f = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-4)
    mask = np.asarray(alive_mask, dtype=bool)
    masked = np.where(mask, logits_f, -1e30)
    max_v = np.max(masked, axis=-1, keepdims=True)
    exps = np.where(mask, np.exp(np.clip(masked - max_v, -80.0, 0.0)), 0.0)
    denom = np.sum(exps, axis=-1, keepdims=True)
    probs = np.where(denom > 0.0, exps / np.maximum(denom, 1e-30), 0.0)
    # Enforce exact 0.0 for dead civs
    probs = np.where(mask, probs, 0.0)
    return probs.astype(np.float32)


def compute_roc_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based ROC-AUC (Mann-Whitney U with tie averaging), pure NumPy."""
    y = np.asarray(y_true, dtype=np.int32).reshape(-1)
    s = np.asarray(y_score, dtype=np.float64).reshape(-1)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    n = s_sorted.size
    ranks = np.empty(n, dtype=np.float64)
    pos = 0
    while pos < n:
        end = pos + 1
        while end < n and s_sorted[end] == s_sorted[pos]:
            end += 1
        avg_rank = 0.5 * (pos + 1 + end)  # 1-indexed average rank
        ranks[pos:end] = avg_rank
        pos = end

    sum_pos_ranks = float(np.sum(ranks[y_sorted == 1]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(max(0.0, min(1.0, auc)))


def evaluate_win_probs_np(
    probs: np.ndarray,
    winners: np.ndarray,
    alive_masks: np.ndarray,
    temperature: float = 1.0,
) -> AdjudicatorMetrics:
    """Compute multi-class Brier score, alive-civ ROC-AUC, NLL, and Top-1 accuracy."""
    p = np.asarray(probs, dtype=np.float64)
    w = np.asarray(winners, dtype=np.int64).reshape(-1)
    m = np.asarray(alive_masks, dtype=bool)
    n_games, n_civs = p.shape

    targets = np.zeros((n_games, n_civs), dtype=np.float64)
    targets[np.arange(n_games), w] = 1.0

    # Standard multi-class Brier score: mean_g sum_i (p_{g,i} - y_{g,i})^2
    brier = float(np.mean(np.sum((p - targets) ** 2, axis=-1)))

    # Negative log-likelihood
    p_win = np.clip(p[np.arange(n_games), w], 1e-7, 1.0)
    nll = float(-np.mean(np.log(p_win)))

    # Top-1 accuracy
    pred_winner = np.argmax(np.where(m, p, -1.0), axis=-1)
    top1 = float(np.mean(pred_winner == w))

    # ROC-AUC across all alive civs (dead civs excluded so p_dead==0 doesn't inflate AUC)
    y_alive = targets[m].astype(np.int32)
    s_alive = p[m]
    auc = compute_roc_auc_np(y_alive, s_alive)

    return AdjudicatorMetrics(
        brier=brier,
        auc=auc,
        nll=nll,
        top1_acc=top1,
        temperature=float(temperature),
        num_games=n_games,
    )


def fit_temperature_np(
    logits: np.ndarray,
    winners: np.ndarray,
    alive_masks: np.ndarray,
    t_min: float = 0.1,
    t_max: float = 10.0,
) -> float:
    """Fit post-hoc scalar temperature minimizing validation 6-civ NLL (pure NumPy, 1D convex in 1/T)."""
    z = np.asarray(logits, dtype=np.float64)
    w = np.asarray(winners, dtype=np.int64).reshape(-1)
    m = np.asarray(alive_masks, dtype=bool)
    n_games = z.shape[0]
    if n_games == 0:
        return 1.0

    def _nll(inv_t: float) -> float:
        scaled = np.where(m, z * inv_t, -1e30)
        mx = np.max(scaled, axis=-1, keepdims=True)
        lse = mx[:, 0] + np.log(np.sum(np.where(m, np.exp(np.clip(scaled - mx, -80.0, 0.0)), 0.0), axis=-1) + 1e-30)
        win_z = scaled[np.arange(n_games), w]
        return float(np.mean(lse - win_z))

    # Coarse log-grid followed by golden-section search in inv_t = 1/T
    inv_lo = 1.0 / t_max
    inv_hi = 1.0 / t_min
    grid = np.geomspace(inv_lo, inv_hi, 65)
    vals = [_nll(float(g)) for g in grid]
    best_idx = int(np.argmin(vals))
    lo = float(grid[max(0, best_idx - 1)])
    hi = float(grid[min(len(grid) - 1, best_idx + 1)])

    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - gr * (hi - lo)
    d = lo + gr * (hi - lo)
    fc, fd = _nll(c), _nll(d)
    for _ in range(32):
        if fc < fd:
            hi = d
            d = c
            fd = fc
            c = hi - gr * (hi - lo)
            fc = _nll(c)
        else:
            lo = c
            c = d
            fc = fd
            d = lo + gr * (hi - lo)
            fd = _nll(d)
    best_inv_t = 0.5 * (lo + hi)
    return float(max(t_min, min(t_max, 1.0 / max(best_inv_t, 1e-6))))


# ---------------------------------------------------------------------------
# Pure-NumPy Inference & Reward Scaling
# ---------------------------------------------------------------------------
def _layernorm_np(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    xc = x - mean
    var = (xc * xc).mean(axis=-1, keepdims=True)
    xc *= weight / np.sqrt(var + np.float32(eps))
    xc += bias
    return xc


def _silu_np(x: np.ndarray) -> np.ndarray:
    y = np.clip(x, np.float32(-80.0), np.float32(80.0))
    np.negative(y, out=y)
    np.exp(y, out=y)
    y += np.float32(1.0)
    np.divide(x, y, out=y)
    return y


@dataclass
class AdjudicatorWeightsNP:
    """Pure-NumPy portable container for DeepSets or Ridge adjudicator weights."""

    model_type: str  # "deepsets" or "ridge"
    d_in: int
    hidden_dim: int
    psi_dim: int
    temperature: float
    feature_mean: np.ndarray  # [D_F] float32
    feature_std: np.ndarray  # [D_F] float32
    feature_names: Tuple[str, ...]
    weights: Dict[str, np.ndarray]
    promoted: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)
    _cache: Dict[str, Any] = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._build_fast_cache()

    def _build_fast_cache(self) -> None:
        mean = np.ascontiguousarray(self.feature_mean, dtype=np.float32)
        inv_std = np.ascontiguousarray(
            1.0 / np.maximum(np.asarray(self.feature_std, dtype=np.float32), 1e-3),
            dtype=np.float32,
        )
        cache: Dict[str, Any] = {
            "mean": mean,
            "inv_std": inv_std,
            "inv_temp": np.float32(1.0 / max(float(self.temperature), 1e-4)),
        }
        w = self.weights
        if self.model_type == "deepsets":
            h = int(self.hidden_dim)
            phi_fc1_t = np.ascontiguousarray(w["phi_fc1_w"].T, dtype=np.float32)
            phi_fc1_b = np.ascontiguousarray(w["phi_fc1_b"], dtype=np.float32)
            # Fuse input standardization into phi_fc1 for zero-allocation alive-row hot path
            phi_fc1_fused_t = np.ascontiguousarray(inv_std[:, None] * phi_fc1_t, dtype=np.float32)
            phi_fc1_fused_b = np.ascontiguousarray(
                phi_fc1_b - (mean * inv_std) @ phi_fc1_t,
                dtype=np.float32,
            )
            psi_fc1_t = np.ascontiguousarray(w["psi_fc1_w"].T, dtype=np.float32)  # [3H, P]
            cache.update({
                "phi_fc1_t": phi_fc1_t,
                "phi_fc1_b": phi_fc1_b,
                "phi_fc1_fused_t": phi_fc1_fused_t,
                "phi_fc1_fused_b": phi_fc1_fused_b,
                "phi_ln1_w": np.ascontiguousarray(w["phi_ln1_w"], dtype=np.float32),
                "phi_ln1_b": np.ascontiguousarray(w["phi_ln1_b"], dtype=np.float32),
                "phi_fc2_t": np.ascontiguousarray(w["phi_fc2_w"].T, dtype=np.float32),
                "phi_fc2_b": np.ascontiguousarray(w["phi_fc2_b"], dtype=np.float32),
                "phi_ln2_w": np.ascontiguousarray(w["phi_ln2_w"], dtype=np.float32),
                "phi_ln2_b": np.ascontiguousarray(w["phi_ln2_b"], dtype=np.float32),
                "psi_w_self": np.ascontiguousarray(psi_fc1_t[:h, :], dtype=np.float32),
                "psi_w_mean": np.ascontiguousarray(psi_fc1_t[h : 2 * h, :], dtype=np.float32),
                "psi_w_max": np.ascontiguousarray(psi_fc1_t[2 * h : 3 * h, :], dtype=np.float32),
                "psi_fc1_b": np.ascontiguousarray(w["psi_fc1_b"], dtype=np.float32),
                "psi_ln1_w": np.ascontiguousarray(w["psi_ln1_w"], dtype=np.float32),
                "psi_ln1_b": np.ascontiguousarray(w["psi_ln1_b"], dtype=np.float32),
                "psi_fc2_vec": np.ascontiguousarray(w["psi_fc2_w"][0], dtype=np.float32),
                "psi_fc2_b0": np.float32(w["psi_fc2_b"][0]),
            })
        elif self.model_type == "ridge":
            rw = np.ascontiguousarray(w["w"], dtype=np.float32)
            rb = np.float32(w["b"])
            cache["w"] = rw
            cache["b"] = rb
            cache["w_fused"] = np.ascontiguousarray(inv_std * rw, dtype=np.float32)
            cache["b_fused"] = np.float32(rb - float(np.dot(mean * inv_std, rw)))
        self._cache = cache

    def param_count(self) -> int:
        return int(sum(int(arr.size) for arr in self.weights.values()))


def _standardize_features_np(
    features: np.ndarray,
    alive_mask: np.ndarray,
    feature_mean: np.ndarray,
    feature_std: np.ndarray,
) -> np.ndarray:
    x = np.asarray(features, dtype=np.float32)
    x_norm = (x - feature_mean) / np.maximum(feature_std, 1e-3)
    x_norm = np.where(alive_mask[..., None], x_norm, 0.0)
    return x_norm.astype(np.float32)


def predict_logits_np(
    weights_np: AdjudicatorWeightsNP,
    features: np.ndarray,
    alive_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute raw per-civ logits in pure NumPy (supports `[N, D_F]` or `[B, N, D_F]`)."""
    feats = np.asarray(features, dtype=np.float32)
    c = weights_np._cache

    # Ultra-fast 2D single-game hot path `[N, D_F]` (runs only alive rows, fused standardization)
    if feats.ndim == 2:
        if feats.shape[1] != weights_np.d_in:
            raise ValueError(f"Expected features shape [N, {weights_np.d_in}], got {feats.shape}")
        mask = (feats[:, 0] > 0.5) if alive_mask is None else np.asarray(alive_mask, dtype=bool)
        all_alive = bool(mask.all())
        if not all_alive and not bool(mask.any()):
            return np.full(feats.shape[0], -np.inf, dtype=np.float32)

        x_alive = feats if all_alive else feats[mask]
        if weights_np.model_type == "ridge":
            alive_logits = x_alive @ c["w_fused"] + c["b_fused"]
        elif weights_np.model_type == "deepsets":
            h = _silu_np(_layernorm_np(x_alive @ c["phi_fc1_fused_t"] + c["phi_fc1_fused_b"], c["phi_ln1_w"], c["phi_ln1_b"]))
            h = _silu_np(_layernorm_np(h @ c["phi_fc2_t"] + c["phi_fc2_b"], c["phi_ln2_w"], c["phi_ln2_b"]))
            pool_mean = h.mean(axis=0)
            pool_max = h.max(axis=0)
            pool_bias = pool_mean @ c["psi_w_mean"] + pool_max @ c["psi_w_max"] + c["psi_fc1_b"]
            u = _silu_np(_layernorm_np(h @ c["psi_w_self"] + pool_bias, c["psi_ln1_w"], c["psi_ln1_b"]))
            alive_logits = u @ c["psi_fc2_vec"] + c["psi_fc2_b0"]
        else:
            raise ValueError(f"Unsupported model_type={weights_np.model_type!r}")

        if all_alive:
            return alive_logits.astype(np.float32, copy=False)
        out = np.full(feats.shape[0], -np.inf, dtype=np.float32)
        out[mask] = alive_logits
        return out

    # Batched 3D path `[B, N, D_F]`
    if feats.ndim != 3 or feats.shape[-1] != weights_np.d_in:
        raise ValueError(f"Expected features shape [..., N, {weights_np.d_in}], got {feats.shape}")

    mask = (feats[..., 0] > 0.5) if alive_mask is None else np.asarray(alive_mask, dtype=bool)
    x = (feats - c["mean"]) * c["inv_std"]
    x = np.where(mask[..., None], x, np.float32(0.0))

    if weights_np.model_type == "ridge":
        logits = x @ c["w"] + c["b"]
    elif weights_np.model_type == "deepsets":
        h = _silu_np(_layernorm_np(x @ c["phi_fc1_t"] + c["phi_fc1_b"], c["phi_ln1_w"], c["phi_ln1_b"]))
        h = _silu_np(_layernorm_np(h @ c["phi_fc2_t"] + c["phi_fc2_b"], c["phi_ln2_w"], c["phi_ln2_b"]))

        mask_f = mask.astype(np.float32)[..., None]
        alive_cnt = np.maximum(mask_f.sum(axis=1, keepdims=True), np.float32(1.0))
        pool_mean = (h * mask_f).sum(axis=1, keepdims=True) / alive_cnt

        any_alive = mask.any(axis=1, keepdims=True)[..., None]
        h_masked_max = np.where(mask[..., None], h, np.float32(-1e9))
        pool_max = np.where(any_alive, h_masked_max.max(axis=1, keepdims=True), np.float32(0.0))

        pool_bias = pool_mean @ c["psi_w_mean"] + pool_max @ c["psi_w_max"] + c["psi_fc1_b"]
        u = _silu_np(_layernorm_np(h @ c["psi_w_self"] + pool_bias, c["psi_ln1_w"], c["psi_ln1_b"]))
        logits = u @ c["psi_fc2_vec"] + c["psi_fc2_b0"]
    else:
        raise ValueError(f"Unsupported model_type={weights_np.model_type!r}")

    return np.where(mask, logits, -np.inf).astype(np.float32)


def predict_win_probs_np(
    weights_np: AdjudicatorWeightsNP,
    features: np.ndarray,
    alive_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Zero-Torch calibrated win-probability inference (`< 0.1 ms/game` on CPU)."""
    feats = np.asarray(features, dtype=np.float32)
    mask = (feats[..., 0] > 0.5) if alive_mask is None else np.asarray(alive_mask, dtype=bool)
    logits = predict_logits_np(weights_np, feats, alive_mask=mask)
    if logits.ndim == 1:
        if not np.any(mask):
            return np.zeros(logits.shape[0], dtype=np.float32)
        scaled = logits * weights_np._cache["inv_temp"]
        alive_vals = scaled[mask]
        mx = float(alive_vals.max())
        exps = np.exp(np.clip(alive_vals - mx, -80.0, 0.0))
        out = np.zeros(logits.shape[0], dtype=np.float32)
        out[mask] = (exps / float(exps.sum())).astype(np.float32)
        return out
    return _masked_softmax_np(logits, mask, temperature=weights_np.temperature)


def score_to_terminal_reward_np(
    win_probs: np.ndarray,
    alive_mask: Optional[np.ndarray] = None,
    low: float = -1.25,
    high: float = 1.35,
    is_asymmetric: bool = False,
    log_odds_temp: float = 4.5,
) -> np.ndarray:
    """Map per-civ win probabilities to terminal rewards strictly inside `[-1.25, +1.35]`.

    Modes:
      - Symmetric (`is_asymmetric=False`, default): matches `dataset.py::_center_and_bound`:
        zero-sum (`mean == 0.0`) across all seats, strictly inside `[low, high]`,
        strictly monotonic in `win_probs` among alive civs, dead < alive, permutation-equivariant.
      - Asymmetric hard games (`is_asymmetric=True`): uses temperature-softened log-odds
        relative to `1 / n_alive` mapped smoothly into `(-0.95, +1.20)` + `+0.15` leader bonus
        so struggling civs (`p in [0.0001, 0.01]`) retain crisp gradients, with dead civs at
        `-1.10` strictly below every alive finish.
    """
    p = np.asarray(win_probs, dtype=np.float64).reshape(-1)
    n = p.size
    if n == 0:
        return np.empty(0, dtype=np.float32)
    if n == 1:
        return np.zeros(1, dtype=np.float32)

    if alive_mask is None:
        alive = p > 0.0
        if not np.any(alive):
            alive = np.ones(n, dtype=bool)
    else:
        alive = np.asarray(alive_mask, dtype=bool).reshape(-1)

    n_alive = int(np.sum(alive))
    if n_alive == 0:
        return np.zeros(n, dtype=np.float32)

    # Renormalize alive probabilities defensively
    p_alive = np.where(alive, np.maximum(p, 0.0), 0.0)
    p_sum = float(p_alive.sum())
    if p_sum > 1e-12:
        p_alive = p_alive / p_sum
    else:
        p_alive = np.where(alive, 1.0 / float(n_alive), 0.0)

    uniform_alive = 1.0 / float(n_alive)

    if is_asymmetric:
        # Temperature-softened log-odds for asymmetric hard games: preserves crisp gradients
        # even for struggling civs with p in [0.0001, 0.01] while keeping dead < -0.95 < alive.
        out = np.full(n, max(float(low), -1.10), dtype=np.float64)
        if n_alive == 1:
            out[alive] = min(float(high), 1.20)
            return out.astype(np.float32)

        temp_s = max(float(log_odds_temp), 1e-3)
        u_clip = min(max(uniform_alive, 1e-6), 1.0 - 1e-6)
        logit_u = math.log(u_clip / (1.0 - u_clip))
        p_max_alive = float(np.max(p_alive[alive]))
        leaders = alive & (p_alive >= p_max_alive - 1e-9)
        has_unique_leader = (int(np.sum(leaders)) == 1) and (p_max_alive > uniform_alive + 1e-6)

        for i in range(n):
            if not alive[i]:
                continue
            p_clip = min(max(float(p_alive[i]), 1e-6), 1.0 - 1e-6)
            delta_lo = math.log(p_clip / (1.0 - p_clip)) - logit_u
            scaled = delta_lo / temp_s
            base = (1.20 * math.tanh(scaled)) if scaled >= 0.0 else (0.95 * math.tanh(scaled))
            l_bonus = 0.15 if (has_unique_leader and bool(leaders[i])) else 0.0
            out[i] = max(-0.95, min(float(high), base + l_bonus))
        return out.astype(np.float32)

    # Global rank across all seats: (alive_flag, win_prob) with tie averaging
    keys = [(1 if bool(alive[i]) else 0, float(p_alive[i]) if alive[i] else -1.0) for i in range(n)]
    order = sorted(range(n), key=lambda idx: keys[idx])
    r_rank = np.zeros(n, dtype=np.float64)
    pos = 0
    while pos < n:
        end = pos + 1
        while end < n and keys[order[end]] == keys[order[pos]]:
            end += 1
        avg_idx = 0.5 * (pos + end - 1)
        rk = 2.0 * (avg_idx / float(n - 1)) - 1.0
        for j in range(pos, end):
            r_rank[order[j]] = rk
        pos = end

    denom_rel = max(1.0 - uniform_alive, 1e-6)
    raw = np.empty(n, dtype=np.float64)
    for i in range(n):
        if not alive[i]:
            raw[i] = -1.0
        else:
            rel_p = (p_alive[i] - uniform_alive) / denom_rel
            raw[i] = 1.15 * rel_p + 0.35 * r_rank[i]

    # Exact dataset.py::_center_and_bound zero-sum centering & bounding
    centered = raw - float(np.mean(raw))
    max_pos = float(np.max(centered))
    min_neg = float(np.min(centered))
    scale = 1.0
    if max_pos > high:
        scale = min(scale, high / max_pos)
    if min_neg < low:
        scale = min(scale, (-low) / (-min_neg))
    if scale < 1.0:
        centered = centered * scale
    return centered.astype(np.float32)


# ---------------------------------------------------------------------------
# Serialization (.npz, Zero-Torch, No Pickle)
# ---------------------------------------------------------------------------
def save_adjudicator_npz(
    path: Union[str, Path],
    model_or_weights: Union[AdjudicatorWeightsNP, "AdjudicatorTrainResult", "TrueValueDeepSets", "TrueValueRidge"],
) -> Path:
    """Save adjudicator weights and calibration metadata to a compact `.npz` archive."""
    if isinstance(model_or_weights, AdjudicatorWeightsNP):
        w_np = model_or_weights
    elif hasattr(model_or_weights, "to_numpy_weights"):
        w_np = model_or_weights.to_numpy_weights()
    else:
        raise TypeError(f"Unsupported object for save_adjudicator_npz: {type(model_or_weights)!r}")

    if not math.isfinite(w_np.temperature) or w_np.temperature <= 0.0:
        raise ValueError(f"Invalid temperature={w_np.temperature}")

    payload: Dict[str, np.ndarray] = {
        "format_version": np.array([ADJUDICATOR_FORMAT_VERSION], dtype=np.int32),
        "model_type": np.array(w_np.model_type),
        "d_in": np.array([w_np.d_in], dtype=np.int32),
        "hidden_dim": np.array([w_np.hidden_dim], dtype=np.int32),
        "psi_dim": np.array([w_np.psi_dim], dtype=np.int32),
        "temperature": np.array([w_np.temperature], dtype=np.float32),
        "promoted": np.array([1 if w_np.promoted else 0], dtype=np.int32),
        "feature_mean": np.asarray(w_np.feature_mean, dtype=np.float32),
        "feature_std": np.asarray(w_np.feature_std, dtype=np.float32),
        "feature_names_json": np.array(json.dumps(list(w_np.feature_names))),
        "metadata_json": np.array(json.dumps(w_np.metadata, sort_keys=True)),
        "weight_keys_json": np.array(json.dumps(sorted(w_np.weights.keys()))),
    }

    for k, arr in w_np.weights.items():
        arr_f32 = np.asarray(arr, dtype=np.float32)
        if not np.all(np.isfinite(arr_f32)):
            raise ValueError(f"Non-finite weight detected in tensor {k!r}")
        payload[f"w__{k}"] = arr_f32

    if not np.all(np.isfinite(payload["feature_mean"])) or not np.all(np.isfinite(payload["feature_std"])):
        raise ValueError("Non-finite normalization statistics")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **payload)
    return out_path


def load_adjudicator_npz(path: Union[str, Path]) -> AdjudicatorWeightsNP:
    """Load adjudicator weights from `.npz` without PyTorch or pickle."""
    p = Path(path)
    with np.load(p, allow_pickle=False) as data:
        ver = int(data["format_version"][0])
        if ver != ADJUDICATOR_FORMAT_VERSION:
            raise ValueError(f"Unsupported adjudicator format_version={ver}")
        model_type = str(data["model_type"].item())
        d_in = int(data["d_in"][0])
        hidden_dim = int(data["hidden_dim"][0])
        psi_dim = int(data["psi_dim"][0])
        temperature = float(data["temperature"][0])
        promoted = bool(int(data["promoted"][0]) != 0)
        feature_mean = np.asarray(data["feature_mean"], dtype=np.float32)
        feature_std = np.asarray(data["feature_std"], dtype=np.float32)
        feature_names = tuple(json.loads(str(data["feature_names_json"].item())))
        metadata = json.loads(str(data["metadata_json"].item()))
        weight_keys = json.loads(str(data["weight_keys_json"].item()))

        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(f"Invalid temperature={temperature} in {p}")
        if feature_mean.shape != (d_in,) or feature_std.shape != (d_in,):
            raise ValueError(f"Normalization shape mismatch for d_in={d_in}")

        weights: Dict[str, np.ndarray] = {}
        for k in weight_keys:
            arr = np.asarray(data[f"w__{k}"], dtype=np.float32)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite weight tensor {k!r} in {p}")
            weights[k] = arr

    return AdjudicatorWeightsNP(
        model_type=model_type,
        d_in=d_in,
        hidden_dim=hidden_dim,
        psi_dim=psi_dim,
        temperature=temperature,
        feature_mean=feature_mean,
        feature_std=feature_std,
        feature_names=feature_names,
        weights=weights,
        promoted=promoted,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# L2 Multinomial Ridge Baseline (Pure NumPy — Strictly Convex)
# ---------------------------------------------------------------------------
class TrueValueRidge:
    """Permutation-equivariant L2-regularized multinomial logistic regression baseline."""

    def __init__(
        self,
        d_in: int = D_F,
        l2_reg: float = 2.0,
        feature_mean: Optional[np.ndarray] = None,
        feature_std: Optional[np.ndarray] = None,
        feature_names: Tuple[str, ...] = FEATURE_NAMES,
    ) -> None:
        self.d_in = int(d_in)
        self.l2_reg = float(l2_reg)
        self.w = np.zeros(self.d_in, dtype=np.float32)
        self.b = np.zeros((), dtype=np.float32)
        self.temperature = 1.0
        self.feature_mean = (
            np.asarray(feature_mean, dtype=np.float32)
            if feature_mean is not None
            else np.zeros(self.d_in, dtype=np.float32)
        )
        self.feature_std = (
            np.asarray(feature_std, dtype=np.float32)
            if feature_std is not None
            else np.ones(self.d_in, dtype=np.float32)
        )
        self.feature_names = tuple(feature_names)
        self.promoted = False
        self.metadata: Dict[str, Any] = {}

    def fit(
        self,
        x_norm: np.ndarray,
        winners: np.ndarray,
        alive_masks: np.ndarray,
        max_iter: int = 40,
        tol: float = 1e-6,
    ) -> "TrueValueRidge":
        """Fit exact L2 multinomial cross-entropy via damped Newton's method (globally optimal)."""
        X = np.asarray(x_norm, dtype=np.float64)  # [G, N, D]
        y = np.asarray(winners, dtype=np.int64).reshape(-1)
        m = np.asarray(alive_masks, dtype=bool)
        g, n, d = X.shape
        if g == 0:
            return self

        w = np.zeros(d, dtype=np.float64)
        reg = max(self.l2_reg, 1e-4)
        eye_d = np.eye(d, dtype=np.float64)
        y_onehot = np.zeros((g, n), dtype=np.float64)
        y_onehot[np.arange(g), y] = 1.0

        def _loss(wv: np.ndarray) -> float:
            logits = np.einsum("gnd,d->gn", X, wv)
            masked = np.where(m, logits, -1e30)
            mx = np.max(masked, axis=1, keepdims=True)
            lse = mx[:, 0] + np.log(
                np.sum(np.where(m, np.exp(np.clip(masked - mx, -80.0, 0.0)), 0.0), axis=1) + 1e-30
            )
            ce = float(np.mean(lse - masked[np.arange(g), y]))
            return ce + 0.5 * (reg / float(g)) * float(np.dot(wv, wv))

        cur_loss = _loss(w)
        for _ in range(max_iter):
            logits = np.einsum("gnd,d->gn", X, w)
            probs = _masked_softmax_np(logits, m, temperature=1.0).astype(np.float64)  # [G, N]
            diff = probs - y_onehot  # [G, N]
            grad = np.einsum("gn,gnd->d", diff, X) / float(g) + (reg / float(g)) * w

            # Exact Fisher/Hessian: H = (1/G) sum_g (sum_i p_gi x_gi x_gi^T - mu_g mu_g^T) + (reg/G) I
            mu = np.einsum("gn,gnd->gd", probs, X)  # [G, D]
            px = X * np.sqrt(np.maximum(probs, 0.0))[..., None]  # [G, N, D]
            px_flat = px.reshape(g * n, d)
            H = (px_flat.T @ px_flat - mu.T @ mu) / float(g) + (reg / float(g)) * eye_d

            try:
                step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(H + 1e-4 * eye_d, grad, rcond=None)[0]

            if float(np.linalg.norm(step)) < tol:
                break

            # Backtracking line search
            alpha = 1.0
            for _ls in range(12):
                cand = w - alpha * step
                cand_loss = _loss(cand)
                if cand_loss <= cur_loss + 1e-12:
                    w = cand
                    cur_loss = cand_loss
                    break
                alpha *= 0.5
            else:
                break

        self.w = w.astype(np.float32)
        self.b = np.zeros((), dtype=np.float32)
        return self

    def predict_logits(self, features: np.ndarray, alive_mask: Optional[np.ndarray] = None) -> np.ndarray:
        return predict_logits_np(self.to_numpy_weights(), features, alive_mask=alive_mask)

    def predict_probs(self, features: np.ndarray, alive_mask: Optional[np.ndarray] = None) -> np.ndarray:
        return predict_win_probs_np(self.to_numpy_weights(), features, alive_mask=alive_mask)

    def to_numpy_weights(self) -> AdjudicatorWeightsNP:
        return AdjudicatorWeightsNP(
            model_type="ridge",
            d_in=self.d_in,
            hidden_dim=0,
            psi_dim=0,
            temperature=float(self.temperature),
            feature_mean=self.feature_mean.copy(),
            feature_std=self.feature_std.copy(),
            feature_names=self.feature_names,
            weights={"w": self.w.copy(), "b": self.b.copy()},
            promoted=self.promoted,
            metadata=dict(self.metadata),
        )


# ---------------------------------------------------------------------------
# Permutation-Equivariant DeepSets Model (PyTorch, ~16K Params)
# ---------------------------------------------------------------------------
if _HAS_TORCH:

    class TrueValueDeepSets(nn.Module):
        """Permutation-equivariant DeepSets adjudicator (~16,129 params at D_F=84, H=64, P=32).

        Forward:
          `h_i = phi(x_i)`
          `pool = [mean_alive(h), max_alive(h)]`
          `logit_i = psi([h_i, pool])`  (dead civs masked to `-inf`)
        """

        def __init__(
            self,
            d_in: int = D_F,
            hidden_dim: int = DEFAULT_HIDDEN_DIM,
            psi_dim: int = DEFAULT_PSI_DIM,
            dropout: float = 0.10,
            feature_mean: Optional[np.ndarray] = None,
            feature_std: Optional[np.ndarray] = None,
            feature_names: Tuple[str, ...] = FEATURE_NAMES,
        ) -> None:
            super().__init__()
            self.d_in = int(d_in)
            self.hidden_dim = int(hidden_dim)
            self.psi_dim = int(psi_dim)
            self.feature_names = tuple(feature_names)
            self.temperature = 1.0
            self.promoted = False
            self.metadata: Dict[str, Any] = {}

            # phi: [D_F] -> [H] -> [H]
            self.phi_fc1 = nn.Linear(self.d_in, self.hidden_dim)
            self.phi_ln1 = nn.LayerNorm(self.hidden_dim, eps=1e-5)
            self.phi_fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
            self.phi_ln2 = nn.LayerNorm(self.hidden_dim, eps=1e-5)

            # psi: [3*H] -> [P] -> [1]
            self.psi_fc1 = nn.Linear(self.hidden_dim * 3, self.psi_dim)
            self.psi_ln1 = nn.LayerNorm(self.psi_dim, eps=1e-5)
            self.psi_fc2 = nn.Linear(self.psi_dim, 1)

            self.drop = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()

            f_mean = (
                np.asarray(feature_mean, dtype=np.float32)
                if feature_mean is not None
                else np.zeros(self.d_in, dtype=np.float32)
            )
            f_std = (
                np.asarray(feature_std, dtype=np.float32)
                if feature_std is not None
                else np.ones(self.d_in, dtype=np.float32)
            )
            self.register_buffer("feature_mean", torch.from_numpy(f_mean.copy()))
            self.register_buffer("feature_std", torch.from_numpy(f_std.copy()))

        def param_count(self) -> int:
            return int(sum(p.numel() for p in self.parameters()))

        def set_normalization(self, mean: np.ndarray, std: np.ndarray) -> None:
            with torch.no_grad():
                self.feature_mean.copy_(torch.as_tensor(mean, dtype=torch.float32, device=self.feature_mean.device))
                self.feature_std.copy_(torch.as_tensor(std, dtype=torch.float32, device=self.feature_std.device))

        def forward(
            self,
            features: "torch.Tensor",
            alive_mask: Optional["torch.Tensor"] = None,
            already_normalized: bool = False,
        ) -> "torch.Tensor":
            """Return per-civ logits `[B, N]` (or `[N]`) with dead civs masked to `-inf`."""
            squeeze = False
            x = features
            if x.ndim == 2:
                x = x.unsqueeze(0)
                squeeze = True

            if alive_mask is None:
                mask = x[..., FEATURE_INDEX["alive"]] > 0.5
            else:
                mask = alive_mask.to(dtype=torch.bool, device=x.device)
                if mask.ndim == 1:
                    mask = mask.unsqueeze(0)

            if not already_normalized:
                x = (x - self.feature_mean) / self.feature_std.clamp(min=1e-3)
            x = torch.where(mask.unsqueeze(-1), x, torch.zeros_like(x))

            # phi(x_i)
            h = F.silu(self.phi_ln1(self.phi_fc1(x)))
            h = self.drop(h)
            h = F.silu(self.phi_ln2(self.phi_fc2(h)))

            # Alive-only mean & max pool
            mask_f = mask.to(dtype=h.dtype).unsqueeze(-1)  # [B, N, 1]
            alive_cnt = mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            pool_mean = (h * mask_f).sum(dim=1, keepdim=True) / alive_cnt

            any_alive = mask.any(dim=1, keepdim=True).unsqueeze(-1)
            h_for_max = h.masked_fill(~mask.unsqueeze(-1), -1e9)
            pool_max = torch.where(any_alive, h_for_max.max(dim=1, keepdim=True).values, torch.zeros_like(pool_mean))

            n_civs = h.shape[1]
            psi_in = torch.cat(
                [h, pool_mean.expand(-1, n_civs, -1), pool_max.expand(-1, n_civs, -1)],
                dim=-1,
            )

            # psi([phi(x_i), pool]) -> logit_i
            u = F.silu(self.psi_ln1(self.psi_fc1(psi_in)))
            u = self.drop(u)
            logits = self.psi_fc2(u).squeeze(-1)  # [B, N]

            neg_inf = torch.tensor(float("-inf"), dtype=logits.dtype, device=logits.device)
            logits = torch.where(mask, logits, neg_inf)
            return logits.squeeze(0) if squeeze else logits

        @torch.no_grad()
        def predict_probs(
            self,
            features: "torch.Tensor",
            alive_mask: Optional["torch.Tensor"] = None,
        ) -> "torch.Tensor":
            """Return temperature-calibrated win probabilities with exact 0.0 for dead civs."""
            was_training = self.training
            self.eval()
            try:
                logits = self.forward(features, alive_mask=alive_mask, already_normalized=False)
                if alive_mask is None:
                    mask = features[..., FEATURE_INDEX["alive"]] > 0.5
                else:
                    mask = alive_mask.to(dtype=torch.bool, device=logits.device)
                scaled = logits / max(float(self.temperature), 1e-4)
                any_alive = mask.any(dim=-1, keepdim=True)
                safe_scaled = torch.where(any_alive, scaled, torch.zeros_like(scaled))
                probs = F.softmax(safe_scaled, dim=-1)
                probs = torch.where(mask, probs, torch.zeros_like(probs))
                return probs
            finally:
                self.train(was_training)

        def to_numpy_weights(self) -> AdjudicatorWeightsNP:
            """Export exact float32 weights for zero-torch NumPy inference."""
            def _np(t: "torch.Tensor") -> np.ndarray:
                return t.detach().cpu().numpy().astype(np.float32, copy=True)

            return AdjudicatorWeightsNP(
                model_type="deepsets",
                d_in=self.d_in,
                hidden_dim=self.hidden_dim,
                psi_dim=self.psi_dim,
                temperature=float(self.temperature),
                feature_mean=_np(self.feature_mean),
                feature_std=_np(self.feature_std),
                feature_names=self.feature_names,
                weights={
                    "phi_fc1_w": _np(self.phi_fc1.weight),
                    "phi_fc1_b": _np(self.phi_fc1.bias),
                    "phi_ln1_w": _np(self.phi_ln1.weight),
                    "phi_ln1_b": _np(self.phi_ln1.bias),
                    "phi_fc2_w": _np(self.phi_fc2.weight),
                    "phi_fc2_b": _np(self.phi_fc2.bias),
                    "phi_ln2_w": _np(self.phi_ln2.weight),
                    "phi_ln2_b": _np(self.phi_ln2.bias),
                    "psi_fc1_w": _np(self.psi_fc1.weight),
                    "psi_fc1_b": _np(self.psi_fc1.bias),
                    "psi_ln1_w": _np(self.psi_ln1.weight),
                    "psi_ln1_b": _np(self.psi_ln1.bias),
                    "psi_fc2_w": _np(self.psi_fc2.weight),
                    "psi_fc2_b": _np(self.psi_fc2.bias),
                },
                promoted=self.promoted,
                metadata=dict(self.metadata),
            )

else:

    class TrueValueDeepSets:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError("PyTorch is required to instantiate TrueValueDeepSets; use load_adjudicator_npz for zero-torch inference.")


# ---------------------------------------------------------------------------
# Training Pipeline & Strict Promotion Gate
# ---------------------------------------------------------------------------
@dataclass
class AdjudicatorTrainResult:
    """Output of `train_adjudicator` with both models, held-out metrics, and promotion verdict."""

    promoted: bool
    selected_model_type: str  # "deepsets" or "ridge"
    deepsets_model: Any  # TrueValueDeepSets
    ridge_model: TrueValueRidge
    deepsets_metrics: AdjudicatorMetrics
    ridge_metrics: AdjudicatorMetrics
    vts_metrics: AdjudicatorMetrics
    selected_metrics: AdjudicatorMetrics
    weights_np: AdjudicatorWeightsNP
    train_size: int
    val_size: int
    test_size: int = 0

    def to_numpy_weights(self) -> AdjudicatorWeightsNP:
        return self.weights_np


def _coerce_sample(item: Union[AdjudicatorSample, Mapping[str, Any]]) -> AdjudicatorSample:
    if isinstance(item, AdjudicatorSample):
        return item
    return AdjudicatorSample(
        features=np.asarray(item["features"], dtype=np.float32),
        winner_idx=int(item["winner_idx"]),
        alive_mask=item.get("alive_mask"),
        vts_scores=item.get("vts_scores"),
        game_id=str(item.get("game_id", "")),
    )


def _compute_feature_stats(x_train: np.ndarray, mask_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute feature mean/std strictly on alive civ rows in the training split."""
    d = x_train.shape[-1]
    alive_rows = x_train[mask_train]
    if alive_rows.shape[0] < 2:
        mean = np.zeros(d, dtype=np.float32)
        std = np.ones(d, dtype=np.float32)
    else:
        mean = np.mean(alive_rows, axis=0).astype(np.float32)
        std = np.std(alive_rows, axis=0).astype(np.float32)
        std = np.where(std < 1e-3, 1.0, std).astype(np.float32)
    # Keep `alive` flag unstandardized at index 0
    mean[FEATURE_INDEX["alive"]] = 0.0
    std[FEATURE_INDEX["alive"]] = 1.0
    return mean, std


def train_adjudicator(
    samples: Sequence[Union[AdjudicatorSample, Mapping[str, Any]]],
    val_frac: float = 0.15,
    *,
    test_frac: float = 0.15,
    hidden_dim: int = DEFAULT_HIDDEN_DIM,
    psi_dim: int = DEFAULT_PSI_DIM,
    epochs: int = 80,
    batch_size: int = 32,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    dropout: float = 0.10,
    ridge_l2_grid: Sequence[float] = (0.25, 1.0, 4.0, 16.0),
    exclude_features: Sequence[str] = (),
    seed: int = 42,
    device: Optional[str] = None,
) -> AdjudicatorTrainResult:
    """Train DeepSets + L2 Multinomial Ridge adjudicators and enforce the strict VTS promotion gate.

    Uses a strict 3-way disjoint `train / val_cal / test` split:
      - `train`: feature standardization stats + model fitting (Ridge & DeepSets).
      - `val_cal`: Ridge L2 grid selection, DeepSets early stopping, post-hoc temperature
        calibration (VTS, Ridge, DeepSets), and candidate selection (`deepsets` vs `ridge`).
      - `test`: untouched held-out split used exclusively for final reported metrics and the
        strict promotion gate (`Brier(V_true) < Brier(VTS)` and `AUC(V_true) > AUC(VTS)`).
    """
    if not _HAS_TORCH:
        raise ImportError("PyTorch is required for train_adjudicator()")

    parsed = [_coerce_sample(s) for s in samples]
    n_total = len(parsed)
    if n_total < 5:
        raise ValueError(f"Need at least 5 samples to train and validate adjudicator, got {n_total}")

    d_in = int(parsed[0].features.shape[-1])
    n_civs = int(parsed[0].features.shape[0])

    X_all = np.stack([np.asarray(s.features, dtype=np.float32) for s in parsed], axis=0)  # [G, N, D]
    M_all = np.stack([s.resolved_alive_mask() for s in parsed], axis=0)  # [G, N]
    Y_all = np.array([int(s.winner_idx) for s in parsed], dtype=np.int64)  # [G]
    VTS_all = np.stack([s.resolved_vts_scores() for s in parsed], axis=0)  # [G, N]

    excl_idx: List[int] = []
    if exclude_features:
        f_names = FEATURE_NAMES if d_in == D_F else tuple(f"f_{i}" for i in range(d_in))
        name_to_idx = {n: i for i, n in enumerate(f_names)}
        for ef in exclude_features:
            if isinstance(ef, int) and 0 <= ef < d_in:
                excl_idx.append(int(ef))
            elif str(ef) in name_to_idx:
                excl_idx.append(name_to_idx[str(ef)])
        excl_idx = sorted(set(excl_idx))
        if excl_idx:
            X_all[:, :, excl_idx] = 0.0

    # Sanity check winners are alive & in bounds
    for gi in range(n_total):
        wi = int(Y_all[gi])
        if not (0 <= wi < n_civs):
            raise ValueError(f"Sample {gi} has out-of-range winner_idx={wi} for n_civs={n_civs}")
        if not M_all[gi, wi]:
            # Ensure true winner is marked alive if CSV/sample omitted flag
            M_all[gi, wi] = True

    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n_total)
    n_test = max(1, min(n_total - 3, int(round(n_total * float(test_frac)))))
    n_val = max(1, min(n_total - n_test - 2, int(round(n_total * float(val_frac)))))
    test_idx = perm[:n_test]
    val_idx = perm[n_test : n_test + n_val]
    train_idx = perm[n_test + n_val :]

    X_tr, M_tr, Y_tr = X_all[train_idx], M_all[train_idx], Y_all[train_idx]
    X_va, M_va, Y_va, VTS_va = X_all[val_idx], M_all[val_idx], Y_all[val_idx], VTS_all[val_idx]
    X_te, M_te, Y_te, VTS_te = X_all[test_idx], M_all[test_idx], Y_all[test_idx], VTS_all[test_idx]

    f_mean, f_std = _compute_feature_stats(X_tr, M_tr)
    if excl_idx:
        f_mean[excl_idx] = 0.0
        f_std[excl_idx] = 1e9
    X_tr_norm = _standardize_features_np(X_tr, M_tr, f_mean, f_std)
    X_va_norm = _standardize_features_np(X_va, M_va, f_mean, f_std)
    X_te_norm = _standardize_features_np(X_te, M_te, f_mean, f_std)

    # 1. Baseline VTS: calibrate temperature on val_cal, evaluate strictly on untouched test split
    vts_logits_va = np.where(M_va, VTS_va.astype(np.float64), -np.inf)
    t_vts = fit_temperature_np(vts_logits_va, Y_va, M_va)
    vts_val_metrics = evaluate_win_probs_np(
        _masked_softmax_np(vts_logits_va, M_va, temperature=t_vts), Y_va, M_va, temperature=t_vts
    )
    vts_logits_te = np.where(M_te, VTS_te.astype(np.float64), -np.inf)
    vts_probs_te = _masked_softmax_np(vts_logits_te, M_te, temperature=t_vts)
    vts_metrics = evaluate_win_probs_np(vts_probs_te, Y_te, M_te, temperature=t_vts)

    # 2. L2 Multinomial Ridge baseline: select best L2 + temperature on val_cal, evaluate on test
    best_ridge: Optional[TrueValueRidge] = None
    best_ridge_val_metrics: Optional[AdjudicatorMetrics] = None
    for l2_val in ridge_l2_grid:
        rg = TrueValueRidge(
            d_in=d_in,
            l2_reg=float(l2_val),
            feature_mean=f_mean,
            feature_std=f_std,
            feature_names=FEATURE_NAMES if d_in == D_F else tuple(f"f_{i}" for i in range(d_in)),
        )
        rg.fit(X_tr_norm, Y_tr, M_tr)
        if excl_idx and rg.w is not None:
            rg.w[excl_idx] = 0.0
        rg_logits_va = rg.predict_logits(X_va, alive_mask=M_va)
        t_rg = fit_temperature_np(rg_logits_va, Y_va, M_va)
        rg.temperature = t_rg
        rg_probs_va = _masked_softmax_np(rg_logits_va, M_va, temperature=t_rg)
        rg_va_metrics = evaluate_win_probs_np(rg_probs_va, Y_va, M_va, temperature=t_rg)
        if best_ridge_val_metrics is None or rg_va_metrics.nll < best_ridge_val_metrics.nll:
            best_ridge = rg
            best_ridge_val_metrics = rg_va_metrics

    assert best_ridge is not None and best_ridge_val_metrics is not None
    rg_logits_te = best_ridge.predict_logits(X_te, alive_mask=M_te)
    rg_probs_te = _masked_softmax_np(rg_logits_te, M_te, temperature=best_ridge.temperature)
    best_ridge_metrics = evaluate_win_probs_np(rg_probs_te, Y_te, M_te, temperature=best_ridge.temperature)

    # 3. Permutation-Equivariant DeepSets (PyTorch): early-stop & calibrate on val_cal, evaluate on test
    torch.manual_seed(int(seed))
    dev = torch.device(device if device is not None else "cpu")
    ds_model = TrueValueDeepSets(
        d_in=d_in,
        hidden_dim=hidden_dim,
        psi_dim=psi_dim,
        dropout=dropout,
        feature_mean=f_mean,
        feature_std=f_std,
        feature_names=FEATURE_NAMES if d_in == D_F else tuple(f"f_{i}" for i in range(d_in)),
    ).to(dev)

    optimizer = torch.optim.AdamW(ds_model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=float(lr) * 0.05)

    x_tr_t = torch.from_numpy(X_tr_norm).to(dev)
    m_tr_t = torch.from_numpy(M_tr).to(dev)
    y_tr_t = torch.from_numpy(Y_tr).to(dev)
    x_va_t = torch.from_numpy(X_va_norm).to(dev)
    m_va_t = torch.from_numpy(M_va).to(dev)
    y_va_t = torch.from_numpy(Y_va).to(dev)
    x_te_t = torch.from_numpy(X_te_norm).to(dev)
    m_te_t = torch.from_numpy(M_te).to(dev)

    best_val_loss = float("inf")
    best_state: Optional[Dict[str, "torch.Tensor"]] = None
    n_train = X_tr_norm.shape[0]
    bs = max(1, min(int(batch_size), n_train))

    for _epoch in range(max(int(epochs), 1)):
        ds_model.train()
        order = rng.permutation(n_train)
        for st in range(0, n_train, bs):
            idx = order[st : st + bs]
            idx_t = torch.from_numpy(idx).to(dev)
            xb = x_tr_t[idx_t]
            mb = m_tr_t[idx_t]
            yb = y_tr_t[idx_t]

            optimizer.zero_grad(set_to_none=True)
            logits = ds_model(xb, alive_mask=mb, already_normalized=True)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ds_model.parameters(), max_norm=2.0)
            optimizer.step()

        scheduler.step()

        ds_model.eval()
        with torch.no_grad():
            va_logits = ds_model(x_va_t, alive_mask=m_va_t, already_normalized=True)
            va_loss = float(F.cross_entropy(va_logits, y_va_t).item())
            if math.isfinite(va_loss) and va_loss < best_val_loss:
                best_val_loss = va_loss
                best_state = {k: v.detach().cpu().clone() for k, v in ds_model.state_dict().items()}

    if best_state is not None:
        ds_model.load_state_dict(best_state)
    if excl_idx:
        with torch.no_grad():
            for mod in ds_model.modules():
                if isinstance(mod, nn.Linear) and mod.in_features == d_in:
                    mod.weight[:, excl_idx] = 0.0
                    break
    ds_model.eval()

    with torch.no_grad():
        ds_logits_va = ds_model(x_va_t, alive_mask=m_va_t, already_normalized=True).cpu().numpy()
        ds_logits_te = ds_model(x_te_t, alive_mask=m_te_t, already_normalized=True).cpu().numpy()
    t_ds = fit_temperature_np(ds_logits_va, Y_va, M_va)
    ds_model.temperature = t_ds
    ds_val_metrics = evaluate_win_probs_np(
        _masked_softmax_np(ds_logits_va, M_va, temperature=t_ds), Y_va, M_va, temperature=t_ds
    )
    ds_probs_te = _masked_softmax_np(ds_logits_te, M_te, temperature=t_ds)
    ds_metrics = evaluate_win_probs_np(ds_probs_te, Y_te, M_te, temperature=t_ds)

    # 4. Candidate choice on val_cal (zero test-set selection bias), strict promotion gate on untouched test!
    ds_val_passes = (ds_val_metrics.brier < vts_val_metrics.brier) and (ds_val_metrics.auc > vts_val_metrics.auc)
    rg_val_passes = (
        (best_ridge_val_metrics.brier < vts_val_metrics.brier)
        and (best_ridge_val_metrics.auc > vts_val_metrics.auc)
    )

    if ds_val_passes and rg_val_passes:
        selected_type = "deepsets" if (ds_val_metrics.brier <= best_ridge_val_metrics.brier + 1e-4) else "ridge"
    elif ds_val_passes:
        selected_type = "deepsets"
    elif rg_val_passes:
        selected_type = "ridge"
    else:
        selected_type = "deepsets" if (ds_val_metrics.brier <= best_ridge_val_metrics.brier) else "ridge"

    selected_metrics = ds_metrics if selected_type == "deepsets" else best_ridge_metrics

    ds_passes = (ds_metrics.brier < vts_metrics.brier) and (ds_metrics.auc > vts_metrics.auc)
    rg_passes = (best_ridge_metrics.brier < vts_metrics.brier) and (best_ridge_metrics.auc > vts_metrics.auc)
    promoted = bool((selected_metrics.brier < vts_metrics.brier) and (selected_metrics.auc > vts_metrics.auc))

    meta = {
        "train_size": int(len(train_idx)),
        "val_size": int(len(val_idx)),
        "test_size": int(len(test_idx)),
        "selected_model_type": selected_type,
        "promoted": promoted,
        "excluded_features": [str(x) for x in exclude_features],
        "deepsets": {
            "brier": round(ds_metrics.brier, 6),
            "auc": round(ds_metrics.auc, 6),
            "nll": round(ds_metrics.nll, 6),
            "top1_acc": round(ds_metrics.top1_acc, 6),
            "temperature": round(ds_metrics.temperature, 6),
            "params": ds_model.param_count(),
        },
        "ridge": {
            "brier": round(best_ridge_metrics.brier, 6),
            "auc": round(best_ridge_metrics.auc, 6),
            "nll": round(best_ridge_metrics.nll, 6),
            "top1_acc": round(best_ridge_metrics.top1_acc, 6),
            "temperature": round(best_ridge_metrics.temperature, 6),
            "l2_reg": float(best_ridge.l2_reg),
        },
        "vts": {
            "brier": round(vts_metrics.brier, 6),
            "auc": round(vts_metrics.auc, 6),
            "nll": round(vts_metrics.nll, 6),
            "top1_acc": round(vts_metrics.top1_acc, 6),
            "temperature": round(vts_metrics.temperature, 6),
        },
    }

    ds_model.promoted = bool(ds_passes)
    ds_model.metadata = dict(meta)
    best_ridge.promoted = bool(rg_passes)
    best_ridge.metadata = dict(meta)

    selected_weights_np = (
        ds_model.to_numpy_weights() if selected_type == "deepsets" else best_ridge.to_numpy_weights()
    )
    selected_weights_np.promoted = promoted
    selected_weights_np.metadata = dict(meta)

    return AdjudicatorTrainResult(
        promoted=promoted,
        selected_model_type=selected_type,
        deepsets_model=ds_model,
        ridge_model=best_ridge,
        deepsets_metrics=ds_metrics,
        ridge_metrics=best_ridge_metrics,
        vts_metrics=vts_metrics,
        selected_metrics=selected_metrics,
        weights_np=selected_weights_np,
        train_size=int(len(train_idx)),
        val_size=int(len(val_idx)),
        test_size=int(len(test_idx)),
    )


__all__ = [
    "ADJUDICATOR_FORMAT_VERSION",
    "D_F",
    "DEFAULT_HIDDEN_DIM",
    "DEFAULT_PSI_DIM",
    "FEATURE_INDEX",
    "FEATURE_NAMES",
    "GROWTH_METRICS",
    "SHARE_METRICS",
    "AdjudicatorMetrics",
    "AdjudicatorSample",
    "AdjudicatorTrainResult",
    "AdjudicatorWeightsNP",
    "TrueValueDeepSets",
    "TrueValueRidge",
    "build_adjudicator_sample",
    "compute_roc_auc_np",
    "compute_vts_baseline_scores",
    "compute_vts_from_features",
    "evaluate_win_probs_np",
    "extract_adjudicator_features",
    "fit_temperature_np",
    "load_adjudicator_npz",
    "predict_logits_np",
    "predict_win_probs_np",
    "save_adjudicator_npz",
    "score_to_terminal_reward_np",
    "train_adjudicator",
]
