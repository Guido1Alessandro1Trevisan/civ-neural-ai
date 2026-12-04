"""Comprehensive unit test suite for Wave 9 Learned Terminal Value Adjudicator `V_true(s_T200)`.

Verifies:
  1. Zero-Torch feature extraction (`extract_adjudicator_features`) shape `[6, D_F]`,
     zero future leakage (`turn > target_turn` ignored), real Civ V CSV compatibility,
     and exact Wave 8 VTS parity against `dataset.py::parse_game_outcomes_v2`.
  2. Model parameter budget (`~16K` params), `.npz` export/load roundtrip, and
     PyTorch <-> Pure-NumPy inference parity (`max_abs_diff < 1e-5`) for both
     `TrueValueDeepSets` and `TrueValueRidge`.
  3. Exact permutation equivariance across seat shuffles (feature extraction,
     DeepSets, Ridge, and terminal reward mapping).
  4. Strict dead-civ masking (`p_dead == 0.0`, alive probs sum to `1.0`, and
     alive logits invariant to dead-civ feature perturbations).
  5. Strict promotion gate on synthetic 6-civ games where late-blooming Science/Tall
     or snowballing Conquest beats static VTS (`Brier(V_true) < Brier(VTS)` and
     `AUC(V_true) > AUC(VTS)`), plus negative gate rejection when VTS is Bayes-optimal.
  6. Centered terminal reward mapping (`score_to_terminal_reward_np`) strictly
     zero-sum inside `[-1.25, +1.35]` and pure-NumPy latency `< 0.1 ms/game`.
  7. True zero-torch import & inference in an isolated subprocess with `torch` blocked.
"""
from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from civ_ai.civ5.models.true_value_adjudicator import (  # noqa: E402
    D_F,
    FEATURE_INDEX,
    FEATURE_NAMES,
    AdjudicatorSample,
    TrueValueDeepSets,
    TrueValueRidge,
    build_adjudicator_sample,
    compute_vts_baseline_scores,
    extract_adjudicator_features,
    load_adjudicator_npz,
    predict_logits_np,
    predict_win_probs_np,
    save_adjudicator_npz,
    score_to_terminal_reward_np,
    train_adjudicator,
)
from civ_ai.civ5.training.dataset import parse_game_outcomes_v2  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic 6-Civ Game Generator (T170 -> T200 -> T380 True Winner)
# ---------------------------------------------------------------------------
def _generate_synthetic_game(
    rng: np.random.Generator,
    game_idx: int,
    n_civs: int = 6,
    allow_dead: bool = True,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]], int, str]:
    """Generate a synthetic 6-civ game with `summary`, `wars`, and `events` rows.

    Archetypes (seat-shuffled every game):
      - `science_tall`: 3-4 tall cities, huge T170->T200 science/tech/pop pace,
        high happiness & improved plots, modest static T200 cities/wonders/score ->
        frequently trails static VTS at T200 yet snowballs to win T380!
      - `wide_conquest`: aggressive T170->T200 city captures, high warscore,
        high positive warvalue_net, strong production & healthy supply cap ->
        snowballs to win T380!
      - `paper_tiger`: inflated T200 cities/wonders/population/military_might (leads
        static VTS at T200!), but flat/declining 30-turn pace, over soft_supply_cap,
        losing wars (negative warscore & heavy warvalue_lost), poor workers/improved_plots,
        unhappy/borderline fiscal drift -> collapses before T380!
      - `middling`: average balanced civs (0-2 may be eliminated before T200).
    """
    archetypes = ["science_tall", "wide_conquest", "paper_tiger", "middling", "middling", "middling"]
    n_dead = int(rng.choice([0, 0, 1, 2])) if allow_dead else 0
    for d in range(n_dead):
        archetypes[n_civs - 1 - d] = "dead"

    # Shuffle seat order so seat index is 100% uninformative
    perm = rng.permutation(n_civs)
    seat_arch = [archetypes[int(perm[i])] for i in range(n_civs)]

    # Decide which true-trajectory archetype wins this game (science_tall or wide_conquest)
    game_mode = "science_tall" if (game_idx % 2 == 0) else "wide_conquest"

    summary_rows: List[Dict[str, object]] = []
    wars_rows: List[Dict[str, object]] = []
    events_rows: List[Dict[str, object]] = []

    true_strength = np.full(n_civs, -1e9, dtype=np.float64)
    civ_stats_170: List[Dict[str, float]] = []
    civ_stats_200: List[Dict[str, float]] = []

    for seat in range(n_civs):
        arch = seat_arch[seat]
        noise = lambda s: float(rng.normal(0.0, s))

        if arch == "dead":
            s170 = {
                "alive": 0.0, "cities": 0.0, "population": 0.0, "score": 0.0,
                "techs": 10.0, "policies": 4.0, "gold": 0.0, "gold_per_turn": 0.0,
                "science": 0.0, "land": 0.0, "military_might": 0.0, "wonders": 0.0,
                "wars": 0.0, "happiness": 0.0, "workers": 0.0, "improved_plots": 0.0,
                "food": 0.0, "production": 0.0, "military_units": 0.0, "soft_supply_cap": 0.0,
            }
            s200 = dict(s170)
            civ_stats_170.append(s170)
            civ_stats_200.append(s200)
            continue

        if arch == "paper_tiger":
            # High static T200 VTS (leads science/techs/pop/cities/prod/mil at T200!)
            # BUT stagnant 30-turn pace, over supply cap, poor workers/improvements, war attrition
            sci_170 = max(60.0, 145.0 + noise(8.0))
            sci_200 = max(65.0, sci_170 + 8.0 + noise(4.0))  # Stagnating!
            techs_170 = max(18.0, 32.0 + noise(1.5))
            techs_200 = techs_170 + max(0.0, 1.5 + noise(0.6))
            cities_170 = max(5.0, round(9.0 + noise(0.8)))
            cities_200 = max(4.0, cities_170 - (1.0 if rng.random() < 0.35 else 0.0))
            pop_170 = max(35.0, 82.0 + noise(5.0))
            pop_200 = max(35.0, pop_170 + 3.0 + noise(2.5))
            prod_170 = max(50.0, 125.0 + noise(8.0))
            prod_200 = max(50.0, prod_170 + 4.0 + noise(4.0))
            food_170 = max(40.0, 95.0 + noise(6.0))
            food_200 = max(35.0, food_170 - 3.0 + noise(4.0))
            land_170 = cities_170 * 14.0 + noise(5.0)
            land_200 = land_170 + 2.0
            mil_170 = max(800.0, 2600.0 + noise(180.0))
            mil_200 = max(700.0, mil_170 - 150.0 + noise(120.0))
            sup_200 = 16.0
            mil_u_200 = 23.0 + abs(noise(2.0))  # Over supply cap!
            wonders_200 = max(2.0, round(6.0 + noise(1.0)))
            policies_170 = 9.0
            policies_200 = 10.0
            workers_200 = max(1.0, round(2.0 + abs(noise(0.8))))
            imp_170 = 22.0
            imp_200 = 24.0 + abs(noise(2.0))
            hap_170 = 6.0 + noise(2.0)
            hap_200 = 1.5 + noise(1.5)  # Stays >= 0 so VTS solvency gate misses it!
            gold_200 = 80.0 + abs(noise(30.0))
            gpt_200 = -6.0 + noise(4.0)
            score_200 = 980.0 + noise(35.0)
            true_strength[seat] = -0.6 + noise(0.35)

        elif arch == "science_tall":
            boost = 1.25 if game_mode == "science_tall" else 0.85
            # Modest static cities/land/wonders/mil -> trails Paper Tiger in raw VTS at T200
            # Explosive T170->T200 science/tech/pop/food pace, super tall, rich & happy!
            sci_170 = max(40.0, 72.0 + noise(6.0))
            sci_200 = max(80.0, sci_170 + 68.0 * boost + noise(7.0))
            techs_170 = max(16.0, 24.0 + noise(1.2))
            techs_200 = techs_170 + max(2.0, 6.5 * boost + noise(0.8))
            cities_170 = 4.0
            cities_200 = 4.0
            pop_170 = max(25.0, 48.0 + noise(3.5))
            pop_200 = pop_170 + max(8.0, 22.0 * boost + noise(3.0))
            prod_170 = max(35.0, 68.0 + noise(5.0))
            prod_200 = prod_170 + max(10.0, 32.0 * boost + noise(5.0))
            food_170 = max(45.0, 82.0 + noise(5.0))
            food_200 = food_170 + max(12.0, 38.0 * boost + noise(5.0))
            land_170 = 56.0 + noise(4.0)
            land_200 = land_170 + 14.0
            mil_170 = max(450.0, 1150.0 + noise(100.0))
            mil_200 = mil_170 + 250.0 + noise(80.0)
            sup_200 = 18.0
            mil_u_200 = 11.0 + abs(noise(1.5))
            wonders_200 = max(0.0, round(1.5 + noise(0.8)))
            policies_170 = 9.0
            policies_200 = 13.0 + (1.0 if boost > 1.0 else 0.0)
            workers_200 = max(4.0, round(7.0 + noise(1.0)))
            imp_170 = 28.0
            imp_200 = 48.0 + 8.0 * boost + noise(3.0)
            hap_170 = 14.0 + noise(2.0)
            hap_200 = 22.0 + noise(3.0)
            gold_200 = 420.0 + noise(60.0)
            gpt_200 = 42.0 * boost + noise(8.0)
            score_200 = 670.0 + noise(30.0)
            true_strength[seat] = (2.3 if game_mode == "science_tall" else 0.7) + noise(0.35)

        elif arch == "wide_conquest":
            boost = 1.25 if game_mode == "wide_conquest" else 0.85
            # Rapid recent expansion via conquest, surging production & military, winning wars
            sci_170 = max(35.0, 68.0 + noise(6.0))
            sci_200 = sci_170 + max(12.0, 34.0 * boost + noise(5.0))
            techs_170 = max(16.0, 24.0 + noise(1.2))
            techs_200 = techs_170 + max(1.5, 4.0 * boost + noise(0.6))
            cities_170 = 5.0
            cities_200 = 5.0 + (3.0 if boost > 1.0 else 1.0)
            pop_170 = max(30.0, 50.0 + noise(4.0))
            pop_200 = pop_170 + max(10.0, 24.0 * boost + noise(3.5))
            prod_170 = max(40.0, 75.0 + noise(6.0))
            prod_200 = prod_170 + max(15.0, 46.0 * boost + noise(6.0))
            food_170 = max(40.0, 72.0 + noise(5.0))
            food_200 = food_170 + max(10.0, 26.0 * boost + noise(4.0))
            land_170 = 70.0 + noise(5.0)
            land_200 = land_170 + 38.0 * boost
            mil_170 = max(700.0, 1450.0 + noise(120.0))
            mil_200 = mil_170 + max(300.0, 780.0 * boost + noise(110.0))
            sup_200 = 26.0
            mil_u_200 = 19.0 + abs(noise(1.5))  # Under supply cap!
            wonders_200 = max(0.0, round(1.0 + noise(0.6)))
            policies_170 = 8.0
            policies_200 = 11.0
            workers_200 = max(4.0, round(7.0 + noise(1.0)))
            imp_170 = 26.0
            imp_200 = 44.0 + 6.0 * boost + noise(3.0)
            hap_170 = 8.0 + noise(2.0)
            hap_200 = 10.0 + noise(2.5)
            gold_200 = 310.0 + noise(50.0)
            gpt_200 = 28.0 * boost + noise(6.0)
            score_200 = 730.0 + noise(30.0)
            true_strength[seat] = (2.3 if game_mode == "wide_conquest" else 0.7) + noise(0.35)

        else:  # middling
            sci_170 = max(35.0, 72.0 + noise(8.0))
            sci_200 = sci_170 + max(5.0, 18.0 + noise(5.0))
            techs_170 = max(15.0, 24.0 + noise(1.5))
            techs_200 = techs_170 + max(1.0, 2.8 + noise(0.7))
            cities_170 = max(3.0, round(5.0 + noise(0.8)))
            cities_200 = cities_170 + (1.0 if rng.random() < 0.25 else 0.0)
            pop_170 = max(25.0, 48.0 + noise(5.0))
            pop_200 = pop_170 + max(4.0, 10.0 + noise(3.0))
            prod_170 = max(35.0, 68.0 + noise(7.0))
            prod_200 = prod_170 + max(4.0, 12.0 + noise(4.0))
            food_170 = max(35.0, 68.0 + noise(6.0))
            food_200 = food_170 + max(3.0, 10.0 + noise(4.0))
            land_170 = cities_170 * 13.0 + noise(4.0)
            land_200 = land_170 + 8.0
            mil_170 = max(500.0, 1200.0 + noise(140.0))
            mil_200 = max(450.0, mil_170 + 120.0 + noise(120.0))
            sup_200 = 18.0
            mil_u_200 = 13.0 + abs(noise(2.0))
            wonders_200 = max(0.0, round(1.5 + noise(0.8)))
            policies_170 = 8.0
            policies_200 = 10.0
            workers_200 = max(2.0, round(4.0 + noise(1.0)))
            imp_170 = 22.0
            imp_200 = 30.0 + noise(3.0)
            hap_170 = 8.0 + noise(3.0)
            hap_200 = 8.0 + noise(3.0)
            gold_200 = 180.0 + noise(50.0)
            gpt_200 = 12.0 + noise(6.0)
            score_200 = 620.0 + noise(35.0)
            true_strength[seat] = -0.3 + noise(0.45)

        s170 = {
            "alive": 1.0, "cities": cities_170, "population": pop_170, "score": score_200 * 0.85,
            "techs": techs_170, "policies": policies_170, "gold": max(0.0, gold_200 * 0.8),
            "gold_per_turn": gpt_200 * 0.8, "science": sci_170, "land": max(10.0, land_170),
            "military_might": mil_170, "wonders": max(0.0, wonders_200 - 1.0), "wars": 0.0,
            "happiness": hap_170, "workers": max(1.0, workers_200 - 1.0), "improved_plots": imp_170,
            "food": food_170, "production": prod_170, "military_units": max(4.0, mil_u_200 - 2.0),
            "soft_supply_cap": sup_200,
        }
        s200 = {
            "alive": 1.0, "cities": cities_200, "population": pop_200, "score": score_200,
            "techs": techs_200, "policies": policies_200, "gold": max(0.0, gold_200),
            "gold_per_turn": gpt_200, "science": sci_200, "land": max(10.0, land_200),
            "military_might": mil_200, "wonders": wonders_200, "wars": 0.0,
            "happiness": hap_200, "workers": workers_200, "improved_plots": imp_200,
            "food": food_200, "production": prod_200, "military_units": mil_u_200,
            "soft_supply_cap": sup_200,
        }
        civ_stats_170.append(s170)
        civ_stats_200.append(s200)

    # Wire a war between wide_conquest and paper_tiger across turns 170..200
    conq_seat = seat_arch.index("wide_conquest")
    tiger_seat = seat_arch.index("paper_tiger")
    civ_stats_200[conq_seat]["wars"] = 1.0
    civ_stats_200[tiger_seat]["wars"] = 1.0

    ws_gain = 65.0 if game_mode == "wide_conquest" else 25.0
    for t in (170, 180, 190, 200):
        frac = (t - 170) / 30.0
        wars_rows.append({
            "turn": t,
            "a": conq_seat,
            "b": tiger_seat,
            "a_aggressor": 1,
            "b_aggressor": 0,
            "a_warscore": round(10.0 + ws_gain * frac, 1),
            "b_warscore": round(-10.0 - ws_gain * frac, 1),
            "a_warvalue_lost": round(80.0 + 120.0 * frac, 1),
            "b_warvalue_lost": round(250.0 + (650.0 if game_mode == "wide_conquest" else 250.0) * frac, 1),
        })

    n_caps = 3 if game_mode == "wide_conquest" else 1
    for c_i in range(n_caps):
        events_rows.append({
            "turn": 178 + c_i * 7,
            "type": "capture",
            "a": conq_seat,
            "b": tiger_seat,
            "detail": f"City_{c_i}",
        })

    # Emit T170 and T200 summary rows
    for t, stats_list in ((170, civ_stats_170), (200, civ_stats_200)):
        for seat in range(n_civs):
            row = {"turn": t, "player": seat}
            row.update(stats_list[seat])
            summary_rows.append(row)

    # Sample true T380 winner from softmax(true_strength) over alive civs
    alive_mask = np.array([seat_arch[i] != "dead" for i in range(n_civs)], dtype=bool)
    logits_true = np.where(alive_mask, true_strength, -1e9)
    logits_true -= np.max(logits_true)
    probs_true = np.where(alive_mask, np.exp(logits_true), 0.0)
    probs_true /= probs_true.sum()
    winner_seat = int(rng.choice(n_civs, p=probs_true))
    return summary_rows, wars_rows, events_rows, winner_seat, game_mode


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_feature_extractor_zero_leakage_and_vts_parity() -> None:
    rng = np.random.default_rng(101)
    s_rows, w_rows, e_rows, _, _ = _generate_synthetic_game(rng, game_idx=0, allow_dead=True)

    feats_200 = extract_adjudicator_features(s_rows, w_rows, e_rows, target_turn=200)
    assert feats_200.shape == (6, D_F), f"Expected (6, {D_F}), got {feats_200.shape}"
    assert feats_200.dtype == np.float32
    assert np.all(np.isfinite(feats_200)), "Non-finite features detected"
    assert len(FEATURE_NAMES) == D_F

    # Append wildly mutated future rows at T260 & T380 -> T200 features MUST be bit-identical
    s_future = list(s_rows)
    for seat in range(6):
        s_future.append({
            "turn": 260, "player": seat, "alive": 1.0, "cities": 99.0 * (seat + 1),
            "population": 999.0, "score": 9999.0, "techs": 80.0, "policies": 30.0,
            "gold": 50000.0, "gold_per_turn": 999.0, "science": 5000.0, "land": 500.0,
            "military_might": 99999.0, "wonders": 25.0, "wars": 5.0, "happiness": -40.0,
            "workers": 50.0, "improved_plots": 500.0, "food": 5000.0, "production": 5000.0,
            "military_units": 200.0, "soft_supply_cap": 10.0,
        })
    w_future = list(w_rows) + [{
        "turn": 250, "a": 0, "b": 1, "a_warscore": 100.0, "b_warscore": -100.0,
        "a_warvalue_lost": 9999.0, "b_warvalue_lost": 0.0,
    }]
    e_future = list(e_rows) + [{"turn": 250, "type": "capture", "a": 0, "b": 1, "detail": "FutureCity"}]

    feats_200_with_future = extract_adjudicator_features(s_future, w_future, e_future, target_turn=200)
    assert np.array_equal(feats_200, feats_200_with_future), "Future turn >200 leaked into T200 features!"

    # Verify compute_vts_baseline_scores matches dataset.py::parse_game_outcomes_v2 exact VTS
    buf = io.StringIO()
    cols = list(s_rows[0].keys())
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    writer.writerows(s_rows)
    csv_bytes = buf.getvalue().encode("utf-8")

    outcomes = parse_game_outcomes_v2(csv_bytes, use_vts_terminal=True)
    assert outcomes.vts_valid
    vts_expected = np.array([outcomes.terminal_vts_raw[p] for p in range(6)], dtype=np.float32)
    vts_got = compute_vts_baseline_scores(s_rows, target_turn=200)
    max_vts_diff = float(np.max(np.abs(vts_got - vts_expected)))
    assert max_vts_diff < 1e-5, f"VTS parity mismatch vs dataset.py: {max_vts_diff}"

    # Also smoke-test on a real Civ V game directory if present in the repo
    sample_dir = _REPO_ROOT / "weights" / "v3_e5" / "sample_trajs" / "game_10_Balanced1"
    if (sample_dir / "summary.csv").is_file():
        real_feats = extract_adjudicator_features(
            sample_dir / "summary.csv",
            sample_dir / "wars.csv",
            sample_dir / "events.csv",
            target_turn=200,
        )
        assert real_feats.ndim == 2 and real_feats.shape[1] == D_F
        assert np.all(np.isfinite(real_feats))

    print(f"[PASS] Feature extractor: shape={feats_200.shape}, zero future leakage, VTS parity diff={max_vts_diff:.2e}")


def test_training_promotion_gate_parity_equivariance_and_masking() -> None:
    rng = np.random.default_rng(2026)
    samples: List[AdjudicatorSample] = []
    for g_idx in range(260):
        s_rows, w_rows, e_rows, winner_seat, _ = _generate_synthetic_game(rng, game_idx=g_idx, allow_dead=True)
        samples.append(
            build_adjudicator_sample(
                summary_rows=s_rows,
                winner_player=winner_seat,
                wars_rows=w_rows,
                events_rows=e_rows,
                target_turn=200,
                game_id=f"syn_{g_idx:03d}",
            )
        )

    res = train_adjudicator(
        samples,
        val_frac=0.25,
        epochs=90,
        batch_size=32,
        lr=2.5e-3,
        weight_decay=1e-2,
        seed=42,
    )

    # Parameter budget check (~16K params)
    n_params = res.deepsets_model.param_count()
    assert 14_000 <= n_params <= 20_000, f"Expected ~16K DeepSets params, got {n_params}"

    # Strict promotion gate check: DeepSets and Ridge both crush static VTS
    assert res.promoted is True, (
        f"Expected promotion gate PASS! "
        f"DS(Brier={res.deepsets_metrics.brier:.4f}, AUC={res.deepsets_metrics.auc:.4f}) "
        f"Ridge(Brier={res.ridge_metrics.brier:.4f}, AUC={res.ridge_metrics.auc:.4f}) "
        f"VTS(Brier={res.vts_metrics.brier:.4f}, AUC={res.vts_metrics.auc:.4f})"
    )
    assert res.deepsets_metrics.brier < res.vts_metrics.brier
    assert res.deepsets_metrics.auc > res.vts_metrics.auc
    assert res.ridge_metrics.brier < res.vts_metrics.brier
    assert res.ridge_metrics.auc > res.vts_metrics.auc
    assert res.selected_metrics.brier < res.vts_metrics.brier
    assert res.selected_metrics.auc > res.vts_metrics.auc
    print(
        f"[PASS] Promotion gate PASSED (selected={res.selected_model_type}, params={n_params}): "
        f"DS(Brier={res.deepsets_metrics.brier:.4f}, AUC={res.deepsets_metrics.auc:.4f}) | "
        f"Ridge(Brier={res.ridge_metrics.brier:.4f}, AUC={res.ridge_metrics.auc:.4f}) | "
        f"VTS(Brier={res.vts_metrics.brier:.4f}, AUC={res.vts_metrics.auc:.4f})"
    )

    # Save / Load .npz roundtrip & PyTorch <-> NumPy parity (< 1e-5) for DeepSets & Ridge
    with tempfile.TemporaryDirectory() as tmpdir:
        ds_npz_path = Path(tmpdir) / "v_true_deepsets.npz"
        rg_npz_path = Path(tmpdir) / "v_true_ridge.npz"
        save_adjudicator_npz(ds_npz_path, res.deepsets_model)
        save_adjudicator_npz(rg_npz_path, res.ridge_model)

        assert ds_npz_path.stat().st_size < 128 * 1024, f"DeepSets .npz too large: {ds_npz_path.stat().st_size} bytes"
        ds_np = load_adjudicator_npz(ds_npz_path)
        rg_np = load_adjudicator_npz(rg_npz_path)

        # Evaluate parity over a batch of 32 games (including dead civs)
        X_test = np.stack([s.features for s in samples[:32]], axis=0)
        M_test = np.stack([s.resolved_alive_mask() for s in samples[:32]], axis=0)

        res.deepsets_model.eval()
        with torch.no_grad():
            pt_logits = res.deepsets_model(torch.from_numpy(X_test), alive_mask=torch.from_numpy(M_test)).numpy()
            pt_probs = res.deepsets_model.predict_probs(torch.from_numpy(X_test), alive_mask=torch.from_numpy(M_test)).numpy()

        np_logits = predict_logits_np(ds_np, X_test, alive_mask=M_test)
        np_probs = predict_win_probs_np(ds_np, X_test, alive_mask=M_test)

        alive_logit_diff = float(np.max(np.abs(pt_logits[M_test] - np_logits[M_test])))
        prob_diff = float(np.max(np.abs(pt_probs - np_probs)))
        assert alive_logit_diff < 1e-5, f"DeepSets logit parity diff={alive_logit_diff}"
        assert prob_diff < 1e-5, f"DeepSets prob parity diff={prob_diff}"

        # Also check single-game [6, D_F] parity
        single_pt = res.deepsets_model.predict_probs(torch.from_numpy(X_test[0])).numpy()
        single_np = predict_win_probs_np(ds_np, X_test[0])
        assert float(np.max(np.abs(single_pt - single_np))) < 1e-5

        # Ridge save/load parity
        rg_probs_orig = res.ridge_model.predict_probs(X_test, alive_mask=M_test)
        rg_probs_loaded = predict_win_probs_np(rg_np, X_test, alive_mask=M_test)
        assert float(np.max(np.abs(rg_probs_orig - rg_probs_loaded))) < 1e-6

        print(
            f"[PASS] PyTorch <-> NumPy parity: logit_diff={alive_logit_diff:.2e}, "
            f"prob_diff={prob_diff:.2e}, npz_bytes={ds_npz_path.stat().st_size}"
        )

        # (b) Permutation equivariance across random seat shuffles
        for sample_idx in range(8):
            x0 = X_test[sample_idx]
            m0 = M_test[sample_idx]
            p_ds_0 = predict_win_probs_np(ds_np, x0, alive_mask=m0)
            p_rg_0 = predict_win_probs_np(rg_np, x0, alive_mask=m0)
            r_0 = score_to_terminal_reward_np(p_ds_0, alive_mask=m0)

            for _ in range(5):
                perm = rng.permutation(6)
                p_ds_perm = predict_win_probs_np(ds_np, x0[perm], alive_mask=m0[perm])
                p_rg_perm = predict_win_probs_np(rg_np, x0[perm], alive_mask=m0[perm])
                r_perm = score_to_terminal_reward_np(p_ds_perm, alive_mask=m0[perm])

                assert float(np.max(np.abs(p_ds_perm - p_ds_0[perm]))) < 1e-5, "DeepSets broke permutation equivariance!"
                assert float(np.max(np.abs(p_rg_perm - p_rg_0[perm]))) < 1e-6, "Ridge broke permutation equivariance!"
                assert float(np.max(np.abs(r_perm - r_0[perm]))) < 1e-5, "Reward map broke permutation equivariance!"

        # Also check end-to-end feature-extractor permutation equivariance on raw CSV rows
        s_rows, w_rows, e_rows, _, _ = _generate_synthetic_game(rng, game_idx=77, allow_dead=True)
        f_orig = extract_adjudicator_features(s_rows, w_rows, e_rows, target_turn=200)
        perm = rng.permutation(6)
        inv_map = {int(perm[new_seat]): int(new_seat) for new_seat in range(6)}
        s_perm = [dict(r, player=inv_map[int(r["player"])]) for r in s_rows]
        w_perm = [
            dict(r, a=inv_map.get(int(r["a"]), int(r["a"])), b=inv_map.get(int(r["b"]), int(r["b"])))
            for r in w_rows
        ]
        e_perm = [
            dict(r, a=inv_map.get(int(r["a"]), int(r["a"])), b=inv_map.get(int(r["b"]), int(r["b"])))
            for r in e_rows
        ]
        f_perm = extract_adjudicator_features(s_perm, w_perm, e_perm, target_turn=200)
        assert float(np.max(np.abs(f_perm - f_orig[perm]))) < 1e-5, "Feature extractor broke permutation equivariance!"
        print("[PASS] Permutation equivariance verified across features, DeepSets, Ridge & rewards")

        # (c) Dead-civ masking (`p_dead == 0`) & alive invariance to dead-civ perturbations
        dead_games = [i for i in range(len(samples)) if not np.all(samples[i].resolved_alive_mask())]
        assert len(dead_games) > 0, "Expected games with dead civs"
        for gi in dead_games[:16]:
            xg = samples[gi].features.copy()
            mg = samples[gi].resolved_alive_mask()
            p_ds = predict_win_probs_np(ds_np, xg, alive_mask=mg)
            l_ds = predict_logits_np(ds_np, xg, alive_mask=mg)
            p_rg = predict_win_probs_np(rg_np, xg, alive_mask=mg)

            assert np.all(p_ds[~mg] == 0.0), f"Dead civ got nonzero DeepSets prob: {p_ds[~mg]}"
            assert np.all(np.isneginf(l_ds[~mg])), f"Dead civ logit not -inf: {l_ds[~mg]}"
            assert np.all(p_rg[~mg] == 0.0), f"Dead civ got nonzero Ridge prob: {p_rg[~mg]}"
            assert abs(float(p_ds[mg].sum()) - 1.0) < 1e-5
            assert abs(float(p_rg[mg].sum()) - 1.0) < 1e-5

            # Perturb dead civ rows with extreme values -> alive outputs must be 100% invariant!
            xg_junk = xg.copy()
            xg_junk[~mg, 1:] = 999.0
            p_ds_junk = predict_win_probs_np(ds_np, xg_junk, alive_mask=mg)
            l_ds_junk = predict_logits_np(ds_np, xg_junk, alive_mask=mg)
            assert float(np.max(np.abs(p_ds_junk[mg] - p_ds[mg]))) < 1e-6, "Dead civ leaked into alive probs!"
            assert float(np.max(np.abs(l_ds_junk[mg] - l_ds[mg]))) < 1e-6, "Dead civ leaked into alive logits!"

        print("[PASS] Dead-civ masking verified: p_dead == 0.0, logit_dead == -inf, zero pooling leakage")

        # (d) Pure-NumPy latency benchmark (< 0.1 ms/game)
        x_bench = X_test[0]
        m_bench = M_test[0]
        # Warmup
        for _ in range(50):
            _ = score_to_terminal_reward_np(predict_win_probs_np(ds_np, x_bench, alive_mask=m_bench), alive_mask=m_bench)
        n_iters = 2000
        t0 = time.perf_counter()
        for _ in range(n_iters):
            probs = predict_win_probs_np(ds_np, x_bench, alive_mask=m_bench)
            _ = score_to_terminal_reward_np(probs, alive_mask=m_bench)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
        assert elapsed_ms < 0.1, f"Pure-NumPy inference too slow: {elapsed_ms:.4f} ms/game (limit 0.1 ms)"
        print(f"[PASS] Pure-NumPy inference + reward latency: {elapsed_ms * 1000.0:.1f} us/game ({elapsed_ms:.4f} ms/game < 0.1 ms)")

        # (e) Zero-torch import & inference in isolated subprocess
        probe_code = f"""
import importlib.abc
import json
import sys
import numpy as np

class BlockTorchFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError("Simulated zero-torch CPU actor VM: torch blocked")
        return None

sys.meta_path.insert(0, BlockTorchFinder())
sys.path.insert(0, {str(_REPO_ROOT / "src")!r})

import civ_ai.civ5.models.true_value_adjudicator as mod
assert mod._HAS_TORCH is False, "Expected _HAS_TORCH == False"
assert mod.torch is None, "Expected mod.torch is None"

w_np = mod.load_adjudicator_npz({str(ds_npz_path)!r})
x = np.load({str(Path(tmpdir) / "x_probe.npy")!r})
m = np.load({str(Path(tmpdir) / "m_probe.npy")!r})
probs = mod.predict_win_probs_np(w_np, x, alive_mask=m)
rews = mod.score_to_terminal_reward_np(probs, alive_mask=m)
print(json.dumps({{"probs": probs.tolist(), "rews": rews.tolist()}}))
"""
        np.save(Path(tmpdir) / "x_probe.npy", X_test[0])
        np.save(Path(tmpdir) / "m_probe.npy", M_test[0])
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Zero-torch subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        out_json = json.loads(proc.stdout.strip().splitlines()[-1])
        zt_probs = np.array(out_json["probs"], dtype=np.float32)
        zt_rews = np.array(out_json["rews"], dtype=np.float32)
        ref_probs = predict_win_probs_np(ds_np, X_test[0], alive_mask=M_test[0])
        ref_rews = score_to_terminal_reward_np(ref_probs, alive_mask=M_test[0])
        assert float(np.max(np.abs(zt_probs - ref_probs))) < 1e-6
        assert float(np.max(np.abs(zt_rews - ref_rews))) < 1e-6
        print("[PASS] Zero-Torch subprocess import & inference verified bit-consistent")


def test_negative_promotion_gate_when_vts_is_oracle() -> None:
    """When winners are determined strictly by VTS (zero extra signal), promotion gate must reject."""
    rng = np.random.default_rng(777)
    samples: List[AdjudicatorSample] = []
    for g in range(60):
        feats = rng.normal(0.0, 1.0, size=(6, D_F)).astype(np.float32)
        feats[:, FEATURE_INDEX["alive"]] = 1.0
        # Give VTS a clean deterministic oracle signal independent of random features
        vts = rng.normal(0.0, 2.0, size=(6,)).astype(np.float32)
        winner = int(np.argmax(vts))
        samples.append(
            AdjudicatorSample(
                features=feats,
                winner_idx=winner,
                alive_mask=np.ones(6, dtype=bool),
                vts_scores=vts,
                game_id=f"oracle_vts_{g}",
            )
        )

    res = train_adjudicator(samples, val_frac=0.25, epochs=25, seed=7)
    assert res.promoted is False, (
        f"Promotion gate MUST reject when VTS is Bayes-optimal oracle! "
        f"sel_brier={res.selected_metrics.brier:.4f}, vts_brier={res.vts_metrics.brier:.4f}, "
        f"sel_auc={res.selected_metrics.auc:.4f}, vts_auc={res.vts_metrics.auc:.4f}"
    )
    print(
        f"[PASS] Negative promotion gate rejected noise model vs VTS oracle: "
        f"VTS(Brier={res.vts_metrics.brier:.4f}, AUC={res.vts_metrics.auc:.4f}) vs "
        f"Sel(Brier={res.selected_metrics.brier:.4f}, AUC={res.selected_metrics.auc:.4f})"
    )


def test_terminal_reward_mapping_invariants() -> None:
    cases = [
        (np.array([1 / 6] * 6, dtype=np.float32), np.ones(6, dtype=bool)),
        (np.array([0.95, 0.01, 0.01, 0.01, 0.01, 0.01], dtype=np.float32), np.ones(6, dtype=bool)),
        (np.array([0.45, 0.25, 0.15, 0.08, 0.05, 0.02], dtype=np.float32), np.ones(6, dtype=bool)),
        (np.array([0.55, 0.25, 0.12, 0.08, 0.0, 0.0], dtype=np.float32), np.array([1, 1, 1, 1, 0, 0], dtype=bool)),
        (np.array([0.80, 0.20, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), np.array([1, 1, 0, 0, 0, 0], dtype=bool)),
        (np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), np.array([1, 0, 0, 0, 0, 0], dtype=bool)),
    ]
    for probs, mask in cases:
        rews = score_to_terminal_reward_np(probs, alive_mask=mask)
        assert rews.shape == (6,) and rews.dtype == np.float32
        assert abs(float(np.mean(rews))) < 1e-5, f"Non-zero mean reward: {np.mean(rews)}"
        assert float(np.min(rews)) >= -1.25 - 1e-5, f"Reward below -1.25: {np.min(rews)}"
        assert float(np.max(rews)) <= 1.35 + 1e-5, f"Reward above +1.35: {np.max(rews)}"

        # Dead civs must be strictly below every alive civ
        if np.any(~mask) and np.any(mask):
            assert float(np.max(rews[~mask])) < float(np.min(rews[mask])), (
                f"Dead civ reward {rews[~mask]} >= alive civ reward {rews[mask]}"
            )

        # Monotonicity among alive civs
        alive_idx = np.flatnonzero(mask)
        for i in alive_idx:
            for j in alive_idx:
                if probs[i] > probs[j] + 1e-6:
                    assert rews[i] > rews[j], f"Non-monotonic reward: p={probs}, r={rews}"

    # Tie case yields exact zeros
    tie_rews = score_to_terminal_reward_np(np.array([1 / 6] * 6, dtype=np.float32), np.ones(6, dtype=bool))
    assert float(np.max(np.abs(tie_rews))) < 1e-6
    print("[PASS] Terminal reward mapping invariants: zero-sum, [-1.25, +1.35], monotonic, dead < alive")


def main() -> None:
    test_feature_extractor_zero_leakage_and_vts_parity()
    test_training_promotion_gate_parity_equivariance_and_masking()
    test_negative_promotion_gate_when_vts_is_oracle()
    test_terminal_reward_mapping_invariants()
    print("\nALL TRUE VALUE ADJUDICATOR TESTS PASSED 100%!")


if __name__ == "__main__":
    main()
