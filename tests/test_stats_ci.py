#!/usr/bin/env python3
"""Unit tests for `civ_ai.civ5.eval.stats_ci` (stdlib + NumPy only)."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from typing import Dict, List

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _PROJECT_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from civ_ai.civ5.eval.stats_ci import (  # noqa: E402
    clustered_bootstrap_ci,
    exact_mcnemar_pvalue,
    format_metric_ci,
    paired_delta_bootstrap_ci,
    summarize_suite_rows,
)


class TestClusteredBootstrapCI(unittest.TestCase):
    def test_empty_and_empty_clusters(self) -> None:
        mean, lo, hi, n_games, n_seeds = clustered_bootstrap_ci({})
        self.assertTrue(math.isnan(mean))
        self.assertTrue(math.isnan(lo))
        self.assertTrue(math.isnan(hi))
        self.assertEqual((n_games, n_seeds), (0, 0))

        mean2, lo2, hi2, ng2, ns2 = clustered_bootstrap_ci({"a": [], "b": []})
        self.assertTrue(math.isnan(mean2))
        self.assertEqual((ng2, ns2), (0, 0))

    def test_all_wins_and_all_losses(self) -> None:
        all_ones = {f"s{i}": [1.0, 1.0] for i in range(12)}
        mean, lo, hi, n_games, n_seeds = clustered_bootstrap_ci(all_ones, n_boot=2000)
        self.assertEqual((mean, lo, hi, n_games, n_seeds), (1.0, 1.0, 1.0, 24, 12))

        all_zeros = {f"s{i}": [0.0, 0.0] for i in range(12)}
        mean0, lo0, hi0, ng0, ns0 = clustered_bootstrap_ci(all_zeros, n_boot=2000)
        self.assertEqual((mean0, lo0, hi0, ng0, ns0), (0.0, 0.0, 0.0, 24, 12))

    def test_single_seed_degenerate(self) -> None:
        mean, lo, hi, n_games, n_seeds = clustered_bootstrap_ci({1000: [1.0, 0.0]})
        self.assertAlmostEqual(mean, 0.5)
        self.assertAlmostEqual(lo, 0.5)
        self.assertAlmostEqual(hi, 0.5)
        self.assertEqual((n_games, n_seeds), (2, 1))

    def test_reproducibility_and_order_invariance(self) -> None:
        seeds_fwd = {i: [1.0, 0.0] if i % 3 == 0 else [1.0, 1.0] for i in range(24)}
        seeds_rev = dict(reversed(list(seeds_fwd.items())))
        res1 = clustered_bootstrap_ci(seeds_fwd, n_boot=3000, rng_seed=123)
        res2 = clustered_bootstrap_ci(seeds_rev, n_boot=3000, rng_seed=123)
        self.assertEqual(res1, res2)

    def test_map_seed_clustering_variance_behavior(self) -> None:
        # 36 seeds x 2 mirror games = 72 games, overall mean = 0.5 in both cases.
        # Case A: every seed splits [1, 0] -> zero between-seed variance -> CI collapses to [0.5, 0.5].
        split_seeds = {i: [1.0, 0.0] for i in range(36)}
        mean_a, lo_a, hi_a, ng_a, ns_a = clustered_bootstrap_ci(split_seeds, n_boot=5000, rng_seed=42)
        self.assertAlmostEqual(mean_a, 0.5)
        self.assertAlmostEqual(lo_a, 0.5)
        self.assertAlmostEqual(hi_a, 0.5)
        self.assertEqual((ng_a, ns_a), (72, 36))

        # Case B: 18 seeds are [1, 1] and 18 seeds are [0, 0] -> strong positive intra-seed
        # correlation -> clustered CI width should match S=36 binomial (~0.32), wider than i.i.d. N=72 (~0.23).
        corr_seeds = {i: ([1.0, 1.0] if i < 18 else [0.0, 0.0]) for i in range(36)}
        mean_b, lo_b, hi_b, ng_b, ns_b = clustered_bootstrap_ci(corr_seeds, n_boot=5000, rng_seed=42)
        self.assertAlmostEqual(mean_b, 0.5)
        self.assertEqual((ng_b, ns_b), (72, 36))
        width_b = hi_b - lo_b
        self.assertGreater(width_b, 0.27)
        self.assertLess(width_b, 0.40)

    def test_unequal_cluster_sizes_ratio_estimator(self) -> None:
        data = {
            "s1": [1.0, 1.0, 1.0],
            "s2": [0.0],
            "s3": [1.0, 0.0],
            "s4": [1.0, 1.0],
            "empty": [],
        }
        # Total wins = 6, total games = 8 -> exact game-weighted mean = 0.75 across 4 non-empty seeds
        mean, lo, hi, n_games, n_seeds = clustered_bootstrap_ci(data, n_boot=4000, rng_seed=7)
        self.assertAlmostEqual(mean, 0.75)
        self.assertEqual((n_games, n_seeds), (8, 4))
        self.assertLessEqual(lo, mean)
        self.assertGreaterEqual(hi, mean)

    def test_invalid_parameters(self) -> None:
        with self.assertRaises(ValueError):
            clustered_bootstrap_ci({1: [1.0]}, n_boot=0)
        with self.assertRaises(ValueError):
            clustered_bootstrap_ci({1: [1.0]}, alpha=0.0)
        with self.assertRaises(ValueError):
            clustered_bootstrap_ci({1: [1.0]}, alpha=1.0)


class TestExactMcNemarAndPairedDelta(unittest.TestCase):
    def test_exact_mcnemar_analytical_values(self) -> None:
        self.assertAlmostEqual(exact_mcnemar_pvalue(0, 0), 1.0)
        self.assertAlmostEqual(exact_mcnemar_pvalue(1, 0), 1.0)
        self.assertAlmostEqual(exact_mcnemar_pvalue(5, 0), 0.0625)
        self.assertAlmostEqual(exact_mcnemar_pvalue(6, 0), 0.03125)
        self.assertAlmostEqual(exact_mcnemar_pvalue(10, 0), 2.0 / 1024.0)
        # n=12, k=2 -> 2 * (1 + 12 + 66) / 4096 = 158 / 4096
        self.assertAlmostEqual(exact_mcnemar_pvalue(10, 2), 158.0 / 4096.0)
        # Symmetry & clamping at 1.0
        self.assertAlmostEqual(exact_mcnemar_pvalue(2, 10), exact_mcnemar_pvalue(10, 2))
        self.assertAlmostEqual(exact_mcnemar_pvalue(5, 5), 1.0)

    def test_exact_mcnemar_large_n_no_overflow(self) -> None:
        # n = 1100 > 1000 exercises the log-gamma path; z = 100 / sqrt(1100) ≈ 3.015 -> p ≈ 0.00257
        p = exact_mcnemar_pvalue(600, 500)
        self.assertTrue(math.isfinite(p))
        self.assertGreater(p, 0.001)
        self.assertLess(p, 0.005)
        self.assertAlmostEqual(p, exact_mcnemar_pvalue(500, 600), places=12)

        with self.assertRaises(ValueError):
            exact_mcnemar_pvalue(-1, 5)

    def test_paired_delta_positive_significant(self) -> None:
        # 24 shared seeds; B wins +12 more games with 0 regressions (n01=12, n10=0)
        seed_a: Dict[int, List[float]] = {}
        seed_b: Dict[int, List[float]] = {}
        for i in range(24):
            if i < 12:
                seed_a[i] = [0.0, 1.0]
                seed_b[i] = [1.0, 1.0]
            else:
                seed_a[i] = [1.0, 0.0]
                seed_b[i] = [1.0, 0.0]
        # Add unshared seeds that must be excluded
        seed_a[999] = [0.0, 0.0]
        seed_b[1000] = [1.0, 1.0]

        res = paired_delta_bootstrap_ci(seed_a, seed_b, n_boot=5000, alpha=0.05, rng_seed=42)
        self.assertEqual(res["n_seeds"], 24)
        self.assertEqual(res["n_games_a"], 48)
        self.assertEqual(res["n_games_b"], 48)
        self.assertEqual(res["n_pairs"], 48)
        self.assertEqual(res["n01"], 12)
        self.assertEqual(res["n10"], 0)
        self.assertAlmostEqual(res["mean_a"], 0.5)
        self.assertAlmostEqual(res["mean_b"], 0.75)
        self.assertAlmostEqual(res["delta"], 0.25)
        self.assertGreater(res["ci_lo"], 0.0)
        self.assertTrue(res["significant"])
        self.assertAlmostEqual(res["mcnemar_p"], 2.0 / (2**12))

    def test_paired_delta_negative_significant(self) -> None:
        seed_a = {i: [1.0, 1.0] for i in range(20)}
        seed_b = {i: ([0.0, 1.0] if i < 14 else [1.0, 1.0]) for i in range(20)}
        res = paired_delta_bootstrap_ci(seed_a, seed_b, n_boot=4000, rng_seed=42)
        self.assertLess(res["delta"], 0.0)
        self.assertLess(res["ci_hi"], 0.0)
        self.assertTrue(res["significant"])
        self.assertEqual(res["n01"], 0)
        self.assertEqual(res["n10"], 14)
        self.assertLess(res["mcnemar_p"], 0.001)

    def test_paired_delta_null_not_significant(self) -> None:
        # Balanced noise: 6 seeds +1 for B, 6 seeds +1 for A, 12 tied
        seed_a: Dict[int, List[float]] = {}
        seed_b: Dict[int, List[float]] = {}
        for i in range(24):
            if i < 6:
                seed_a[i] = [0.0, 1.0]
                seed_b[i] = [1.0, 1.0]
            elif i < 12:
                seed_a[i] = [1.0, 1.0]
                seed_b[i] = [0.0, 1.0]
            else:
                seed_a[i] = [1.0, 0.0]
                seed_b[i] = [1.0, 0.0]
        res = paired_delta_bootstrap_ci(seed_a, seed_b, n_boot=5000, rng_seed=42)
        self.assertAlmostEqual(res["delta"], 0.0)
        self.assertLessEqual(res["ci_lo"], 0.0)
        self.assertGreaterEqual(res["ci_hi"], 0.0)
        self.assertFalse(res["significant"])
        self.assertEqual((res["n01"], res["n10"]), (6, 6))
        self.assertAlmostEqual(res["mcnemar_p"], 1.0)

    def test_paired_delta_continuous_and_no_overlap(self) -> None:
        # Continuous values -> mcnemar_p is None, bootstrap CI works
        seed_a = {i: [0.40 + 0.01 * i, 0.42 + 0.01 * i] for i in range(15)}
        seed_b = {i: [0.55 + 0.01 * i, 0.57 + 0.01 * i] for i in range(15)}
        res = paired_delta_bootstrap_ci(seed_a, seed_b, n_boot=3000, rng_seed=42)
        self.assertIsNone(res["mcnemar_p"])
        self.assertEqual(res["n_pairs"], 0)
        self.assertAlmostEqual(res["delta"], 0.15, places=6)
        self.assertTrue(res["significant"])

        # Disjoint seeds -> NaN / significant=False
        empty = paired_delta_bootstrap_ci({1: [1.0]}, {2: [0.0]})
        self.assertEqual(empty["n_seeds"], 0)
        self.assertTrue(math.isnan(empty["delta"]))
        self.assertIsNone(empty["mcnemar_p"])
        self.assertFalse(empty["significant"])

    def test_paired_delta_unequal_cluster_lengths(self) -> None:
        seed_a = {1: [1.0, 0.0], 2: [0.0], 3: [1.0, 1.0]}
        seed_b = {1: [1.0], 2: [1.0, 1.0], 3: [1.0, 1.0]}
        res = paired_delta_bootstrap_ci(seed_a, seed_b, n_boot=2000, rng_seed=42)
        self.assertEqual(res["n_seeds"], 3)
        self.assertEqual(res["n_games_a"], 5)
        self.assertEqual(res["n_games_b"], 5)
        self.assertIsNone(res["mcnemar_p"])
        self.assertAlmostEqual(res["mean_a"], 3.0 / 5.0)
        self.assertAlmostEqual(res["mean_b"], 5.0 / 5.0)
        self.assertAlmostEqual(res["delta"], 0.4)


class TestFormatMetricCI(unittest.TestCase):
    def test_percent_and_raw_formatting(self) -> None:
        self.assertEqual(format_metric_ci(0.8333, 0.742, 0.917), "83.3% [74.2, 91.7]")
        self.assertEqual(format_metric_ci(0.8333, 0.742, 0.917, as_pct=True), "83.3% [74.2, 91.7]")
        self.assertEqual(format_metric_ci(0.8333, 0.742, 0.917, as_pct=False), "0.833 [0.742, 0.917]")
        self.assertEqual(
            format_metric_ci(0.083, 0.012, 0.154, as_pct=True, signed=True),
            "+8.3% [+1.2, +15.4]",
        )
        self.assertEqual(
            format_metric_ci(-0.05, -0.12, 0.02, as_pct=True, signed=True),
            "-5.0% [-12.0, +2.0]",
        )
        self.assertEqual(format_metric_ci(12.34, 5.1, 19.6, as_pct=False, decimals=1), "12.3 [5.1, 19.6]")

    def test_nan_and_inf_formatting(self) -> None:
        self.assertEqual(format_metric_ci(float("nan"), 0.1, 0.2), "n/a")
        self.assertEqual(format_metric_ci(0.5, float("-inf"), 0.9), "n/a")


class TestSummarizeSuiteRows(unittest.TestCase):
    def _make_mask_rows(self) -> List[dict]:
        """Build 24 paired mirror games (12 seeds x 2 sides) with distinct VTS, Score, and True Victory rates."""
        rows: List[dict] = []
        # Even mask = 0x15 (seats 0,2,4); Odd mask = 0x2a (seats 1,3,5)
        for s in range(12):
            for side_idx, (mask, opp_mask, nn_pid, opp_pid) in enumerate(
                [(0x15, "0x2a", 0, 1), ("0x2a", 0x15, 1, 0)]
            ):
                game_idx = s * 2 + side_idx
                # Score%: NN wins 21/24 (87.5%)
                score_winner = nn_pid if game_idx < 21 else opp_pid
                # VTS%: NN wins 15/24 (62.5%) — exposes Wonder padding gap!
                vts_winner = nn_pid if game_idx < 15 else opp_pid

                # Only 6 of 24 games (25%) end in a True Victory; 2 games hit Time (vid=0), rest Score/TurnLimit
                if game_idx in (0, 1, 2, 3, 4, 5):
                    # NN wins 4/6 (66.7%) of completed true victories
                    vtype = ["Domination", "Space Race", "Cultural", "Diplomatic", "Domination", "Space Race"][game_idx]
                    tv_winner = nn_pid if game_idx < 4 else opp_pid
                elif game_idx in (6, 7):
                    vtype = "Time"  # Time victory is NOT a true victory!
                    tv_winner = score_winner
                else:
                    vtype = "Score/TurnLimit"
                    tv_winner = score_winner

                rows.append(
                    {
                        "seed": 1000 + s,
                        "map": ["Pangaea", "Continents", "Archipelago"][s % 3],
                        "turns": 360,
                        "mask": mask,
                        "opp_mask": opp_mask,
                        "vts_winner": vts_winner,
                        "score_winner": score_winner,
                        "winner_pid": tv_winner,
                        "victory_type": vtype,
                    }
                )
        return rows

    def test_separates_vts_score_and_true_victory(self) -> None:
        rows = self._make_mask_rows()
        summary = summarize_suite_rows(rows, nn_mask_key="mask", n_boot=3000, rng_seed=42)

        self.assertEqual(summary["n_games"], 24)
        self.assertEqual(summary["n_seeds"], 12)
        self.assertEqual(summary["n_completed"], 6)
        self.assertAlmostEqual(summary["completion_rate"], 6.0 / 24.0)
        self.assertEqual(summary["horizon"], "T360")
        self.assertIn("T360", summary["by_horizon"])

        # VTS%: 15/24 = 62.5%
        vts = summary["vts"]
        self.assertEqual((vts["wins"], vts["n_games"], vts["n_seeds"]), (15, 24, 12))
        self.assertAlmostEqual(vts["mean"], 15.0 / 24.0)
        self.assertLessEqual(vts["ci_lo"], vts["mean"])
        self.assertGreaterEqual(vts["ci_hi"], vts["mean"])
        self.assertTrue(vts["formatted"].startswith("62.5% ["))

        # Score%: 21/24 = 87.5%
        sc = summary["score"]
        self.assertEqual((sc["wins"], sc["n_games"], sc["n_seeds"]), (21, 24, 12))
        self.assertAlmostEqual(sc["mean"], 21.0 / 24.0)
        self.assertTrue(sc["formatted"].startswith("87.5% ["))

        # Completed-Game True Victory%: strictly 4/6 = 66.7% across 3 seeds (Time & Score/TurnLimit excluded!)
        tv = summary["true_victory"]
        self.assertEqual((tv["wins"], tv["n_games"], tv["n_seeds"]), (4, 6, 3))
        self.assertEqual(tv["total_games"], 24)
        self.assertAlmostEqual(tv["completion_rate"], 0.25)
        self.assertAlmostEqual(tv["mean"], 4.0 / 6.0)
        self.assertTrue(tv["formatted"].startswith("66.7% ["))

        # Victory breakdown records exact counts
        self.assertEqual(summary["victory_breakdown"]["Domination"], 2)
        self.assertEqual(summary["victory_breakdown"]["Space Race"], 2)
        self.assertEqual(summary["victory_breakdown"]["Time"], 2)
        self.assertEqual(summary["victory_breakdown"]["Score/TurnLimit"], 16)

    def test_custom_nn_mask_key_flips_perspective(self) -> None:
        rows = self._make_mask_rows()
        nn_sum = summarize_suite_rows(rows, nn_mask_key="mask", n_boot=2000, rng_seed=42)
        opp_sum = summarize_suite_rows(rows, nn_mask_key="opp_mask", n_boot=2000, rng_seed=42)

        self.assertAlmostEqual(nn_sum["vts"]["mean"] + opp_sum["vts"]["mean"], 1.0)
        self.assertAlmostEqual(nn_sum["score"]["mean"] + opp_sum["score"]["mean"], 1.0)
        self.assertAlmostEqual(nn_sum["true_victory"]["mean"] + opp_sum["true_victory"]["mean"], 1.0)

    def test_zero_completed_games_t200_eval_chains_schema(self) -> None:
        # Matches `eval_chains.parse_game_result` output (no `mask` key, uses `vts_nn_won` / `nn_won`)
        rows = []
        for s in range(10):
            pk = f"s{1000 + s}_pangaea"
            for side in ("e", "o"):
                rows.append(
                    {
                        "seed": 1000 + s,
                        "map": "Pangaea",
                        "pair_key": pk,
                        "side": side,
                        "turns": 200,
                        "nn_won": 1 if s < 8 else 0,
                        "vts_nn_won": 1 if s < 7 else 0,
                        "victory_type": "Score/TurnLimit",
                    }
                )
        summary = summarize_suite_rows(rows, n_boot=2000, rng_seed=42)
        self.assertEqual(summary["horizon"], "T200")
        self.assertEqual(summary["n_games"], 20)
        self.assertEqual(summary["n_seeds"], 10)
        self.assertEqual(summary["n_completed"], 0)
        self.assertAlmostEqual(summary["vts"]["mean"], 0.70)
        self.assertAlmostEqual(summary["score"]["mean"], 0.80)
        self.assertTrue(math.isnan(summary["true_victory"]["mean"]))
        self.assertEqual(summary["true_victory"]["n_games"], 0)
        self.assertEqual(summary["true_victory"]["formatted"], "n/a")

    def test_mixed_t200_and_t360_horizons_and_paired_delta_integration(self) -> None:
        rows_a = []
        rows_b = []
        for s in range(12):
            for turns in (200, 360):
                for mask, nn_pid, opp_pid in ((0x15, 0, 1), (0x2a, 1, 0)):
                    # Baseline A: 50% VTS on T200, 50% on T360; 0 true victories on T200, 4 on T360
                    a_vts = nn_pid if s < 6 else opp_pid
                    b_vts = nn_pid if s < 10 else opp_pid
                    vtype = "Domination" if (turns == 360 and s < 4) else "Score/TurnLimit"
                    rows_a.append(
                        {
                            "seed": 2000 + s,
                            "turns": turns,
                            "mask": mask,
                            "vts_winner": a_vts,
                            "score_winner": a_vts,
                            "winner_pid": a_vts,
                            "victory_type": vtype,
                        }
                    )
                    rows_b.append(
                        {
                            "seed": 2000 + s,
                            "turns": turns,
                            "mask": mask,
                            "vts_winner": b_vts,
                            "score_winner": b_vts,
                            "winner_pid": b_vts,
                            "victory_type": vtype,
                        }
                    )

        sum_a = summarize_suite_rows(rows_a, n_boot=3000, rng_seed=42)
        sum_b = summarize_suite_rows(rows_b, n_boot=3000, rng_seed=42)

        self.assertEqual(sum_a["horizon"], "mixed")
        self.assertEqual(set(sum_a["by_horizon"].keys()), {"T200", "T360"})
        self.assertEqual(sum_a["by_horizon"]["T200"]["n_completed"], 0)
        self.assertEqual(sum_a["by_horizon"]["T360"]["n_completed"], 8)

        # Plug per-horizon seed_outcomes directly into paired_delta_bootstrap_ci
        delta_t360 = paired_delta_bootstrap_ci(
            sum_a["by_horizon"]["T360"]["vts"]["seed_outcomes"],
            sum_b["by_horizon"]["T360"]["vts"]["seed_outcomes"],
            n_boot=3000,
            rng_seed=42,
        )
        self.assertEqual(delta_t360["n_seeds"], 12)
        self.assertAlmostEqual(delta_t360["delta"], (10.0 - 6.0) / 12.0)
        self.assertTrue(delta_t360["significant"])
        self.assertLess(delta_t360["mcnemar_p"], 0.01)

    def test_empty_rows_and_int_victory_id(self) -> None:
        empty = summarize_suite_rows([])
        self.assertEqual(empty["n_games"], 0)
        self.assertEqual(empty["n_completed"], 0)
        self.assertEqual(empty["vts"]["formatted"], "n/a")
        self.assertIsNone(empty["horizon"])

        # Integer victory_id: 0 = Time (not true victory), 2 = Domination (true victory)
        int_rows = [
            {"seed": 1, "mask": 0x15, "vts_winner": 0, "score_winner": 0, "winner_pid": 0, "victory_id": 0},
            {"seed": 2, "mask": 0x15, "vts_winner": 0, "score_winner": 0, "winner_pid": 0, "victory_id": 2},
        ]
        res = summarize_suite_rows(int_rows, n_boot=1000)
        self.assertEqual(res["n_completed"], 1)
        self.assertEqual(res["true_victory"]["n_games"], 1)
        self.assertAlmostEqual(res["true_victory"]["mean"], 1.0)
        self.assertEqual(res["victory_breakdown"], {"Domination": 1, "Time": 1})


if __name__ == "__main__":
    unittest.main(verbosity=2)
