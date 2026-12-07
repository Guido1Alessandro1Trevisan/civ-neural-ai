#!/usr/bin/env python3
"""Unit tests for Counterfactual Ranking Distillation, Adaptive KL & Statistical Gatekeeper."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _PROJECT_ROOT / "src"
_SCRIPTS_ROOT = _PROJECT_ROOT / "scripts"
for _p in (str(_SRC_ROOT), str(_SCRIPTS_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_real_bnw_rl as bnw_rl  # noqa: E402
from civ_ai.civ5.eval.stats_ci import (  # noqa: E402
    benjamini_hochberg_adjust,
    elo_from_winrate,
    exact_mcnemar_pvalue,
    holm_bonferroni_adjust,
    multiple_testing_verdict,
    paired_wld_summary,
)


class TestCounterfactualRankingLoss(unittest.TestCase):
    def test_zero_win_variance_deity_learning_proof(self) -> None:
        """All 4 Deity branches lose (GRPO win/loss adv = 0.0), yet CF ranking strictly raises P(best)."""
        torch.manual_seed(7)
        # Terminal binary outcomes: ALL 4 branches lose on Deity -> zero win variance!
        wins = torch.tensor([0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        grpo_win_adv = (wins - wins.mean()) / (wins.std(unbiased=False) + 1e-6)
        self.assertTrue(torch.allclose(grpo_win_adv, torch.zeros_like(wins)))

        # Continuous 30T composite scores (science + solvency + survival): branch 1 is clearly best.
        scores = torch.tensor([0.15, 0.85, 0.40, 0.25], dtype=torch.float32)
        group_ids = torch.tensor([1001, 1001, 1001, 1001], dtype=torch.long)

        # Policy logits over 5 candidate slots (4 legal branch actions + 1 illegal masked slot)
        logits = torch.zeros((5,), dtype=torch.float32, requires_grad=True)
        cand_mask = torch.tensor([True, True, True, True, False], dtype=torch.bool)
        branch_actions = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        opt = torch.optim.Adam([logits], lr=0.15)

        losses = []
        best_probs = []
        for _ in range(10):
            opt.zero_grad(set_to_none=True)
            lp_all = F.log_softmax(logits.masked_fill(~cand_mask, -1e9), dim=-1)
            branch_lp = lp_all[branch_actions]
            loss = bnw_rl.compute_cf_ranking_loss(
                branch_lp,
                scores,
                group_ids,
                temp=0.25,
                margin=0.0,
            )
            self.assertEqual(loss.dtype, torch.float32)
            self.assertTrue(torch.isfinite(loss).item())

            losses.append(float(loss.item()))
            best_probs.append(float(lp_all[1].exp().item()))

            loss.backward()
            self.assertIsNotNone(logits.grad)
            self.assertTrue(torch.isfinite(logits.grad).all().item())
            # Masked illegal action 4 must receive zero gradient.
            self.assertAlmostEqual(float(logits.grad[4].item()), 0.0, places=7)
            opt.step()

        # Final post-step check
        with torch.no_grad():
            lp_final = F.log_softmax(logits.masked_fill(~cand_mask, -1e9), dim=-1)
            final_loss = float(
                bnw_rl.compute_cf_ranking_loss(
                    lp_final[branch_actions], scores, group_ids, temp=0.25, margin=0.0
                ).item()
            )
            final_best_p = float(lp_final[1].exp().item())
        losses.append(final_loss)
        best_probs.append(final_best_p)

        # Loss decreases strictly monotonically; P(best_branch_action) increases strictly monotonically.
        for i in range(len(losses) - 1):
            self.assertLess(losses[i + 1], losses[i], f"loss did not decrease at step {i}: {losses}")
            self.assertGreater(best_probs[i + 1], best_probs[i], f"P(best) did not rise at step {i}: {best_probs}")
        # Uniform start was 0.25; 10 Adam steps push P(best) well above 0.60 and preserve exact score ranking.
        self.assertGreater(final_best_p, 0.60)
        final_probs = lp_final[branch_actions].exp().tolist()
        self.assertGreater(final_probs[1], final_probs[2])
        self.assertGreater(final_probs[2], final_probs[3])
        self.assertGreater(final_probs[3], final_probs[0])

    def test_analytical_pairwise_bradley_terry_and_margin(self) -> None:
        lp = torch.tensor([-1.2, -0.5, -2.0], dtype=torch.float32, requires_grad=True)
        sc = torch.tensor([0.3, 0.9, 0.1], dtype=torch.float32)
        tau = 0.25
        margin = 0.25
        # Pairs with s_i > s_j + 0.25:
        # (1, 0): ds = 0.6 > 0.25 -> active
        # (1, 2): ds = 0.8 > 0.25 -> active
        # (0, 2): ds = 0.2 <= 0.25 -> filtered out by margin!
        loss = bnw_rl.compute_cf_ranking_loss(lp, sc, temp=tau, margin=margin)

        w10 = 1.0 / (1.0 + math.exp(-0.6 / tau))
        w12 = 1.0 / (1.0 + math.exp(-0.8 / tau))
        l10 = math.log1p(math.exp(-((-0.5) - (-1.2))))
        l12 = math.log1p(math.exp(-((-0.5) - (-2.0))))
        expected = (w10 * l10 + w12 * l12) / (w10 + w12)
        self.assertAlmostEqual(float(loss.item()), expected, places=6)

        # 2D (G=1, K=3) must match 1D identically.
        loss_2d = bnw_rl.compute_cf_ranking_loss(lp.unsqueeze(0), sc.unsqueeze(0), temp=tau, margin=margin)
        self.assertAlmostEqual(float(loss_2d.item()), expected, places=6)

    def test_tie_singleton_masked_nan_safety(self) -> None:
        # 1. Singleton K=1
        lp_1 = torch.tensor([-0.7], dtype=torch.float32, requires_grad=True)
        sc_1 = torch.tensor([0.5], dtype=torch.float32)
        l1 = bnw_rl.compute_cf_ranking_loss(lp_1, sc_1)
        self.assertEqual(float(l1.item()), 0.0)
        l1.backward()
        self.assertTrue(torch.equal(lp_1.grad, torch.zeros_like(lp_1)))

        # 2. All scores tied -> exact 0.0 loss and exact 0.0 grad
        lp_tie = torch.tensor([-0.5, -1.2, -0.9, -2.0], dtype=torch.float32, requires_grad=True)
        sc_tie = torch.tensor([0.42, 0.42, 0.42, 0.42], dtype=torch.float32)
        l_tie = bnw_rl.compute_cf_ranking_loss(lp_tie, sc_tie)
        self.assertEqual(float(l_tie.item()), 0.0)
        l_tie.backward()
        self.assertTrue(torch.equal(lp_tie.grad, torch.zeros_like(lp_tie)))

        # 3. 2D singleton K=1 & all-tied
        lp_2d = torch.tensor([[-0.3], [-1.1]], dtype=torch.float32, requires_grad=True)
        sc_2d = torch.tensor([[0.1], [0.9]], dtype=torch.float32)
        l_2d = bnw_rl.compute_cf_ranking_loss(lp_2d, sc_2d)
        self.assertEqual(float(l_2d.item()), 0.0)
        l_2d.backward()
        self.assertTrue(torch.equal(lp_2d.grad, torch.zeros_like(lp_2d)))

        # 4. Masked-out entries containing NaN/-inf must NOT contaminate loss or gradients!
        lp_raw = torch.tensor([-0.5, -1.5, float("nan"), float("-inf")], dtype=torch.float32, requires_grad=True)
        sc_raw = torch.tensor([0.8, 0.2, 10.0, -10.0], dtype=torch.float32)
        vm = torch.tensor([True, True, False, False], dtype=torch.bool)
        l_mask = bnw_rl.compute_cf_ranking_loss(lp_raw, sc_raw, valid_mask=vm)
        self.assertTrue(torch.isfinite(l_mask).item())
        l_mask.backward()
        self.assertTrue(torch.isfinite(lp_raw.grad[:2]).all().item())
        self.assertEqual(float(lp_raw.grad[2].item()), 0.0)
        self.assertEqual(float(lp_raw.grad[3].item()), 0.0)

        # 5. BF16 input stays strict FP32 output
        lp_bf = torch.tensor([-0.4, -1.1], dtype=torch.bfloat16, requires_grad=True)
        sc_bf = torch.tensor([0.9, 0.1], dtype=torch.bfloat16)
        l_bf = bnw_rl.compute_cf_ranking_loss(lp_bf, sc_bf)
        self.assertEqual(l_bf.dtype, torch.float32)
        self.assertTrue(torch.isfinite(l_bf).item())

    def test_large_batch_chunked_matches_2d_and_grouped_randperm(self) -> None:
        torch.manual_seed(11)
        g_cnt, k = 300, 4  # 1200 > 1024 exercises chunked large-batch path
        lp_2d = torch.randn((g_cnt, k), dtype=torch.float32)
        sc_2d = torch.randn((g_cnt, k), dtype=torch.float32)
        gid_1d = torch.arange(g_cnt, dtype=torch.long).unsqueeze(1).expand(g_cnt, k).reshape(-1)
        loss_2d = bnw_rl.compute_cf_ranking_loss(lp_2d, sc_2d, temp=0.3, margin=0.05)
        loss_1d = bnw_rl.compute_cf_ranking_loss(lp_2d.reshape(-1), sc_2d.reshape(-1), gid_1d, temp=0.3, margin=0.05)
        self.assertAlmostEqual(float(loss_1d.item()), float(loss_2d.item()), places=5)

        perm = bnw_rl._grouped_randperm(gid_1d)
        self.assertEqual(int(perm.numel()), g_cnt * k)
        self.assertTrue(torch.equal(torch.sort(perm).values, torch.arange(g_cnt * k)))
        # Every group must appear as a single contiguous run of length k.
        reordered_g = gid_1d[perm]
        uniq, counts = torch.unique_consecutive(reordered_g, return_counts=True)
        self.assertEqual(int(uniq.numel()), g_cnt)
        self.assertTrue(bool((counts == k).all().item()))


class TestAdaptiveKLController(unittest.TestCase):
    def test_scale_up_down_deadband_and_bounds(self) -> None:
        ctrl = bnw_rl.AdaptiveKLController(init_beta=0.25, target_kl=0.02, kl_min=0.02, kl_max=1.0)
        self.assertAlmostEqual(ctrl.beta, 0.25)

        # Deadband: 0.02 / 1.5 = 0.01333.. <= 0.02 <= 0.03 -> unchanged
        self.assertAlmostEqual(ctrl.update(0.02), 0.25)

        # High KL (> 1.5 * 0.02 = 0.03) -> scales up by 1.5x
        self.assertAlmostEqual(ctrl.update(0.04), 0.375)
        self.assertAlmostEqual(ctrl.update(0.05), 0.5625)
        self.assertAlmostEqual(ctrl.update(0.05), 0.84375)
        # Hits kl_max = 1.0 ceiling cleanly
        self.assertAlmostEqual(ctrl.update(0.05), 1.0)
        self.assertAlmostEqual(ctrl.update(0.10), 1.0)

        # Low KL (< 0.02 / 1.5 = 0.01333..) -> scales down by 1/1.5
        b1 = ctrl.update(0.005)
        self.assertAlmostEqual(b1, 1.0 / 1.5, places=8)
        for _ in range(20):
            ctrl.update(0.001)
        # Hits kl_min = 0.02 floor cleanly
        self.assertAlmostEqual(ctrl.beta, 0.02)

        # Non-finite measured KL is ignored safely
        self.assertAlmostEqual(ctrl.update(float("nan")), 0.02)
        self.assertAlmostEqual(ctrl.update(float("inf")), 0.02)

    def test_invalid_controller_params(self) -> None:
        with self.assertRaises(ValueError):
            bnw_rl.AdaptiveKLController(0.25, target_kl=0.0)
        with self.assertRaises(ValueError):
            bnw_rl.AdaptiveKLController(0.25, kl_min=0.5, kl_max=0.2)
        with self.assertRaises(ValueError):
            bnw_rl.AdaptiveKLController(0.25, factor=1.0)


class TestStatisticalGatekeeper(unittest.TestCase):
    def test_paired_wld_summary_9_2_7_analytical(self) -> None:
        res = paired_wld_summary(wins=9, losses=2, draws=7, n_boot=4000, seed=42)
        self.assertEqual(res["n_total"], 18)
        self.assertEqual(res["n_decisive"], 11)
        self.assertAlmostEqual(res["win_score"], 12.5 / 18.0, places=12)
        self.assertAlmostEqual(res["decisive_win_rate"], 9.0 / 11.0, places=12)
        self.assertAlmostEqual(res["score_delta"], 7.0 / 36.0, places=12)
        self.assertAlmostEqual(res["net_delta"], 7.0 / 18.0, places=12)

        # Exact two-sided McNemar on (9, 2): 2 * (C(11,0)+C(11,1)+C(11,2)) / 2^11 = 134 / 2048 = 0.0654296875
        expected_p = 134.0 / 2048.0
        self.assertAlmostEqual(res["mcnemar_p"], expected_p, places=12)
        self.assertAlmostEqual(res["mcnemar_p"], exact_mcnemar_pvalue(9, 2), places=12)

        expected_elo = 400.0 * math.log10((12.5 / 18.0) / (5.5 / 18.0))
        self.assertAlmostEqual(res["elo_delta"], expected_elo, places=9)
        self.assertLessEqual(res["score_delta_ci_lo"], res["score_delta"])
        self.assertGreaterEqual(res["score_delta_ci_hi"], res["score_delta"])
        self.assertLessEqual(res["elo_ci_lo"], res["elo_delta"])
        self.assertGreaterEqual(res["elo_ci_hi"], res["elo_delta"])
        self.assertAlmostEqual(res["elo_ci_lo"], elo_from_winrate(res["win_score_ci_lo"]), places=9)
        self.assertAlmostEqual(res["elo_ci_hi"], elo_from_winrate(res["win_score_ci_hi"]), places=9)

        # Reproducible with same seed
        res2 = paired_wld_summary(wins=9, losses=2, draws=7, n_boot=4000, seed=42)
        self.assertEqual(res, res2)

    def test_paired_wld_summary_20_8_8_analytical(self) -> None:
        res = paired_wld_summary(wins=20, losses=8, draws=8, n_boot=4000, seed=42)
        self.assertEqual(res["n_total"], 36)
        self.assertEqual(res["n_decisive"], 28)
        self.assertAlmostEqual(res["win_score"], 2.0 / 3.0, places=12)
        self.assertAlmostEqual(res["decisive_win_rate"], 20.0 / 28.0, places=12)
        self.assertAlmostEqual(res["score_delta"], 1.0 / 6.0, places=12)
        self.assertAlmostEqual(res["net_delta"], 1.0 / 3.0, places=12)

        # Exact McNemar on (20, 8): 2 * sum_{i=0..8} C(28, i) / 2^28 = 9582646 / 268435456
        expected_p = (2 * sum(math.comb(28, i) for i in range(9))) / (1 << 28)
        self.assertAlmostEqual(res["mcnemar_p"], expected_p, places=12)
        self.assertLess(res["mcnemar_p"], 0.05)

        expected_elo = 400.0 * math.log10(2.0)
        self.assertAlmostEqual(res["elo_delta"], expected_elo, places=9)
        self.assertGreater(res["score_delta_ci_lo"], 0.0)
        self.assertGreater(res["elo_ci_lo"], 0.0)
        self.assertTrue(res["significant"])

    def test_paired_wld_edge_cases(self) -> None:
        empty = paired_wld_summary(0, 0, 0)
        self.assertEqual(empty["n_total"], 0)
        self.assertTrue(math.isnan(empty["win_score"]))
        self.assertEqual(empty["mcnemar_p"], 1.0)
        self.assertFalse(empty["significant"])

        all_draws = paired_wld_summary(0, 0, 12)
        self.assertAlmostEqual(all_draws["win_score"], 0.5)
        self.assertTrue(math.isnan(all_draws["decisive_win_rate"]))
        self.assertAlmostEqual(all_draws["score_delta"], 0.0)
        self.assertAlmostEqual(all_draws["elo_delta"], 0.0)
        self.assertEqual(all_draws["mcnemar_p"], 1.0)
        self.assertFalse(all_draws["significant"])

        with self.assertRaises(ValueError):
            paired_wld_summary(-1, 2, 3)

    def test_holm_bonferroni_exact_analytical(self) -> None:
        # Textbook example verifying step-down monotonicity & order preservation:
        # Sorted: [0.01, 0.03, 0.04, 0.20] * [4, 3, 2, 1] = [0.04, 0.09, 0.08, 0.20]
        # Cummax: [0.04, 0.09, 0.09, 0.20] -> original order [0.09, 0.04, 0.09, 0.20]
        adj = holm_bonferroni_adjust([0.04, 0.01, 0.03, 0.20])
        expected = [0.09, 0.04, 0.09, 0.20]
        for got, exp in zip(adj, expected):
            self.assertAlmostEqual(got, exp, places=12)

        # Capping at 1.0 across M=20 candidates when best raw_p = 0.065
        ps_20 = [0.065] + [0.40] * 19
        adj_20 = holm_bonferroni_adjust(ps_20)
        self.assertEqual(adj_20[0], 1.0)
        self.assertTrue(all(x == 1.0 for x in adj_20))

        self.assertEqual(holm_bonferroni_adjust([]), [])
        self.assertAlmostEqual(holm_bonferroni_adjust([0.03])[0], 0.03)
        with self.assertRaises(ValueError):
            holm_bonferroni_adjust([0.05, 1.2])

    def test_benjamini_hochberg_exact_analytical(self) -> None:
        # Sorted: [0.01, 0.03, 0.04, 0.20] * [4/1, 4/2, 4/3, 4/4] = [0.04, 0.06, 0.053333..., 0.20]
        # Reverse cummin: [0.04, 0.053333..., 0.053333..., 0.20]
        # Original order: [0.053333..., 0.04, 0.053333..., 0.20]
        raw = [0.04, 0.01, 0.03, 0.20]
        q = benjamini_hochberg_adjust(raw)
        expected = [4.0 / 75.0, 0.04, 4.0 / 75.0, 0.20]
        for got, exp in zip(q, expected):
            self.assertAlmostEqual(got, exp, places=12)

        # Fundamental dominance invariant: q_BH <= p_Holm component-wise
        holm = holm_bonferroni_adjust(raw)
        for qb, ph in zip(q, holm):
            self.assertLessEqual(qb, ph + 1e-15)

        self.assertEqual(benjamini_hochberg_adjust([]), [])
        self.assertAlmostEqual(benjamini_hochberg_adjust([0.03])[0], 0.03)
        with self.assertRaises(ValueError):
            benjamini_hochberg_adjust([-0.01])

    def test_multiple_testing_verdict_screening_gate(self) -> None:
        # Case 1: Screened p = 0.065 across 20 candidates (e.g. W=9, L=2, D=7) -> NOT_SIGNIFICANT
        v1 = multiple_testing_verdict(0.0654296875, n_screened=20, alpha=0.05)
        self.assertFalse(v1["raw_significant"])
        self.assertFalse(v1["bonferroni_significant"])
        self.assertFalse(v1["holm_significant"])
        self.assertFalse(v1["confirmed"])
        self.assertEqual(v1["bonferroni_p"], 1.0)
        self.assertEqual(v1["holm_p"], 1.0)
        self.assertEqual(v1["verdict"], "NOT_SIGNIFICANT")

        # Case 2: Raw significant (W=20, L=8, D=8 -> p=0.0357) screened across 20 candidates -> RAW_ONLY_UNCONFIRMED
        p_20_8 = exact_mcnemar_pvalue(20, 8)
        v2 = multiple_testing_verdict(p_20_8, n_screened=20, alpha=0.05)
        self.assertTrue(v2["raw_significant"])
        self.assertFalse(v2["bonferroni_significant"])
        self.assertFalse(v2["confirmed"])
        self.assertAlmostEqual(v2["bonferroni_p"], min(1.0, 20.0 * p_20_8), places=12)
        self.assertEqual(v2["verdict"], "RAW_ONLY_UNCONFIRMED")

        # Case 3: Strongly confirmed after screening 20 candidates (p = 0.001 -> adj = 0.02 < 0.05)
        v3 = multiple_testing_verdict(0.001, n_screened=20, alpha=0.05)
        self.assertTrue(v3["raw_significant"])
        self.assertTrue(v3["bonferroni_significant"])
        self.assertTrue(v3["holm_significant"])
        self.assertTrue(v3["confirmed"])
        self.assertAlmostEqual(v3["bonferroni_p"], 0.02, places=12)
        self.assertAlmostEqual(v3["holm_p"], 0.02, places=12)
        self.assertEqual(v3["verdict"], "CONFIRMED")

        # Case 4: Single pre-registered test (n_screened=1) with p=0.0357 -> CONFIRMED
        v4 = multiple_testing_verdict(p_20_8, n_screened=1, alpha=0.05)
        self.assertTrue(v4["confirmed"])
        self.assertEqual(v4["verdict"], "CONFIRMED")

        with self.assertRaises(ValueError):
            multiple_testing_verdict(0.05, n_screened=0)
        with self.assertRaises(ValueError):
            multiple_testing_verdict(0.05, n_screened=5, rank=6)


if __name__ == "__main__":
    unittest.main()
