#!/usr/bin/env python3
"""Unit tests for right-censored `capital_captured_within_20t` auxiliary head & trainer wiring."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _PROJECT_ROOT / "src"
_SCRIPTS_ROOT = _PROJECT_ROOT / "scripts"
for _p in (str(_SRC_ROOT), str(_SCRIPTS_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_real_bnw_rl as bnw_rl  # noqa: E402
from civ_ai.civ5.models.pure_civformer import (  # noqa: E402
    D_ACT_IN,
    D_CAND_IN,
    D_MEM,
    D_WORLD_IN,
    L_WORLD,
    N_SUBSYSTEMS,
    N_VERBS,
    PureCivFormer,
    export_cvfc_binary,
    load_cvfc_binary,
)


def _make_dummy_inputs(batch_size: int = 4, k_cands: int = 6, seed: int = 0) -> dict:
    gen = torch.Generator().manual_seed(seed)
    B, K = batch_size, k_cands
    world_feat = torch.randn(B, L_WORLD, D_WORLD_IN, generator=gen)
    world_type = torch.randint(0, 11, (B, L_WORLD), generator=gen)
    world_mask = torch.ones(B, L_WORLD, dtype=torch.bool)
    world_mask[:, 48:] = False
    world_hex_qr = torch.randint(0, 20, (B, L_WORLD, 2), generator=gen)
    world_hex_qr[:, :3, :] = -1
    world_rel = torch.randint(0, 4, (B, L_WORLD, L_WORLD), generator=gen)
    mem_prev = torch.randn(B, D_MEM, generator=gen) * 0.1
    act_feat = torch.randn(B, D_ACT_IN, generator=gen)
    act_qr = torch.randint(0, 20, (B, 2), generator=gen)
    sub_id = torch.randint(0, N_SUBSYSTEMS, (B,), generator=gen)
    cand_feat = torch.randn(B, K, D_CAND_IN, generator=gen)
    cand_verb = torch.randint(0, N_VERBS, (B, K), generator=gen)
    cand_ptr = torch.randint(-1, L_WORLD, (B, K), generator=gen)
    cand_rel_qr = torch.randint(-4, 5, (B, K, 2), generator=gen)
    cand_mask = torch.ones(B, K, dtype=torch.bool)
    cand_mask[:, -1] = False
    return {
        "world_feat": world_feat,
        "world_type": world_type,
        "world_mask": world_mask,
        "world_hex_qr": world_hex_qr,
        "world_rel": world_rel,
        "mem_prev": mem_prev,
        "act_feat": act_feat,
        "act_qr": act_qr,
        "sub_id": sub_id,
        "cand_feat": cand_feat,
        "cand_verb": cand_verb,
        "cand_ptr": cand_ptr,
        "cand_rel_qr": cand_rel_qr,
        "cand_mask": cand_mask,
    }


class TestCapitalCapturedWithin20TLabels(unittest.TestCase):
    def test_right_censoring_8_turn_cutoff_never_labeled_zero(self) -> None:
        # Replay cuts off at turn 108 with NO capital capture.
        # t=88 -> 88+20=108 <= 108 -> valid=True, label=0.0
        # t=89 -> 89+20=109 > 108  -> valid=False, label=-1.0 (right-censored!)
        # t=100 (8 turns before cutoff!) -> valid=False, label=-1.0 (NEVER 0.0!)
        turns = [50, 88, 89, 100, 108]
        labels, valid = bnw_rl.compute_capital_captured_within_20t_labels(
            turns,
            max_observed_turn=108,
            capital_capture_turns=[],
            horizon=20,
        )
        self.assertEqual(labels.dtype, np.float32)
        self.assertEqual(valid.dtype, np.bool_)
        self.assertEqual(valid.tolist(), [True, True, False, False, False])
        self.assertEqual(labels.tolist(), [0.0, 0.0, -1.0, -1.0, -1.0])

    def test_exact_horizon_boundaries_t_plus_1_t_plus_20_t_plus_21(self) -> None:
        # Capital captured at turn 120; episode observed through turn 130.
        # t=99  -> capture at t+21 (outside (99, 119]), max_obs=130 >= 119 -> label=0.0, valid=True
        # t=100 -> capture at t+20 (inside (100, 120])                      -> label=1.0, valid=True
        # t=119 -> capture at t+1  (inside (119, 139], even though 130<139!) -> label=1.0, valid=True
        # t=120 -> capture occurred at turn 120, capital already lost        -> label=-1.0, valid=False
        # t=125 -> already lost capital                                      -> label=-1.0, valid=False
        turns = [99, 100, 110, 119, 120, 125]
        labels, valid = bnw_rl.compute_capital_captured_within_20t_labels(
            turns,
            max_observed_turn=130,
            capital_capture_turns=[120],
            horizon=20,
        )
        self.assertEqual(valid.tolist(), [True, True, True, True, False, False])
        self.assertEqual(labels.tolist(), [0.0, 1.0, 1.0, 1.0, -1.0, -1.0])

    def test_capture_before_cutoff_is_positive_even_when_cutoff_within_horizon(self) -> None:
        # Replay ends at turn 105 because capital fell at turn 105.
        # At t=100, t+20=120 > max_observed_turn=105, BUT capture at 105 was observed in (100, 120]!
        turns = [84, 85, 100, 104, 105]
        labels, valid = bnw_rl.compute_capital_captured_within_20t_labels(
            turns,
            max_observed_turn=105,
            capital_capture_turns=[105],
            horizon=20,
        )
        # t=84: 84+20=104 < 105 and 105 >= 104 -> 0.0, True
        # t=85: capture at 105 = t+20 -> 1.0, True
        # t=100: capture at 105 in (100, 120] -> 1.0, True
        # t=104: capture at 105 = t+1 -> 1.0, True
        # t=105: capital already lost -> -1.0, False
        self.assertEqual(valid.tolist(), [True, True, True, True, False])
        self.assertEqual(labels.tolist(), [0.0, 1.0, 1.0, 1.0, -1.0])

    def test_already_lost_capital_and_explicit_held_mask(self) -> None:
        # Seat does not hold its capital from the start (initial_capital_held=False)
        labels_init, valid_init = bnw_rl.compute_capital_captured_within_20t_labels(
            [10, 20, 30],
            max_observed_turn=100,
            capital_capture_turns=[25],
            initial_capital_held=False,
            horizon=20,
        )
        self.assertEqual(valid_init.tolist(), [False, False, False])
        self.assertEqual(labels_init.tolist(), [-1.0, -1.0, -1.0])

        # Explicit per-step held mask overrides: even if t_cap=60 is within 20T of t=50,
        # if held[t=50] is False, label MUST be UNKNOWN (-1.0, False).
        # Also verify strict t < t_cap (capture at exact turn t=60 does NOT count as future capture).
        turns = [40, 50, 60]
        held = [True, False, True]
        labels_exp, valid_exp = bnw_rl.compute_capital_captured_within_20t_labels(
            turns,
            max_observed_turn=100,
            capital_capture_turns=[60],
            capital_held_by_turn=held,
            horizon=20,
        )
        self.assertEqual(valid_exp.tolist(), [True, False, True])
        self.assertEqual(labels_exp.tolist(), [1.0, -1.0, 0.0])

    def test_recaptured_capital_timeline_single_and_double_capture(self) -> None:
        # Case 1: Lost at T50, recaptured at T70, captured AGAIN at T85; max_obs=120.
        turns = [29, 30, 49, 50, 60, 69, 70, 84, 85, 95]
        labels, valid = bnw_rl.compute_capital_captured_within_20t_labels(
            turns,
            max_observed_turn=120,
            capital_capture_turns=[50, 85],
            capital_recapture_turns=[70],
            horizon=20,
        )
        # t=29: held=True, cap 50 is t+21, max_obs>=49 -> (0.0, True)
        # t=30: held=True, cap 50 is t+20             -> (1.0, True)
        # t=49: held=True, cap 50 is t+1              -> (1.0, True)
        # t=50..69: held=False (lost at 50, not recaptured until 70) -> (-1.0, False)
        # t=70: held=True (recaptured!), cap 85 in (70, 90] -> (1.0, True)
        # t=84: held=True, cap 85 is t+1                    -> (1.0, True)
        # t=85, 95: held=False (captured again at 85)       -> (-1.0, False)
        self.assertEqual(
            valid.tolist(),
            [True, True, True, False, False, False, True, True, False, False],
        )
        self.assertEqual(
            labels.tolist(),
            [0.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0],
        )

        # Case 2: Lost at T50, recaptured at T70, NEVER captured again; max_obs=95.
        # t=70 -> 70+20=90 <= 95 -> (0.0, True)
        # t=75 -> 75+20=95 <= 95 -> (0.0, True)
        # t=76 -> 76+20=96 > 95  -> (-1.0, False) right-censored!
        turns2 = [45, 55, 70, 75, 76, 90]
        labels2, valid2 = bnw_rl.compute_capital_captured_within_20t_labels(
            turns2,
            max_observed_turn=95,
            capital_capture_turns=[50],
            capital_recapture_turns=[70],
            horizon=20,
        )
        self.assertEqual(valid2.tolist(), [True, False, True, True, False, False])
        self.assertEqual(labels2.tolist(), [1.0, -1.0, 0.0, 0.0, -1.0, -1.0])

        # Case 3: Multi-seat episode with unsorted duplicate turns
        seats = [0, 1, 0, 1, 0]
        m_turns = [40, 40, 95, 95, 40]
        m_labels, m_valid = bnw_rl.compute_capital_captured_within_20t_labels(
            m_turns,
            seats=seats,
            max_observed_turn=105,
            capital_capture_turns={0: [55], 1: []},
            horizon=20,
        )
        # seat 0 t=40 -> cap 55 in (40,60] -> (1.0, True)
        # seat 1 t=40 -> no cap, 105>=60   -> (0.0, True)
        # seat 0 t=95 -> already lost at 55 -> (-1.0, False)
        # seat 1 t=95 -> no cap, 105<115   -> (-1.0, False) right-censored
        # seat 0 t=40 (duplicate)          -> (1.0, True)
        self.assertEqual(m_valid.tolist(), [True, True, False, False, True])
        self.assertEqual(m_labels.tolist(), [1.0, 0.0, -1.0, -1.0, 1.0])

    def test_extract_capital_events_from_csvs_and_resolve_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sum_csv = Path(tmp) / "summary.csv"
            ev_csv = Path(tmp) / "events.csv"
            sum_csv.write_text(
                "turn,player,cities,alive\n"
                "10,0,2,1\n"
                "50,0,1,1\n"
                "70,0,2,1\n"
                "100,0,2,1\n",
                encoding="utf-8",
            )
            ev_csv.write_text(
                "turn,type,a,b,detail\n"
                "50,city_captured,2,0,city=Washington capital=1\n"
                "70,city_captured,0,2,city=Washington capital=1 orig_owner=0\n",
                encoding="utf-8",
            )
            ev = bnw_rl.extract_capital_events_from_game(sum_csv, ev_csv, seat=0)
            self.assertEqual(ev["max_observed_turn"], 100)
            self.assertEqual(ev["capital_capture_turns"], [50])
            self.assertEqual(ev["capital_recapture_turns"], [70])

            # resolve_cap_risk_targets_from_batch on trajectory metadata
            batch_meta = {
                "turn": np.array([35, 55, 75, 85], dtype=np.int16),
                "max_observed_turn": np.array([100, 100, 100, 100], dtype=np.int16),
                "capital_capture_turn": np.array([50, 50, 50, 50], dtype=np.int16),
                "capital_recapture_turn": np.array([70, 70, 70, 70], dtype=np.int16),
                "seed": np.array([1, 1, 1, 1], dtype=np.int32),
            }
            lbl, val = bnw_rl.resolve_cap_risk_targets_from_batch(batch_meta, horizon=20)
            self.assertEqual(val.tolist(), [True, False, True, False])
            self.assertEqual(lbl.tolist(), [1.0, -1.0, 0.0, -1.0])


class TestPureCivFormerCapRiskHeadAndExportInvariants(unittest.TestCase):
    def test_forward_returns_cap_risk_logit_and_backprop_updates_trunk_and_head(self) -> None:
        torch.manual_seed(7)
        model = PureCivFormer()
        inp = _make_dummy_inputs(batch_size=4, k_cands=6, seed=13)

        # Full forward with_training_heads=True returns cap_risk_20t_logit [B]
        out = model(**inp, map_w=64, with_training_heads=True)
        self.assertIn("cap_risk_20t_logit", out)
        self.assertEqual(tuple(out["cap_risk_20t_logit"].shape), (4,))
        self.assertTrue(torch.isfinite(out["cap_risk_20t_logit"]).all().item())

        # rl_critic_only=True with include_cap_risk=True also returns cap_risk_20t_logit [B]
        H_w, mem_n, _ = model.encode_world(
            inp["world_feat"], inp["world_type"], inp["world_mask"],
            inp["world_hex_qr"], inp["world_rel"], inp["mem_prev"], map_w=64,
        )
        cr_only = model.compute_critic_and_aux(H_w, inp["world_mask"], mem_n, rl_critic_only=True)
        self.assertNotIn("cap_risk_20t_logit", cr_only)
        cr_with = model.compute_critic_and_aux(
            H_w, inp["world_mask"], mem_n, rl_critic_only=True, include_cap_risk=True
        )
        self.assertIn("cap_risk_20t_logit", cr_with)
        self.assertEqual(tuple(cr_with["cap_risk_20t_logit"].shape), (4,))

        # Backprop from cap_risk_20t_logit alone updates cap_risk_20t_head, aux_trunk, AND world encoder!
        model.zero_grad(set_to_none=True)
        labels = torch.tensor([1.0, 0.0, -1.0, 1.0], dtype=torch.float32)
        valid = torch.tensor([True, True, False, True], dtype=torch.bool)
        loss = bnw_rl.compute_masked_cap_risk_bce_loss(cr_with["cap_risk_20t_logit"], labels, valid)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()

        head_w_grad = model.training_heads.cap_risk_20t_head.weight.grad
        head_b_grad = model.training_heads.cap_risk_20t_head.bias.grad
        aux_trunk_grad = model.training_heads.aux_trunk[0].weight.grad
        world_qkv_grad = model.world_blocks[0].qkv.weight.grad
        self.assertIsNotNone(head_w_grad)
        self.assertIsNotNone(head_b_grad)
        self.assertIsNotNone(aux_trunk_grad)
        self.assertIsNotNone(world_qkv_grad)
        self.assertGreater(float(head_w_grad.abs().sum().item()), 0.0)
        self.assertGreater(float(aux_trunk_grad.abs().sum().item()), 0.0)
        self.assertGreater(float(world_qkv_grad.abs().sum().item()), 0.0)

    def test_cvfc_export_byte_for_byte_unaffected_and_old_ckpt_compat(self) -> None:
        torch.manual_seed(19)
        model = PureCivFormer()

        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "m1.cvfc"
            p2 = Path(tmp) / "m2.cvfc"
            meta1 = export_cvfc_binary(model, p1)

            # Mutate cap_risk_20t_head weights drastically (even to huge values) -> .cvfc MUST be byte-identical!
            with torch.no_grad():
                model.training_heads.cap_risk_20t_head.weight.fill_(123.456)
                model.training_heads.cap_risk_20t_head.bias.fill_(-78.9)
            meta2 = export_cvfc_binary(model, p2)

            self.assertEqual(meta1["total_floats"], meta2["total_floats"])
            self.assertEqual(meta1["total_bytes"], meta2["total_bytes"])
            self.assertEqual(p1.read_bytes(), p2.read_bytes())

            # Verify iter_inference_tensors never includes cap_risk_20t_head
            inf_names = [n for n, _ in model.iter_inference_tensors()]
            self.assertFalse(any("cap_risk_20t" in n for n in inf_names))

            # Loading old .cvfc cleanly initializes cap_risk_20t_head (finite, not 123.456!)
            reloaded = load_cvfc_binary(p1)
            self.assertIsInstance(reloaded, PureCivFormer)
            self.assertTrue(torch.isfinite(reloaded.training_heads.cap_risk_20t_head.weight).all().item())
            self.assertTrue(torch.isfinite(reloaded.training_heads.cap_risk_20t_head.bias).all().item())
            self.assertLess(
                float(reloaded.training_heads.cap_risk_20t_head.weight.abs().max().item()),
                10.0,
            )

            # Backward compatibility with pre-cap_risk_20t `.pt` state_dict under strict=True!
            legacy_sd = {
                k: v.clone()
                for k, v in model.state_dict().items()
                if "cap_risk_20t_head" not in k
            }
            fresh = PureCivFormer()
            orig_w = fresh.training_heads.cap_risk_20t_head.weight.detach().clone()
            orig_b = fresh.training_heads.cap_risk_20t_head.bias.detach().clone()
            incompat = fresh.load_state_dict(legacy_sd, strict=True)
            self.assertEqual(len(incompat.missing_keys), 0)
            self.assertEqual(len(incompat.unexpected_keys), 0)
            # Cleanly preserved initialized cap_risk_20t_head while loading all other weights!
            self.assertTrue(torch.equal(fresh.training_heads.cap_risk_20t_head.weight, orig_w))
            self.assertTrue(torch.equal(fresh.training_heads.cap_risk_20t_head.bias, orig_b))
            self.assertTrue(torch.equal(fresh.world_in_fc1.weight, model.world_in_fc1.weight))
            # Original caller dict was NOT mutated
            self.assertNotIn("training_heads.cap_risk_20t_head.weight", legacy_sd)


class TestBinaryCalibrationMetricsAndMaskedLoss(unittest.TestCase):
    def test_analytical_auroc_brier_bce_and_ties(self) -> None:
        # 4 valid rows + 2 censored rows (including sentinel -1.0 and NaN)
        probs = np.array([0.1, 0.4, 0.4, 0.9, 0.99, 0.01], dtype=np.float64)
        labels = np.array([0.0, 1.0, 0.0, 1.0, -1.0, float("nan")], dtype=np.float64)
        valid = np.array([True, True, True, True, False, False], dtype=np.bool_)

        m = bnw_rl.compute_binary_calibration_metrics(probs, labels, valid)
        self.assertEqual(m["n_valid"], 4)
        self.assertEqual(m["n_censored"], 2)
        self.assertAlmostEqual(m["pos_rate"], 0.5, places=12)

        # Analytical Brier over valid rows: ((0.1-0)^2 + (0.4-1)^2 + (0.4-0)^2 + (0.9-1)^2) / 4
        # = (0.01 + 0.36 + 0.16 + 0.01) / 4 = 0.54 / 4 = 0.135
        self.assertAlmostEqual(m["brier"], 0.135, places=12)

        # Analytical tie-aware AUROC:
        # Positives: {0.4, 0.9}; Negatives: {0.1, 0.4}
        # Pairs: (0.4>0.1)=1, (0.4==0.4)=0.5, (0.9>0.1)=1, (0.9>0.4)=1 -> 3.5 / 4 = 0.875
        self.assertAlmostEqual(m["auroc"], 0.875, places=12)

        # Analytical BCE over valid rows:
        exp_bce = -(
            math.log(0.9) + math.log(0.4) + math.log(0.6) + math.log(0.9)
        ) / 4.0
        self.assertAlmostEqual(m["bce"], exp_bce, places=10)

        # Perfect separation -> AUROC = 1.0; inverted -> AUROC = 0.0; all tied -> AUROC = 0.5
        self.assertAlmostEqual(
            bnw_rl.compute_binary_calibration_metrics([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])["auroc"],
            1.0,
            places=12,
        )
        self.assertAlmostEqual(
            bnw_rl.compute_binary_calibration_metrics([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1])["auroc"],
            0.0,
            places=12,
        )
        self.assertAlmostEqual(
            bnw_rl.compute_binary_calibration_metrics([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1])["auroc"],
            0.5,
            places=12,
        )

        # Single-class valid subset -> AUROC is NaN, Brier & BCE still finite
        m_single = bnw_rl.compute_binary_calibration_metrics([0.2, 0.3], [0.0, 0.0], [True, True])
        self.assertTrue(math.isnan(m_single["auroc"]))
        self.assertAlmostEqual(m_single["brier"], (0.04 + 0.09) / 2.0, places=12)
        self.assertEqual(m_single["n_valid"], 2)
        self.assertEqual(m_single["n_censored"], 0)

        # Zero valid rows -> n_valid=0, n_censored=3, float stats NaN
        m_empty = bnw_rl.compute_binary_calibration_metrics(
            [0.2, 0.5, 0.8], [-1.0, -1.0, float("nan")], [False, False, False]
        )
        self.assertEqual(m_empty["n_valid"], 0)
        self.assertEqual(m_empty["n_censored"], 3)
        self.assertTrue(math.isnan(m_empty["auroc"]))
        self.assertTrue(math.isnan(m_empty["brier"]))

    def test_masked_bce_ignores_censored_sentinel_and_nan_with_zero_grad(self) -> None:
        logits = torch.tensor([0.8, -0.5, 1.2, -2.0, 3.5], dtype=torch.float32, requires_grad=True)
        labels = torch.tensor([1.0, 0.0, -1.0, float("nan"), float("inf")], dtype=torch.float32)
        valid = torch.tensor([True, True, False, False, False], dtype=torch.bool)

        loss = bnw_rl.compute_masked_cap_risk_bce_loss(logits, labels, valid)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss).item())

        # Must match pure BCE on the first 2 valid entries exactly
        expected = torch.nn.functional.binary_cross_entropy_with_logits(
            logits[:2].detach(), labels[:2]
        )
        self.assertAlmostEqual(float(loss.item()), float(expected.item()), places=6)

        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all().item())
        # Valid entries get non-zero gradients; censored / NaN / Inf entries get EXACT 0.0 gradient!
        self.assertNotEqual(float(logits.grad[0].item()), 0.0)
        self.assertNotEqual(float(logits.grad[1].item()), 0.0)
        self.assertEqual(float(logits.grad[2].item()), 0.0)
        self.assertEqual(float(logits.grad[3].item()), 0.0)
        self.assertEqual(float(logits.grad[4].item()), 0.0)

        # All-censored batch -> exact 0.0 loss and exact 0.0 gradient (zero NaN!)
        lg_all = torch.tensor([0.3, -0.7, 1.1], dtype=torch.float32, requires_grad=True)
        lb_all = torch.tensor([-1.0, float("nan"), -1.0], dtype=torch.float32)
        vm_all = torch.tensor([False, False, False], dtype=torch.bool)
        loss_all = bnw_rl.compute_masked_cap_risk_bce_loss(lg_all, lb_all, vm_all)
        self.assertEqual(float(loss_all.item()), 0.0)
        loss_all.backward()
        self.assertTrue(torch.equal(lg_all.grad, torch.zeros_like(lg_all)))

        # BF16 input keeps strict FP32 output
        lg_bf = torch.tensor([0.5, -0.5], dtype=torch.bfloat16, requires_grad=True)
        loss_bf = bnw_rl.compute_masked_cap_risk_bce_loss(
            lg_bf, torch.tensor([1.0, 0.0]), torch.tensor([True, True])
        )
        self.assertEqual(loss_bf.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss_bf).item())


class TestCmdTrainCapRiskWiring(unittest.TestCase):
    def _write_tiny_batch_npz(self, path: Path, n: int = 16, k: int = 4) -> None:
        rng = np.random.default_rng(42)
        world_mask = np.ones((n, L_WORLD), dtype=np.bool_)
        world_mask[:, 20:] = False
        cand_mask = np.ones((n, k), dtype=np.bool_)
        cand_mask[:, -1] = False
        # 12 valid rows (6 pos, 6 neg) + 4 censored rows (-1.0, False)
        cap_lbl = np.array(([1.0] * 6) + ([0.0] * 6) + ([-1.0] * (n - 12)), dtype=np.float32)
        cap_val = np.array(([True] * 12) + ([False] * (n - 12)), dtype=np.bool_)
        np.savez(
            path,
            world_feat=rng.normal(0.0, 0.2, size=(n, L_WORLD, D_WORLD_IN)).astype(np.float16),
            world_type=rng.integers(0, 11, size=(n, L_WORLD), dtype=np.uint8),
            world_mask=world_mask,
            world_hex_qr=rng.integers(0, 16, size=(n, L_WORLD, 2), dtype=np.int16),
            world_rel_packed=np.zeros((n, 1024), dtype=np.uint8),
            mem_prev=np.zeros((n, D_MEM), dtype=np.float16),
            act_feat=rng.normal(0.0, 0.2, size=(n, D_ACT_IN)).astype(np.float16),
            act_qr=rng.integers(0, 16, size=(n, 2), dtype=np.int16),
            sub_id=rng.integers(0, N_SUBSYSTEMS, size=(n,), dtype=np.uint8),
            cand_feat=rng.normal(0.0, 0.2, size=(n, k, D_CAND_IN)).astype(np.float16),
            cand_verb=rng.integers(0, N_VERBS, size=(n, k), dtype=np.uint8),
            cand_ptr=np.full((n, k), -1, dtype=np.int8),
            cand_rel_qr=np.zeros((n, k, 2), dtype=np.int16),
            cand_mask=cand_mask,
            chosen_idx=rng.integers(0, k - 1, size=(n,), dtype=np.int16),
            old_logp=np.full((n,), -1.1, dtype=np.float32),
            returns=rng.uniform(-0.8, 0.8, size=(n,)).astype(np.float32),
            map_w=np.full((n,), 40, dtype=np.int16),
            seed=np.full((n,), 1001, dtype=np.int32),
            turn=np.arange(10, 10 + n, dtype=np.int16),
            diff_id=np.zeros((n,), dtype=np.uint8),
            cap_risk_20t_label=cap_lbl,
            cap_risk_20t_valid=cap_val,
        )

    def test_cmd_train_logs_cap_risk_metrics_and_preserves_default_zero_coef(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            # Small PureCivFormer for fast CPU smoke test
            tiny = PureCivFormer(
                d_model=32, n_heads=2, world_layers=1, action_layers=1,
                d_ffn_world=64, d_ffn_action=64, d_mem=D_MEM,
            )
            init_cvfc = tmp_p / "init.cvfc"
            export_cvfc_binary(tiny, init_cvfc)
            batch_npz = tmp_p / "batch.npz"
            self._write_tiny_batch_npz(batch_npz, n=16, k=4)

            # 1. With --cap-risk-aux-coef 0.25 -> logs all 5 cap_risk_20t_* metrics to train_metrics.jsonl
            out_on = tmp_p / "out_on.cvfc"
            jsonl_on = tmp_p / "metrics_on.jsonl"
            rc_on = bnw_rl.main(
                [
                    "train",
                    "--init-cvfc", str(init_cvfc),
                    "--rl-batch", str(batch_npz),
                    "--out-cvfc", str(out_on),
                    "--metrics-jsonl", str(jsonl_on),
                    "--epochs", "2",
                    "--minibatch-size", "8",
                    "--lr", "1e-3",
                    "--cap-risk-aux-coef", "0.25",
                    "--target-kl", "0",
                    "--seed", "7",
                ]
            )
            self.assertEqual(rc_on, 0)
            self.assertTrue(out_on.is_file())
            rows_on = [json.loads(ln) for ln in jsonl_on.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rows_on), 2)
            for row in rows_on:
                for key in (
                    "cap_risk_20t_loss",
                    "cap_risk_20t_brier",
                    "cap_risk_20t_auroc",
                    "cap_risk_20t_valid_frac",
                    "cap_risk_20t_censored_frac",
                ):
                    self.assertIn(key, row)
                    self.assertIsNotNone(row[key])
                self.assertAlmostEqual(row["cap_risk_20t_valid_frac"], 12.0 / 16.0, places=5)
                self.assertAlmostEqual(row["cap_risk_20t_censored_frac"], 4.0 / 16.0, places=5)
                self.assertGreaterEqual(row["cap_risk_20t_auroc"], 0.0)
                self.assertLessEqual(row["cap_risk_20t_auroc"], 1.0)
                self.assertGreaterEqual(row["cap_risk_20t_brier"], 0.0)

            # Exported .cvfc has exact same byte size as init.cvfc (zero .cvfc v1 format drift!)
            self.assertEqual(out_on.stat().st_size, init_cvfc.stat().st_size)

            # 2. Default (--cap-risk-aux-coef omitted -> 0.0) preserves existing behavior 100%
            out_off = tmp_p / "out_off.cvfc"
            jsonl_off = tmp_p / "metrics_off.jsonl"
            rc_off = bnw_rl.main(
                [
                    "train",
                    "--init-cvfc", str(init_cvfc),
                    "--rl-batch", str(batch_npz),
                    "--out-cvfc", str(out_off),
                    "--metrics-jsonl", str(jsonl_off),
                    "--epochs", "1",
                    "--minibatch-size", "8",
                    "--target-kl", "0",
                    "--seed", "7",
                ]
            )
            self.assertEqual(rc_off, 0)
            rows_off = [json.loads(ln) for ln in jsonl_off.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rows_off), 1)
            self.assertNotIn("cap_risk_20t_loss", rows_off[0])


if __name__ == "__main__":
    unittest.main()
