"""Unit tests for Critic-Gated Neural Defense Distillation (`scripts/fc_critic_gated_defense_distill.py`)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from civ_ai.civ5.models.pure_civformer import PureCivFormer  # noqa: E402
import fc_critic_gated_defense_distill as cg  # noqa: E402


def test_buy_defender_tilt_matches_cpp_compute_plan_bias_tilt():
    sub_id = np.array([3, 1, 10, 11, 0], dtype=np.int64)
    cand_verb = np.array(
        [
            [12, 13, 13, 14, 14, 15],  # SUB_CITY_PURCHASE: hold, mil-unit, civ-unit, wall, lib, plot
            [4, 4, 5, 5, 5, 6],        # SUB_CITY_PRODUCTION: mil-unit, settler, wall, wonder-def, market, proj
            [40, 41, 42, 43, 2, 0],    # SUB_MILITARY_OP: none, defend_city, attack, ...
            [44, 46, 60, 0, 0, 0],     # SUB_UNIT_ORDER: never tilted by buy_defender
            [0, 1, 0, 0, 0, 0],        # SUB_RESEARCH: never tilted
        ],
        dtype=np.int64,
    )
    cand_mask = np.array(
        [
            [True, True, True, True, True, True],
            [True, True, True, True, True, True],
            [True, True, True, True, True, False],
            [True, True, True, False, False, False],
            [True, True, False, False, False, False],
        ],
        dtype=bool,
    )
    cf = np.zeros((5, 6, 16), dtype=np.float32)
    # Row 0 (SUB_CITY_PURCHASE): idx 1 mil unit (feat[8]=1.0), idx 2 civ unit (feat[8]=0.0), idx 3 wall (feat[10]=0.5), idx 4 non-def (feat[10]=0.0)
    cf[0, 1, 8] = 1.0
    cf[0, 2, 8] = 0.0
    cf[0, 3, 10] = 0.5
    cf[0, 4, 10] = 0.1
    # Row 1 (SUB_CITY_PRODUCTION): idx 0 mil unit (feat[9]=1.0), idx 1 settler (feat[9]=0.0),
    # idx 2 wall (feat[4]=0.5, feat[12]=0.0), idx 3 wonder (feat[4]=0.5, feat[12]=1.0 -> NOT tilted!), idx 4 market (feat[4]=0.0)
    cf[1, 0, 9] = 1.0
    cf[1, 1, 9] = 0.0
    cf[1, 2, 4] = 0.5
    cf[1, 2, 12] = 0.0
    cf[1, 3, 4] = 0.5
    cf[1, 3, 12] = 1.0
    cf[1, 4, 4] = 0.0

    tilt = cg.compute_buy_defender_tilt_np(sub_id, cand_verb, cf, cand_mask, include_mil_op=True)
    np.testing.assert_array_equal(tilt[0], [0, 1, 0, 1, 0, 0])
    np.testing.assert_array_equal(tilt[1], [1, 0, 1, 0, 0, 0])
    np.testing.assert_array_equal(tilt[2], [0, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(tilt[3], [0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(tilt[4], [0, 0, 0, 0, 0, 0])


def test_risk_gate_and_zero_peaceful_drift_kl():
    p_risk = np.array([0.05, 0.25, 0.45, 0.65, 0.90, 0.90], dtype=np.float32)
    turn = np.array([100, 100, 100, 100, 100, 20], dtype=np.int64)
    g = cg.compute_risk_gate_np(p_risk, turn, tau_lo=0.25, tau_hi=0.65, min_turn=35, gate_mode="prob")
    np.testing.assert_allclose(g, [0.0, 0.0, 0.5, 1.0, 1.0, 0.0], atol=1e-6)
    # Quantile mode matches exposure regardless of prediction scale/dispersion
    pr_narrow = np.linspace(0.15, 0.17, 100, dtype=np.float32)
    pr_wide = np.linspace(0.01, 0.99, 100, dtype=np.float32)
    tr100 = np.full(100, 100, dtype=np.int64)
    g_n = cg.compute_risk_gate_np(pr_narrow, tr100, tau_lo=0.80, tau_hi=0.96, min_turn=35, gate_mode="quantile")
    g_w = cg.compute_risk_gate_np(pr_wide, tr100, tau_lo=0.80, tau_hi=0.96, min_turn=35, gate_mode="quantile")
    np.testing.assert_allclose(g_n, g_w, atol=1e-5)
    assert abs(float((g_n > 0.0).mean()) - 0.20) <= 0.02

    init_logits = torch.tensor([[2.0, -1.5, 0.0, 0.0], [2.0, -1.5, 0.0, 0.0]], dtype=torch.float32)
    cand_mask = torch.tensor([[True, True, True, False], [True, True, True, False]])
    def_tilt = torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
    risk_gate = torch.tensor([0.0, 1.0], dtype=torch.float32)

    # Identical student logits: peaceful row has exact 0 loss; high-risk row has positive loss pushing toward idx 1
    stu_logits = init_logits.clone().requires_grad_(True)
    kl_t, kl_i = cg.compute_cg_ndd_loss_per_row(stu_logits, init_logits, cand_mask, def_tilt, risk_gate, strength=3.5)
    assert float(kl_t[0].item()) < 1e-6
    assert float(kl_i[0].item()) < 1e-6
    assert float(kl_t[1].item()) > 0.5
    kl_t.sum().backward()
    # Peaceful row receives 0 gradient; high-risk row gets negative grad on defender idx 1 (increasing its logit)
    assert float(stu_logits.grad[0].abs().max().item()) < 1e-6
    assert float(stu_logits.grad[1, 1].item()) < -0.2


def test_configure_cg_ndd_trainable_params_bridge_head_u1_freezes_lower_trunk():
    model = PureCivFormer()
    bp, tp, n_train, n_total = cg.configure_cg_ndd_trainable_params(model, "bridge_head_u1")
    assert len(bp) > 0 and len(tp) > 0
    assert 0 < n_train < n_total
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    assert any(n.startswith("world_blocks.3.") and "hex_bias" not in n for n in trainable_names)
    for blk in (0, 1, 2):
        assert not any(n.startswith(f"world_blocks.{blk}.") and "hex_bias" not in n for n in trainable_names)
    assert not any(n.startswith("mem_gru.") for n in trainable_names)
