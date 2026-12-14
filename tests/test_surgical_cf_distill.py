"""Unit tests for surgical zero-collision counterfactual distillation (`fc_surgical_cf_distill.py`)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "scripts"), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import fc_surgical_cf_distill as scf  # noqa: E402


def test_identify_ss_conv_targets_strict_gating():
    """Verify SS-part & Apollo gating strictly excludes threatened, low-prod, slow, and non-SS rows."""
    n, k = 7, 8
    sub = np.array([1, 1, 1, 1, 1, 1, 2], dtype=np.int64)
    cm = np.zeros((n, k), dtype=bool)
    cm[:, :4] = True
    cv = np.full((n, k), 5, dtype=np.int64)  # default building
    cf = np.zeros((n, k, 16), dtype=np.float32)

    # Row 0: Peaceful high-prod SS part (estTurns=10 -> 0.40) -> TARGET kind=1, idx=2
    cv[0, 2] = 4
    cf[0, 2, 0] = 0.40
    cf[0, 2, 4] = 0.90
    cf[0, 2, 12] = 1.0
    cf[0, 2, 15] = 0.0

    # Row 1: Two legal SS parts (cand 1 takes 15T=0.60, cand 3 takes 8T=0.32) -> picks fastest idx=3
    cv[1, 1] = 4
    cf[1, 1, 0], cf[1, 1, 4], cf[1, 1, 12], cf[1, 1, 15] = 0.60, 1.0, 1.0, 0.0
    cv[1, 3] = 4
    cf[1, 3, 0], cf[1, 3, 4], cf[1, 3, 12], cf[1, 3, 15] = 0.32, 1.0, 1.0, 0.0

    # Row 2: Under threat (threatFlag=1.0) -> MUST NOT TARGET (zero siege collision)
    cv[2, 2] = 4
    cf[2, 2, 0], cf[2, 2, 4], cf[2, 2, 12], cf[2, 2, 15] = 0.40, 1.0, 1.0, 1.0

    # Row 3: Low-prod satellite (ssRelProd=0.40 < 0.65) -> MUST NOT TARGET
    cv[3, 2] = 4
    cf[3, 2, 0], cf[3, 2, 4], cf[3, 2, 12], cf[3, 2, 15] = 0.40, 0.40, 1.0, 0.0

    # Row 4: Peaceful high-prod Apollo Program (verb=6, feat[12]=1.0) -> TARGET kind=2, idx=1
    cv[4, 1] = 6
    cf[4, 1, 0], cf[4, 1, 4], cf[4, 1, 12], cf[4, 1, 15] = 0.80, 1.0, 1.0, 0.0

    # Row 5: Manhattan Project (verb=6, feat[12]=0.5 <= 0.75) -> MUST NOT TARGET
    cv[5, 1] = 6
    cf[5, 1, 0], cf[5, 1, 4], cf[5, 1, 12], cf[5, 1, 15] = 0.50, 1.0, 0.5, 0.0

    # Row 6: Wrong subsystem (sub_id=2) -> MUST NOT TARGET
    cv[6, 2] = 4
    cf[6, 2, 0], cf[6, 2, 4], cf[6, 2, 12], cf[6, 2, 15] = 0.40, 1.0, 1.0, 0.0

    is_t, tgt_idx, kind = scf.identify_ss_conv_targets(sub, cm, cv, cf)
    assert is_t.tolist() == [True, True, False, False, True, False, False]
    assert tgt_idx.tolist() == [2, 3, -1, -1, 1, -1, -1]
    assert kind.tolist() == [1, 1, 0, 0, 2, 0, 0]


def test_identify_early_growth_targets_strict_gating():
    """Verify early growth targets ONLY happy, peaceful, non-settler, non-wonder T10-T79 cities."""
    n, k = 6, 8
    sub = np.array([2, 2, 2, 2, 2, 1], dtype=np.int64)
    turn = np.array([25, 25, 25, 85, 5, 25], dtype=np.int64)
    cm = np.ones((n, k), dtype=bool)
    cf = np.zeros((n, k, 16), dtype=np.float32)

    # Row 0: T25 happy peaceful non-settler non-wonder -> TARGET idx=1 (FOCUS_FOOD)
    cf[0, 1, 0] = 1.05
    cf[0, 2, 0] = 0.55
    cf[0, 6, 0] = 0.20

    # Row 1: T25 building Settler / underThreat (feat[6,0]=1.15) -> MUST NOT TARGET
    cf[1, 1, 0] = 0.30
    cf[1, 2, 0] = 0.55
    cf[1, 6, 0] = 1.15

    # Row 2: T25 building Wonder (feat[2,0]=0.95) -> MUST NOT TARGET
    cf[2, 1, 0] = 1.05
    cf[2, 2, 0] = 0.95
    cf[2, 6, 0] = 0.20

    # Row 3: T85 (>79) -> MUST NOT TARGET
    cf[3, 1, 0], cf[3, 2, 0], cf[3, 6, 0] = 1.05, 0.55, 0.20

    # Row 4: T5 (<10) -> MUST NOT TARGET
    cf[4, 1, 0], cf[4, 2, 0], cf[4, 6, 0] = 1.05, 0.55, 0.20

    # Row 5: Wrong subsystem (sub_id=1) -> MUST NOT TARGET
    cf[5, 1, 0], cf[5, 2, 0], cf[5, 6, 0] = 1.05, 0.55, 0.20

    is_t, tgt_idx = scf.identify_early_growth_targets(sub, turn, cm, cf)
    assert is_t.tolist() == [True, False, False, False, False, False]
    assert tgt_idx.tolist() == [1, -1, -1, -1, -1, -1]


def test_zero_collision_gate_enforces_all_guards():
    good_ss = {
        "non_target_kl": 0.0021,
        "non_target_agree": 0.992,
        "ss_only_top1_acc": 0.945,
        "threat_prod_agree": 0.985,
        "early_prod_agree": 0.991,
    }
    assert scf.check_zero_collision_gate(good_ss, mode="ss_conv")["passed"] is True

    bad_ss = dict(good_ss, threat_prod_agree=0.91)
    g = scf.check_zero_collision_gate(bad_ss, mode="ss_conv")
    assert g["passed"] is False
    assert any("threat_prod_agree" in r for r in g["reasons"])

    good_eg = {
        "non_target_kl": 0.0030,
        "non_target_agree": 0.990,
        "early_growth_food_acc": 0.92,
        "early_growth_starve_rate": 0.02,
        "settler_threat_prod_retention": 0.98,
        "late_cit_agree": 0.97,
    }
    assert scf.check_zero_collision_gate(good_eg, mode="early_growth")["passed"] is True

    bad_eg = dict(good_eg, settler_threat_prod_retention=0.80)
    g2 = scf.check_zero_collision_gate(bad_eg, mode="early_growth")
    assert g2["passed"] is False
    assert any("settler_threat_prod_retention" in r for r in g2["reasons"])


def test_margin_hinge_loss_zero_grad_above_cap():
    import torch

    # Row 0: target=1 has margin 5.0 - 2.0 = 3.0 >= 2.2 -> exact 0 loss & 0 grad
    # Row 1: target=0 has margin 1.0 - 2.0 = -1.0 < 2.2 -> loss = 3.2, positive grad
    logits = torch.tensor([[2.0, 5.0, -9.0], [1.0, 2.0, 9.0]], dtype=torch.float32, requires_grad=True)
    mask = torch.tensor([[True, True, False], [True, True, False]], dtype=torch.bool)
    tgt = torch.tensor([1, 0], dtype=torch.long)
    loss = scf.compute_margin_hinge_loss(logits, mask, tgt, margin_cap=2.2)
    assert abs(float(loss.item()) - 1.6) < 1e-5
    loss.backward()
    assert torch.allclose(logits.grad[0], torch.zeros(3))
    assert float(logits.grad[1, 0]) < 0.0
    assert float(logits.grad[1, 1]) > 0.0
    assert float(logits.grad[1, 2]) == 0.0


def test_identify_early_defense_targets_strict_gating():
    """Verify early_defense targets suicidal besieged prod + affordable besieged gold defender, never Walls/Faith."""
    n, k = 8, 6
    sub = np.array([1, 1, 1, 1, 3, 3, 3, 1], dtype=np.int64)
    turn = np.array([50, 50, 50, 50, 60, 60, 60, 150], dtype=np.int64)
    cm = np.zeros((n, k), dtype=bool)
    cm[:, :4] = True
    cv = np.full((n, k), 5, dtype=np.int64)
    cf = np.zeros((n, k, 16), dtype=np.float32)
    ch = np.zeros(n, dtype=np.int64)

    # Row 0: Besieged T50, chose World Wonder (idx 0: verb=5, feat[12]=1.10), has melee (idx 1, 4T) & ranged (idx 2, 5T) -> picks ranged idx=2!
    cf[0, :4, 15] = 1.0
    cf[0, 0, 12] = 1.10
    cv[0, 1], cf[0, 1, 0], cf[0, 1, 9], cf[0, 1, 10] = 4, 0.16, 1.0, 0.0
    cv[0, 2], cf[0, 2, 0], cf[0, 2, 9], cf[0, 2, 10] = 4, 0.20, 1.0, 0.5
    ch[0] = 0

    # Row 1: Besieged T50, chose Walls (idx 0: verb=5, feat[8..12]==0) -> MUST NOT TARGET!
    cf[1, :4, 15] = 1.0
    cv[1, 1], cf[1, 1, 0], cf[1, 1, 9], cf[1, 1, 10] = 4, 0.16, 1.0, 0.5
    ch[1] = 0

    # Row 2: Besieged T50, already chose combat unit (idx 1) -> MUST NOT TARGET!
    cf[2, :4, 15] = 1.0
    cv[2, 1], cf[2, 1, 0], cf[2, 1, 9], cf[2, 1, 10] = 4, 0.16, 1.0, 0.5
    ch[2] = 1

    # Row 3: Peaceful T50 (threatFlag=0.0), chose Wonder -> MUST NOT TARGET!
    cf[3, 0, 12] = 1.10
    cv[3, 1], cf[3, 1, 0], cf[3, 1, 9], cf[3, 1, 10] = 4, 0.16, 1.0, 0.5
    ch[3] = 0

    # Row 4: SUB_CITY_PURCHASE T60, besieged affordable gold defender (idx 2: feat[7]=1, feat[8]=1, feat[4]=0.4, feat[1]=0.65) -> TARGET idx=2, kind=5!
    cf[4, 2, 0], cf[4, 2, 1], cf[4, 2, 4], cf[4, 2, 7], cf[4, 2, 8] = 1.65, 0.65, 0.4, 1.0, 1.0
    ch[4] = 0

    # Row 5: SUB_CITY_PURCHASE T60, besieged but costRatio=0.95 > 0.85 -> MUST NOT TARGET!
    cf[5, 2, 0], cf[5, 2, 1], cf[5, 2, 4], cf[5, 2, 7], cf[5, 2, 8] = 1.65, 0.95, 0.4, 1.0, 1.0
    ch[5] = 0

    # Row 6: SUB_CITY_PURCHASE T60, Faith purchase (feat[4]=1.0) -> MUST NOT TARGET!
    cf[6, 2, 0], cf[6, 2, 1], cf[6, 2, 4], cf[6, 2, 7], cf[6, 2, 8] = 1.95, 0.50, 1.0, 1.0, 1.0
    ch[6] = 0

    # Row 7: Besieged T150 (>120) -> MUST NOT TARGET!
    cf[7, :4, 15] = 1.0
    cf[7, 0, 12] = 1.10
    cv[7, 1], cf[7, 1, 0], cf[7, 1, 9], cf[7, 1, 10] = 4, 0.16, 1.0, 0.5
    ch[7] = 0

    is_t, tgt_idx, kind = scf.identify_early_defense_targets(sub, turn, cm, cv, cf, ch)
    assert is_t.tolist() == [True, False, False, False, True, False, False, False]
    assert tgt_idx.tolist() == [2, -1, -1, -1, 2, -1, -1, -1]
    assert kind.tolist() == [4, 0, 0, 0, 5, 0, 0, 0]


def test_early_defense_gate_and_weight_interpolation():
    import torch

    good_ed = {
        "non_target_kl": 0.0031,
        "non_target_agree": 0.990,
        "early_defense_prod_acc": 0.92,
        "early_defense_purch_acc": 0.91,
        "peace_prod_agree": 0.991,
        "peace_purch_agree": 0.995,
    }
    assert scf.check_zero_collision_gate(good_ed, mode="early_defense")["passed"] is True

    bad_ed = dict(good_ed, peace_purch_agree=0.95)
    g = scf.check_zero_collision_gate(bad_ed, mode="early_defense")
    assert g["passed"] is False
    assert any("peace_purch_agree" in r for r in g["reasons"])

    # Verify apply_weight_interpolation exact linear blend
    m = torch.nn.Linear(2, 2, bias=False)
    init_sd = {"weight": torch.zeros(2, 2)}
    trained_sd = {"weight": torch.full((2, 2), 4.0)}
    scf.apply_weight_interpolation(m, init_sd, trained_sd, 0.75)
    assert torch.allclose(m.weight.detach(), torch.full((2, 2), 3.0))


def test_early_defense_purch_only_mode_and_min_kl_safe_alpha():
    """Verify decoupled early_defense_purch skips SUB_CITY_PRODUCTION and min-KL alpha picks 0.75 over 1.0."""
    n, k = 3, 6
    sub = np.array([1, 3, 3], dtype=np.int64)
    turn = np.array([50, 60, 60], dtype=np.int64)
    cm = np.zeros((n, k), dtype=bool)
    cm[:, :4] = True
    cv = np.full((n, k), 5, dtype=np.int64)
    cf = np.zeros((n, k, 16), dtype=np.float32)
    ch = np.zeros(n, dtype=np.int64)

    # Row 0: Besieged suicidal wonder prod -> skipped in early_defense_purch!
    cf[0, :4, 15] = 1.0
    cf[0, 0, 12] = 1.10
    cv[0, 1], cf[0, 1, 0], cf[0, 1, 9], cf[0, 1, 10] = 4, 0.16, 1.0, 0.5
    # Row 1: Besieged affordable gold defender -> TARGET idx=2, kind=5
    cf[1, 2, 0], cf[1, 2, 1], cf[1, 2, 4], cf[1, 2, 7], cf[1, 2, 8] = 1.65, 0.65, 0.4, 1.0, 1.0
    # Row 2: Peaceful purchase -> skipped
    cf[2, 2, 0], cf[2, 2, 1], cf[2, 2, 4], cf[2, 2, 7], cf[2, 2, 8] = 1.65, 0.65, 0.4, 0.0, 1.0

    batch = {"sub_id": sub, "turn": turn, "cand_mask": cm, "cand_verb": cv, "cand_feat": cf, "chosen_idx": ch}
    is_t, tgt_idx, kind = scf.identify_surgical_targets("early_defense_purch", batch)
    assert is_t.tolist() == [False, True, False]
    assert tgt_idx.tolist() == [-1, 2, -1]
    assert kind.tolist() == [0, 5, 0]

    # Gate checks early_defense_purch_acc + peace_purch_agree + peace_prod_agree
    ok_ev = {
        "non_target_kl": 0.0018,
        "non_target_agree": 0.992,
        "early_defense_purch_acc": 0.955,
        "peace_purch_agree": 0.998,
        "peace_prod_agree": 0.994,
    }
    assert scf.check_zero_collision_gate(ok_ev, mode="early_defense_purch")["passed"] is True
    bad_ev = dict(ok_ev, peace_prod_agree=0.970)
    assert scf.check_zero_collision_gate(bad_ev, mode="early_defense_purch")["passed"] is False

    # Min-KL safe alpha selector on arb1145 ss_conv table must choose 0.75 (buffered min-KL), NOT 1.0!
    table = [
        {"alpha": 1.00, "passed": True, "target_top1_acc": 0.997, "ss_only_top1_acc": 0.996, "non_target_kl": 0.00285, "non_target_agree": 0.98625},
        {"alpha": 0.85, "passed": True, "target_top1_acc": 0.987, "ss_only_top1_acc": 0.984, "non_target_kl": 0.00216, "non_target_agree": 0.98644},
        {"alpha": 0.80, "passed": True, "target_top1_acc": 0.976, "ss_only_top1_acc": 0.970, "non_target_kl": 0.00200, "non_target_agree": 0.98762},
        {"alpha": 0.75, "passed": True, "target_top1_acc": 0.964, "ss_only_top1_acc": 0.955, "non_target_kl": 0.00179, "non_target_agree": 0.98819},
        {"alpha": 0.70, "passed": True, "target_top1_acc": 0.940, "ss_only_top1_acc": 0.925, "non_target_kl": 0.00160, "non_target_agree": 0.98875},
        {"alpha": 0.65, "passed": False, "target_top1_acc": 0.910, "ss_only_top1_acc": 0.895, "non_target_kl": 0.00141, "non_target_agree": 0.98906},
    ]
    assert scf.select_min_kl_safe_alpha(table, mode="ss_conv") == 0.75





@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), -0.01, True])
def test_missing_or_invalid_defense_evidence_fails_closed(bad):
    ev = dict(non_target_kl=0.002, non_target_agree=0.99, early_defense_purch_acc=0.94,
              early_defense_prod_acc=0.95, peace_prod_agree=0.99, peace_purch_agree=0.99)
    for mode in ("early_defense", "early_defense_purch"):
        for key in ("non_target_kl", "early_defense_purch_acc", "peace_prod_agree", "peace_purch_agree"):
            damaged = dict(ev)
            del damaged[key]
            assert not scf.check_zero_collision_gate(damaged, mode=mode)["passed"]
            damaged[key] = bad
            assert not scf.check_zero_collision_gate(damaged, mode=mode)["passed"]


def test_min_kl_alpha_uses_measured_kl_even_if_nonmonotone():
    base = dict(passed=True, non_target_agree=0.99, ss_only_top1_acc=0.98)
    table = [dict(base, alpha=0.7, non_target_kl=0.004), dict(base, alpha=0.8, non_target_kl=0.002)]
    assert scf.select_min_kl_safe_alpha(table, "ss_conv") == 0.8
    assert scf.select_min_kl_safe_alpha([], "ss_conv") == 1.0
