from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_mod():
    p = Path("/home/guido/civ-main/runs/arb1140_fulltrunk_bug298_clampend_imm_deity_2xa100/launch_2xa100.py")
    spec = importlib.util.spec_from_file_location("arb1140_launch", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_arb1140_causal_gate_requires_trunk_movement_and_bug298_clean():
    mod = _load_mod()
    fv_r = {
        "mean_kl_vs_init": 0.022,
        "holdout_causal_all": {"n_mixed_openings": 10, "mean_D": 0.019},
        "holdout_causal_t60_260": {"n_mixed_openings": 10, "mean_D": 0.021},
        "holdout_causal_tail30": {"n_mixed_openings": 10, "mean_D": 0.004},
    }
    fv_p = {
        "mean_kl_vs_init": 0.004,
        "holdout_causal_all": {"n_mixed_openings": 10, "mean_D": 0.0005},
        "holdout_causal_t60_260": {"n_mixed_openings": 10, "mean_D": 0.0002},
        "holdout_causal_tail30": {"n_mixed_openings": 10, "mean_D": 0.0001},
    }
    ortho_ok = {"cos_all": 0.08, "cos_head": 0.05, "cos_trunk": 0.07, "l2_trunk_a": 1.45}
    real_stats_ok = [{"tail_loss_w_mean": -0.38}]
    perm_stats_ok = [{"raw_adv_win_mean": 0.01, "raw_adv_loss_mean": -0.01}]

    g_ok = mod.evaluate_causal_gate(fv_r, fv_p, ortho_ok, real_stats_ok, perm_stats_ok)
    assert g_ok["pass_causal_gate"] is True
    assert g_ok["bug298_tail_clean"] is True
    assert g_ok["trunk_moved"] is True

    # Reject if trunk didn't move
    ortho_frozen = dict(ortho_ok, l2_trunk_a=0.02)
    g_frozen = mod.evaluate_causal_gate(fv_r, fv_p, ortho_frozen, real_stats_ok, perm_stats_ok)
    assert g_frozen["pass_causal_gate"] is False
    assert g_frozen["trunk_moved"] is False

    # Reject if Bug #298 tail inversion recurs
    g_bug298 = mod.evaluate_causal_gate(fv_r, fv_p, ortho_ok, [{"tail_loss_w_mean": 0.42}], perm_stats_ok)
    assert g_bug298["pass_causal_gate"] is False
    assert g_bug298["bug298_tail_clean"] is False


def test_arb1140_probe_order_and_scope():
    mod = _load_mod()
    assert mod.SCOPE == "full_trunk"
    labels = [lbl for lbl, _ in mod.CERT_PROBE_SETS]
    assert labels[:2] == ["war_t65", "alt_3map"]
