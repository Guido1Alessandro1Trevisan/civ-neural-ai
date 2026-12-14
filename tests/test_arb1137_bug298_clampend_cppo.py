"""Tests for arb1137 Bug-#298-Fixed Rate-Normalized clamp_end Immortal+Deity CPPO driver."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DRV_PATH = REPO_ROOT / "runs/arb1137_bug298_clampend_imm_deity_cppo/launch_2xa100.py"


def _load_drv():
    spec = importlib.util.spec_from_file_location("arb1137_drv", DRV_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_arb1137_causal_gate_requires_negative_real_tail_loss_weight():
    drv = _load_drv()
    fv_r = {
        "mean_kl_vs_init": 0.014,
        "holdout_causal_all": {"n_mixed_openings": 10, "mean_D": 0.018},
        "holdout_causal_t60_260": {"n_mixed_openings": 10, "mean_D": 0.019},
        "holdout_causal_tail30": {"n_mixed_openings": 10, "mean_D": 0.011},
    }
    fv_p = {
        "mean_kl_vs_init": 0.004,
        "holdout_causal_all": {"n_mixed_openings": 10, "mean_D": 0.001},
        "holdout_causal_t60_260": {"n_mixed_openings": 10, "mean_D": 0.0005},
        "holdout_causal_tail30": {"n_mixed_openings": 10, "mean_D": -0.001},
    }
    ortho = {"cos_all": 0.08, "cos_head": 0.07}
    perm_stats = [{"raw_adv_win_mean": 0.01, "raw_adv_loss_mean": 0.005}, {"raw_adv_win_mean": None, "raw_adv_loss_mean": -0.06}]

    # Bug-#298-clean negative tail loss weight -> PASS
    g_ok = drv.evaluate_causal_gate(fv_r, fv_p, ortho, [{"tail_loss_w_mean": -0.22}], perm_stats)
    assert g_ok["pass_causal_gate"] is True
    assert g_ok["bug298_tail_clean"] is True
    assert g_ok["delta_tail30"] == 0.012

    # Inverted positive tail loss weight (Bug #298 recurrence) -> FAIL CLOSED
    g_bad = drv.evaluate_causal_gate(fv_r, fv_p, ortho, [{"tail_loss_w_mean": +0.45}], perm_stats)
    assert g_bad["pass_causal_gate"] is False
    assert g_bad["bug298_tail_clean"] is False


def test_arb1137_wait_for_free_gpu_real_claims_api(tmp_path):
    """Unmocked regression guard verifying wait_for_free_gpu calls real fc_lab_coord.list_active_claims(claims_dir)."""
    import fc_lab_coord

    drv = _load_drv()
    cdir = tmp_path / "claims"
    cdir.mkdir()
    assert fc_lab_coord.claim_resource(cdir, "civ5-rl-learner", owner="test", ttl_sec=300.0, ignore_budget_halt=True) is True
    picked = drv.wait_for_free_gpu(
        ["civ5-rl-learner:us-central1-a", "civ5-rl-learner-e1:us-central1-b"],
        max_wait_sec=1.0,
        claims_dir=cdir,
    )
    assert picked == "civ5-rl-learner-e1:us-central1-b"

