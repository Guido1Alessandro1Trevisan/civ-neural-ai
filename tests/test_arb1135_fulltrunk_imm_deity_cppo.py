"""Unit tests for arb1135 Full-Trunk 2.19M Immortal+Deity-Native 50T-Critic Contrastive PPO."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOD_PATH = ROOT / "runs/arb1135_fulltrunk_imm_deity_50t_cppo_2xa100/launch_2xa100.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("arb1135_launch", MOD_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_arb1135_causal_gate_passes_clean_fulltrunk_and_ignores_none_deity_shards():
    mod = _load_mod()
    fv_r = {
        "mean_kl_vs_init": 0.018,
        "holdout_causal_all": {"n_mixed_openings": 10, "mean_D": 0.024},
        "holdout_causal_t60_260": {"n_mixed_openings": 10, "mean_D": 0.026},
    }
    fv_p = {
        "mean_kl_vs_init": 0.004,
        "holdout_causal_all": {"n_mixed_openings": 10, "mean_D": 0.001},
        "holdout_causal_t60_260": {"n_mixed_openings": 10, "mean_D": -0.001},
    }
    ortho = {"cos_all": 0.12, "cos_head": 0.14, "cos_trunk": 0.09, "l2_trunk_a": 0.42}
    perm_stats = [
        {"raw_adv_win_mean": None, "raw_adv_loss_mean": -0.02},  # 0-win Deity shard
        {"raw_adv_win_mean": 0.01, "raw_adv_loss_mean": -0.005},
    ]
    g = mod.evaluate_causal_gate(fv_r, fv_p, ortho, perm_stats)
    assert g["pass_causal_gate"] is True
    assert g["null_clean"] is True
    assert g["ortho_clean"] is True
    assert g["trunk_moved"] is True
    assert g["delta_mid"] == 0.027


def test_arb1135_causal_gate_rejects_frozen_trunk_and_high_cos():
    mod = _load_mod()
    fv_r = {
        "mean_kl_vs_init": 0.018,
        "holdout_causal_all": {"n_mixed_openings": 10, "mean_D": 0.024},
        "holdout_causal_t60_260": {"n_mixed_openings": 10, "mean_D": 0.026},
    }
    fv_p = {
        "mean_kl_vs_init": 0.004,
        "holdout_causal_all": {"n_mixed_openings": 10, "mean_D": 0.0},
        "holdout_causal_t60_260": {"n_mixed_openings": 10, "mean_D": 0.0},
    }
    # Frozen trunk rejected
    g1 = mod.evaluate_causal_gate(fv_r, fv_p, {"cos_all": 0.10, "cos_head": 0.10, "cos_trunk": 0.0, "l2_trunk_a": 0.0}, [])
    assert g1["pass_causal_gate"] is False
    assert g1["trunk_moved"] is False
    # Correlated perm rejected
    g2 = mod.evaluate_causal_gate(fv_r, fv_p, {"cos_all": 0.42, "cos_head": 0.40, "cos_trunk": 0.45, "l2_trunk_a": 0.50}, [])
    assert g2["pass_causal_gate"] is False
    assert g2["ortho_clean"] is False


def test_arb1135_scope_and_probe_order():
    mod = _load_mod()
    assert mod.SCOPE == "full_trunk"
    assert mod.CERT_PROBE_SETS[0][0] == "war_t65"
    assert len(mod.CERT_PROBE_SETS) == 5
    ok_gate, reason = mod.check_arb1128_gate()
    assert ok_gate is True, reason
