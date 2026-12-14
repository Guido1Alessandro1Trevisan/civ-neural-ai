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
    assert labels[:4] == ["war_t65", "alt_3map", "war_t115", "war_late"]


def test_arb1139_and_arb1140_cli_flags_match_fc_critic_awr_distill():
    """Prevent Bug #299 (--kl-anchor ens invalid argparse choice) from ever recurring."""
    import re

    scripts_root = Path("/home/guido/civ-main/scripts/fc_critic_awr_distill.py").read_text(encoding="utf-8")
    m_ch = re.search(r"--kl-anchor.*?choices=\(([^)]+)\)|--kl-anchor.*?choices=\[([^\]]+)\]", scripts_root, re.S)
    assert m_ch, "Expected --kl-anchor choices in fc_critic_awr_distill.py"
    raw = m_ch.group(1) or m_ch.group(2)
    valid_choices = set(re.findall(r"['\"]([^'\"]+)['\"]", raw))
    assert valid_choices == {"teachers", "init"}, f"Unexpected choices: {valid_choices}"

    for p in (
        Path("/home/guido/civ-main/runs/arb1139_ortho_ens4_kickstart_bug298_2xa100/launch_2xa100.py"),
        Path("/home/guido/civ-main/runs/arb1140_fulltrunk_bug298_clampend_imm_deity_2xa100/launch_2xa100.py"),
    ):
        txt = p.read_text(encoding="utf-8")
        matches = re.findall(r"--kl-anchor\s+([a-zA-Z0-9_]+)", txt)
        assert matches, f"No --kl-anchor found in {p}"
        for choice in matches:
            assert choice in valid_choices, f"Invalid --kl-anchor {choice!r} in {p} (valid={valid_choices})"
        assert "--tail-mode clamp_end" in txt
        assert "--min-tail-turns 10" in txt
        assert "--adv-mode contrastive_ppo" in txt
        assert "--no-terminal-bootstrap" in txt


def test_bug301_arb1140_compute_delta_cosine_uses_es_bridge_names():
    """Prevent Bug #301 (AttributeError: fc_es_policy_opt has no ES_BRIDGE_HEAD_NAMES)."""
    mod = _load_mod()
    assert hasattr(mod.es_opt, "ES_BRIDGE_NAMES")
    assert not hasattr(mod.es_opt, "ES_BRIDGE_HEAD_NAMES")
    if mod.INIT_CKPT.is_file():
        res = mod.compute_delta_cosine_and_trunk_norms(mod.INIT_CKPT, mod.INIT_CKPT, mod.INIT_CKPT)
        assert res["l2_a"] == 0.0
        assert res["l2_trunk_a"] == 0.0


