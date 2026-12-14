"""Tests for arb1122 Full-Trunk 50T-Critic Contrastive PPO contract, dry-run, and Bug #285 key check."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path("/home/guido/civ-main")
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]


def _load_mod():
    p = ROOT / "runs/arb1122_fulltrunk_50t_cppo_2xa100/launch_2xa100.py"
    spec = importlib.util.spec_from_file_location("arb1122_launch", p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_arb1122_dry_run_full_trunk_and_run_rc() -> None:
    mod = _load_mod()
    run_sh = (ROOT / "runs/arb1122_fulltrunk_50t_cppo_2xa100/run.sh").read_text(encoding="utf-8")
    assert "run.rc" in run_sh
    assert mod.SCOPE == "full_trunk"
    rc = mod.main(["--dry-run"])
    assert rc == 0
    assert not (ROOT / "runs/arb1122_fulltrunk_50t_cppo_2xa100/run.rc").exists()


def test_arb1122_evaluate_causal_gate_reads_t60_260() -> None:
    mod = _load_mod()
    fv_r = {
        "mean_kl_vs_init": 0.014,
        "holdout_causal_all": {"mean_D": 0.036},
        "holdout_causal_t60_260": {"mean_D": 0.038},
    }
    fv_p = {
        "mean_kl_vs_init": 0.003,
        "holdout_causal_all": {"mean_D": -0.002},
        "holdout_causal_t60_260": {"mean_D": -0.002},
    }
    ortho = {"cos_all": 0.12, "cos_head": 0.15, "cos_trunk": 0.10}
    stats = [{"raw_adv_win_mean": -0.035, "raw_adv_loss_mean": -0.036}]
    cg = mod.evaluate_causal_gate(fv_r, fv_p, ortho, stats)
    assert cg["pass_causal_gate"] is True
    assert abs(cg["delta_mid"] - 0.040) < 1e-6

    # Fails cleanly if real and perm collapse to high cosine
    cg_bad = mod.evaluate_causal_gate(fv_r, fv_p, {"cos_all": 0.45, "cos_head": 0.45}, stats)
    assert cg_bad["pass_causal_gate"] is False


def test_war_t115_probe_set_registered_and_non_protected() -> None:
    import fc_local_fow_cert as fow_cert

    assert "war_t115" in fow_cert.PROBE_SETS
    probes = fow_cert.PROBE_SETS["war_t115"]
    assert len(probes) == 6
    assert {m for _, m, _ in probes} == {"Pangaea", "Continents", "Archipelago"}
    for seed, _, _ in probes:
        assert not (970001 <= seed <= 970072)
        assert not (900001 <= seed <= 900036)
    src = (ROOT / "runs/arb1122_fulltrunk_50t_cppo_2xa100/launch_2xa100.py").read_text(encoding="utf-8")
    assert "WAR_T115_PROBES" in src
