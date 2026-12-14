"""Regression & contract tests for arb1138 (Cross-Paradigm Orthogonal Ensemble + Bug #298 Eval)
and arb1139 (4-Paradigm Orthogonal Ensemble Kickstarting + Bug-#298-Fixed clamp_end on 2x A100)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path("/home/guido/civ-main")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def arb1138():
    return _load_module(
        "arb1138_run_eval",
        ROOT / "runs/arb1138_cross_paradigm_ortho_ensemble_and_bug298_eval/run_eval.py",
    )


@pytest.fixture(scope="module")
def arb1139():
    return _load_module(
        "arb1139_launch",
        ROOT / "runs/arb1139_ortho_ens4_kickstart_bug298_2xa100/launch_2xa100.py",
    )


def test_arb1138_seed_safety_and_overlap_rejection(arb1138):
    arb1138.assert_seed_safety(arb1138.SLICES)
    with pytest.raises(ValueError, match="sealed_deity"):
        arb1138.assert_seed_safety([("deity", "Pangaea", 900001, 10)])
    with pytest.raises(ValueError, match="promotion_panel"):
        arb1138.assert_seed_safety([("emperor", "Pangaea", 970010, 10)])
    with pytest.raises(ValueError, match="arb1136"):
        arb1138.assert_seed_safety([("emperor", "Pangaea", 1052001, 10)])
    with pytest.raises(ValueError, match="Duplicate"):
        arb1138.assert_seed_safety([("emperor", "Pangaea", 1053001, 10), ("immortal", "Pangaea", 1053005, 10)])


def test_arb1138_cert_matches_pins_ensemble_order_and_mode(arb1138, tmp_path):
    bin_p = tmp_path / "v17"
    p0 = tmp_path / "p0.cvfc"
    e1 = tmp_path / "e1.cvfc"
    e2 = tmp_path / "e2.cvfc"
    for p, content in ((bin_p, b"bin"), (p0, b"p0"), (e1, b"e1"), (e2, b"e2")):
        p.write_bytes(content)

    cert_p = tmp_path / "cert.json"
    base_cert = {
        "passed": True,
        "frontier_water_passed": True,
        "passing_probes": ["a", "b", "c", "d"],
        "engine_sha256": arb1138.sha(bin_p),
        "checkpoint_sha256": arb1138.sha(p0),
        "parity": {"max_abs_diff": 3.2e-6},
        "ensemble_sha256": [arb1138.sha(e1), arb1138.sha(e2)],
        "engine_env_override": {"CIV5_FC_ENSEMBLE_MODE": "prob"},
    }
    cert_p.write_text(json.dumps(base_cert), encoding="utf-8")

    assert arb1138.cert_matches(cert_p, p0, ensemble_ckpts=[e1, e2], ensemble_mode="prob", binary=bin_p) is not None
    # Reordered ensemble members must fail
    assert arb1138.cert_matches(cert_p, p0, ensemble_ckpts=[e2, e1], ensemble_mode="prob", binary=bin_p) is None
    # Wrong ensemble mode must fail
    assert arb1138.cert_matches(cert_p, p0, ensemble_ckpts=[e1, e2], ensemble_mode="logit", binary=bin_p) is None
    # Missing frontier water must fail
    bad = dict(base_cert, frontier_water_passed=False)
    cert_p.write_text(json.dumps(bad), encoding="utf-8")
    assert arb1138.cert_matches(cert_p, p0, ensemble_ckpts=[e1, e2], ensemble_mode="prob", binary=bin_p) is None


def test_arb1138_dynamic_arm_selection_and_loader(arb1138, tmp_path):
    # Fallback when arb1137 summary missing
    arms_fb, diag_fb = arb1138.build_arm_specs(arb1137_summary_path=tmp_path / "missing.json")
    names_fb = [a["name"] for a in arms_fb]
    assert names_fb == ["tight_awr_perm", "ens4_ortho_prob", "ens4_ortho_logit", "ens3_imm_def_prob"]
    assert diag_fb["selected_rl_member"] == "cppo50t_imm_deity_real"

    # Upgrade when arb1137 summary passes causal gate & SHA-matched cert
    fake_bin = tmp_path / "bin"
    fake_ckpt = tmp_path / "clampend.cvfc"
    fake_cert = tmp_path / "clampend_cert.json"
    fake_bin.write_bytes(b"bin")
    fake_ckpt.write_bytes(b"ckpt")
    fake_cert.write_text(
        json.dumps(
            {
                "passed": True,
                "frontier_water_passed": True,
                "passing_probes": ["p1", "p2", "p3", "p4"],
                "engine_sha256": arb1138.sha(fake_bin),
                "checkpoint_sha256": arb1138.sha(fake_ckpt),
                "parity": {"max_abs_diff": 2.0e-6},
            }
        ),
        encoding="utf-8",
    )
    fake_sum = tmp_path / "arb1137_summary.json"
    fake_sum.write_text(
        json.dumps(
            {
                "causal_gate": {"pass_causal_gate": True, "delta_mid": 0.021, "delta_tail30": 0.014, "real_tail_loss_w_mean": -0.35},
                "cert_real": {"ok": True, "cert_path": str(fake_cert)},
                "arms": {"clampend_imm_deity_real": {"cvfc": str(fake_ckpt)}},
            }
        ),
        encoding="utf-8",
    )
    arms_up, diag_up = arb1138.build_arm_specs(arb1137_summary_path=fake_sum, binary=fake_bin)
    assert [a["name"] for a in arms_up] == ["tight_awr_perm", "ens4_ortho_prob", "ens4_ortho_logit", "clampend_imm_deity_real"]
    assert diag_up["selected_rl_member"] == "clampend_imm_deity_real"

    # Bug-#289-safe loader ignores shard_*.jsonl and deduplicates seeds
    ev_dir = tmp_path / "eval_dir"
    ev_dir.mkdir()
    (ev_dir / "shard_0.jsonl").write_text(json.dumps({"seed": 1, "official_win": True}) + "\n", encoding="utf-8")
    (ev_dir / "eval_games.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"seed": 1, "official_win": False, "summary_valid": True}),
                json.dumps({"seed": 1, "official_win": True, "summary_valid": True}),
                json.dumps({"seed": 2, "official_win": False, "summary_valid": False}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rows = arb1138._load_eval_rows(ev_dir)
    assert len(rows) == 1 and rows[0]["seed"] == 1 and rows[0]["official_win"] is True


def test_arb1138_sequential_futility_guard(arb1138):
    # Noisy -2pp dip at 180 pairs must NOT trigger futility stop
    ctrl = [{"seed": i, "official_win": (i < 40), "cap_lost": False} for i in range(180)]
    cand_noisy = [{"seed": i, "official_win": (i < 36), "cap_lost": False} for i in range(180)]
    pc_noisy = arb1138.paired_contrast(cand_noisy, ctrl, n_hypotheses=3)
    assert pc_noisy["sequential_futility"]["decision"] == "continue"

    # Severe collapse (0 gained vs 35 lost at 180 pairs) MUST trigger anytime-valid futility stop
    cand_bad = [{"seed": i, "official_win": (i < 5), "cap_lost": False} for i in range(180)]
    pc_bad = arb1138.paired_contrast(cand_bad, ctrl, n_hypotheses=3)
    assert pc_bad["sequential_futility"]["decision"] == "stop_futile"


def test_arb1139_kickstart_gate_and_teachers(arb1139, tmp_path):
    teachers, diag = arb1139.resolve_teachers(arb1137_summary_path=tmp_path / "missing.json")
    assert len(teachers) == 4
    assert diag["selected_rl_teacher"] == "cppo50t_imm_deity_real"

    fv_r = {
        "mean_kl_vs_init": 0.018,
        "mean_kl_vs_ens": 0.022,
        "top1_vs_ens": 0.968,
        "holdout_causal_all": {"mean_D": 0.015},
        "holdout_causal_t60_260": {"mean_D": 0.016},
        "holdout_causal_tail30": {"mean_D": 0.011},
    }
    fv_p = {
        "mean_kl_vs_init": 0.009,
        "mean_kl_vs_ens": 0.018,
        "top1_vs_ens": 0.975,
        "holdout_causal_all": {"mean_D": 0.001},
        "holdout_causal_t60_260": {"mean_D": 0.001},
        "holdout_causal_tail30": {"mean_D": 0.000},
    }
    g_ok = arb1139.evaluate_kickstart_gate(
        fv_r,
        fv_p,
        {"cos_all": 0.42},
        [{"tail_loss_w_mean": -0.41}],
        [{"perm_corr": 0.02}],
    )
    assert g_ok["pass_kickstart_gate"] is True

    # Bug #298 regression guard: positive tail_loss_w_mean must fail gate
    g_bug298 = arb1139.evaluate_kickstart_gate(
        fv_r,
        fv_p,
        {"cos_all": 0.42},
        [{"tail_loss_w_mean": +0.47}],
        [{"perm_corr": 0.02}],
    )
    assert g_bug298["pass_kickstart_gate"] is False
    assert any("tail_loss_w_mean" in r for r in g_bug298["reasons"])


def test_arb1138_budget_floor_and_vm_sizing(arb1138, tmp_path):
    bp = tmp_path / "budget_state.json"
    bp.write_text(json.dumps({"remaining_budget_usd": 496.0, "budget_halted": False}), encoding="utf-8")
    assert arb1138.check_budget_floor(bp) == pytest.approx(496.0)

    bp.write_text(json.dumps({"remaining_budget_usd": 295.0, "budget_halted": False}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="floor"):
        arb1138.check_budget_floor(bp)

    # choose_vms_per_arm handles dict returned by list_active_claims cleanly
    vms = arb1138.choose_vms_per_arm(4, claims_dir=tmp_path / "empty_claims")
    assert 4 <= vms <= 10
