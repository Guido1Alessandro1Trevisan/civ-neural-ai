"""Unit tests for arb1128 (Immortal+Deity-Native 50T Value Critic + 3-way holdout benchmark)
and arb1129 (Immortal+Deity-Native 50T-Critic Contrastive PPO + fail-closed gate).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_arb1128_slice_and_imm_deity_critic_gate_pass_and_fail() -> None:
    ev = _load_mod(
        "arb1128_eval_mod",
        ROOT / "runs/arb1128_imm_deity_50t_critic_e1/eval_imm_deity_critics.py",
    )
    data = {
        "diff_id": np.array([3, 3, 4, 4], dtype=np.int64),
        "turn": np.array([50, 100, 60, 120], dtype=np.int32),
    }
    sub = ev.slice_by_mask(data, data["diff_id"] == 4)
    assert sub["diff_id"].tolist() == [4, 4]
    assert sub["turn"].tolist() == [60, 120]

    bench_ok = {
        "arb1128_real": {
            "all_val": {"cap_risk_50t_auroc": 0.87, "cap_risk_20t_auroc": 0.93},
            "immortal_val": {
                "by_phase": {
                    "t100_199": {"n_mixed_openings": 16, "within_opening_acc": 0.81, "pooled_auroc": 0.77}
                }
            },
            "deity_val": {"cap_risk_50t_auroc": 0.84, "cap_risk_20t_auroc": 0.91},
        },
        "arb1128_perm": {
            "all_val": {"cap_risk_50t_auroc": 0.56, "cap_risk_20t_auroc": 0.52},
            "immortal_val": {
                "by_phase": {
                    "t100_199": {"n_mixed_openings": 16, "within_opening_acc": 0.54, "pooled_auroc": 0.51}
                }
            },
            "deity_val": {"cap_risk_50t_auroc": 0.55, "cap_risk_20t_auroc": 0.50},
        },
        "arb1100_emp_heavy": {
            "all_val": {"cap_risk_50t_auroc": 0.82, "cap_risk_20t_auroc": 0.90},
            "immortal_val": {
                "by_phase": {
                    "t100_199": {"n_mixed_openings": 16, "within_opening_acc": 0.75, "pooled_auroc": 0.72}
                }
            },
            "deity_val": {"cap_risk_50t_auroc": 0.76, "cap_risk_20t_auroc": 0.88},
        },
    }
    g_ok = ev.compute_imm_deity_critic_gate(bench_ok)
    assert g_ok["passed"] is True
    assert g_ok["vs_arb1100_emp_heavy"]["deity_cap50_lift"] == 0.08
    assert g_ok["vs_arb1100_emp_heavy"]["imm_within_t100_199_lift"] == 0.06

    # Fail closed if Deity cap50 delta vs perm is too weak
    bench_weak_deity = json.loads(json.dumps(bench_ok))
    bench_weak_deity["arb1128_real"]["deity_val"]["cap_risk_50t_auroc"] = 0.65
    g_bad = ev.compute_imm_deity_critic_gate(bench_weak_deity)
    assert g_bad["passed"] is False

    # Fail closed if Immortal mixed openings < 10
    bench_low_mixed = json.loads(json.dumps(bench_ok))
    bench_low_mixed["arb1128_real"]["immortal_val"]["by_phase"]["t100_199"]["n_mixed_openings"] = 8
    assert ev.compute_imm_deity_critic_gate(bench_low_mixed)["passed"] is False


def test_arb1129_fail_closed_gate_and_zero_win_deity_perm_gap(tmp_path: Path) -> None:
    m1129 = _load_mod(
        "arb1129_launch_mod",
        ROOT / "runs/arb1129_imm_deity_50t_cppo_2xa100/launch_2xa100.py",
    )
    # 1) WAR_T115_PROBES must be first in CERT_PROBE_SETS (Bug #287 contract)
    probe_labels = [lbl for lbl, _ in m1129.CERT_PROBE_SETS]
    assert "war_t115" in probe_labels and probe_labels[0] == "war_t115"

    # 2) Fail-closed gate check when arb1128 summary missing or failed
    ok, _ = m1129.check_arb1128_gate(tmp_path / "missing.json")
    assert ok is False

    bad_sum = tmp_path / "bad_summary.json"
    bad_sum.write_text(json.dumps({"imm_deity_critic_gate": {"passed": False}}), encoding="utf-8")
    ok, _ = m1129.check_arb1128_gate(bad_sum)
    assert ok is False

    # 2b) Transparent near-miss override accepts ONLY when all Cap20/Cap50 + arb1100-beating bars pass
    fake_pt = tmp_path / "critic_real.pt"
    fake_pt.write_bytes(b"ok")
    nm_sum = tmp_path / "nm_summary.json"
    nm_sum.write_text(
        json.dumps(
            {
                "critic_real_pt": str(fake_pt),
                "imm_deity_critic_gate": {
                    "passed": False,
                    "imm_n_mixed_val_openings": 10,
                    "all_cap50_auroc_real": 0.8412,
                    "all_cap50_delta": 0.3118,
                    "all_cap20_auroc_real": 0.9103,
                    "deity_cap50_auroc_real": 0.8071,
                    "deity_cap50_delta": 0.2787,
                    "imm_within_acc_t100_199_real": 0.70,
                    "imm_within_acc_t100_199_delta": 0.0667,
                    "vs_arb1100_emp_heavy": {
                        "deity_cap50_lift": 0.0615,
                        "imm_pooled_auroc_lift": 0.0562,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    ok_nm, reason_nm = m1129.check_arb1128_gate(nm_sum)
    assert ok_nm is True and reason_nm == "ok_near_miss_deity_auroc_breakthrough"

    # Bug #294 regression: arb1120 compute_delta_cosine_and_norms must skip unpersisted training_heads.*
    src1120 = (ROOT / "runs/arb1120_fulltrunk_bptt8_cispo_winonly_2xa100/launch_2xa100.py").read_text(encoding="utf-8")
    assert 'k.startswith("training_heads.")' in src1120

    # 3) Bug-#285 holdout_causal_t60_260 + 0-win Dev-Deity shard (raw_adv_win_mean=None) safety
    fv_r = {
        "mean_kl_vs_init": 0.015,
        "holdout_causal_all": {"n_mixed_openings": 18, "mean_D": 0.025},
        "holdout_causal_t60_260": {"n_mixed_openings": 18, "mean_D": 0.031},
    }
    fv_p = {
        "mean_kl_vs_init": 0.004,
        "holdout_causal_all": {"n_mixed_openings": 18, "mean_D": -0.002},
        "holdout_causal_t60_260": {"n_mixed_openings": 18, "mean_D": -0.001},
    }
    ortho = {"cos_all": 0.11, "cos_head": 0.17}
    # Simulate 0-win Dev-Deity shard with raw_adv_win_mean=None and non-zero loss_mean (must NOT trigger false gap)
    perm_stats = [
        {"raw_adv_win_mean": 0.003, "raw_adv_loss_mean": -0.002},
        {"raw_adv_win_mean": None, "raw_adv_loss_mean": 0.085},
    ]
    cg = m1129.evaluate_causal_gate(fv_r, fv_p, ortho, perm_stats)
    assert cg["pass_causal_gate"] is True
    assert cg["perm_max_win_loss_adv_gap"] == 0.005
    assert cg["delta_mid"] == 0.032

    # Must fail when cosine collapses (>= 0.25)
    cg_cos = m1129.evaluate_causal_gate(fv_r, fv_p, {"cos_all": 0.40, "cos_head": 0.50}, perm_stats)
    assert cg_cos["pass_causal_gate"] is False


def test_arb1128_1129_gpu_vm_zones_match_fleet_catalog() -> None:
    """Bug #290 regression: GPU VM zones must resolve from fc_fleet_catalog.GPU_VMS (never stale us-east1-b)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import fc_fleet_catalog

    m1128 = _load_mod(
        "arb1128_launch_mod",
        ROOT / "runs/arb1128_imm_deity_50t_critic_e1/launch_e1.py",
    )
    name, zone = m1128.GPU_VM.split(":", 1)
    assert name in fc_fleet_catalog.GPU_VMS
    assert zone == fc_fleet_catalog.GPU_VMS[name].zone

    src1129 = (ROOT / "runs/arb1129_imm_deity_50t_cppo_2xa100/launch_2xa100.py").read_text(encoding="utf-8")
    assert "us-east1-b" not in src1129
    assert "fc_fleet_catalog.GPU_VMS['civ5-rl-learner-e1']" in src1129


def test_arb1128_bug291_292_canonical_diff_ids_and_zero_seed_overlap() -> None:
    """Bug #291 & #292 regression: canonical .npz diff_id (3=immortal, 4=deity) + 0 train/val source_seed overlap."""
    ev_src = (ROOT / "runs/arb1128_imm_deity_50t_critic_e1/eval_imm_deity_critics.py").read_text(encoding="utf-8")
    assert '("immortal_val", 3), ("deity_val", 4)' in ev_src
    assert '("immortal_val", 6)' not in ev_src

    comb = ROOT / "runs/arb1127_imm_deity_onpolicy_bank/combined_42_shards"
    if comb.is_dir() and len(list(comb.glob("shard_*.npz"))) == 42:
        tr_s, va_s = set(), set()
        for idx in range(42):
            z = np.load(comb / f"shard_{idx:02d}.npz")
            ss = set(int(x) for x in np.unique(z["source_seed"]))
            if idx < 34:
                tr_s |= ss
            else:
                va_s |= ss
        assert len(tr_s & va_s) == 0, f"Overlapping train/val source_seeds: {sorted(tr_s & va_s)[:10]}"
