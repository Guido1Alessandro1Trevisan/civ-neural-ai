"""Unit tests for arb1136 Difficulty x Map BM1 MoE v3 + Full-Trunk 2.19M BM2 arbitration."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MOD_PATH = ROOT / "runs/arb1136_bm1_diff_map_moe_v3_and_fulltrunk_eval/run_eval.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("arb1136_run_eval", MOD_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_arb1136_seed_safety_and_protected_panel_disjointness():
    mod = _load_mod()
    mod.assert_seed_safety(mod.SLICES)
    with pytest.raises(ValueError):
        mod.assert_seed_safety([("deity", "Pangaea", 900001, 10)])
    with pytest.raises(ValueError):
        mod.assert_seed_safety([("emperor", "Pangaea", 970010, 10)])
    with pytest.raises(ValueError):
        mod.assert_seed_safety([("immortal", "Pangaea", 1051100, 10)])


def test_arb1136_all_static_certs_valid_and_env_contract_passes():
    mod = _load_mod()
    certs = mod.verify_all_cached_certs(mod.STATIC_CKPTS)
    assert set(certs.keys()) == {
        "tight_awr_perm",
        "ased_from_tight",
        "cg_ndd_real",
        "cg_ndd_perm",
        "cppo50t_u1_real",
        "cppo50t_imm_deity_real",
    }
    for info in certs.values():
        assert info["ok"] is True
        assert float(info["parity"]) < 5e-5
    env = mod.build_arm_env()
    assert env["CIV5_FC_VARLEN_WORLD"] == "1"
    assert "CIV5_FC_ENSEMBLE_WEIGHTS" not in env


def test_arb1136_dynamic_discovery_fails_closed_on_uncertified_fulltrunk(tmp_path: Path):
    mod = _load_mod()
    s5 = tmp_path / "arb1135_summary.json"
    s5.write_text(json.dumps({
        "causal_gate": {"pass_causal_gate": True, "delta_mid": 0.025},
        "cert_real": {"ok": False, "cert_path": str(tmp_path / "missing.json")},
        "arms": {"fulltrunk_imm_deity_real": {"cvfc": str(tmp_path / "missing.cvfc")}},
    }))
    s1 = tmp_path / "arb1131_summary.json"
    s1.write_text(json.dumps({
        "by_difficulty": {
            "immortal": {
                "arms": {
                    "tight_awr_perm": {"win_rate_pct": 11.11},
                    "cppo50t_imm_deity_real": {"win_rate_pct": 14.44},
                }
            }
        }
    }))
    ckpts, best_imm, diag = mod.discover_dynamic_arms(arb1131_summary_path=s1, arb1135_summary_path=s5)
    assert "fulltrunk_imm_deity_real" not in ckpts
    assert best_imm == "cppo50t_imm_deity_real"
    assert diag["arb1135"]["sha_cert_verified"] is False
    slice_arms, policies = mod.build_slice_arms_and_policies(list(ckpts.keys()), best_imm)
    assert "fulltrunk_imm_deity_real" not in policies
    assert policies["bm1_diff_map_moe_v3_rl"][("immortal", "Pangaea")] == "cppo50t_imm_deity_real"
    assert policies["bm1_diff_map_moe_v3_rl"][("emperor", "Pangaea")] == "tight_awr_perm"
    assert policies["bm1_diff_map_moe_v3_rl"][("emperor", "Continents")] == "cppo50t_u1_real"
    assert policies["bm1_diff_map_moe_v3_hybrid"][("emperor", "Continents")] == "cg_ndd_real"
    assert policies["bm1_diff_map_moe_v3_hybrid"][("emperor", "Archipelago")] == "cppo50t_u1_real"
    # Verify every routed policy arm is actually scheduled in its slice
    for pol, rt in policies.items():
        for sk, arm in rt.items():
            assert arm in slice_arms[sk], f"{pol} routes {sk} -> {arm} not in {slice_arms[sk]}"
