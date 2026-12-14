"""Unit tests for arb1143 closed-loop BM2 breakthrough arbitration driver."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOD_PATH = ROOT / "runs/arb1143_bm2_surgical_and_fulltrunk_closed_loop_eval/run_eval.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("arb1143_run_eval", MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_seed_safety_disjoint_from_all_protected_and_prior_panels():
    mod = _load_mod()
    mod.assert_seed_safety(mod.SLICES)
    assert sum(c for _, _, _, c in mod.SLICES) == 360
    # Ensure overlap with sealed Deity or arb1138 raises ValueError
    try:
        mod.assert_seed_safety([("deity", "Pangaea", 900001, 10)])
        assert False, "Expected ValueError on sealed Deity overlap"
    except ValueError:
        pass
    try:
        mod.assert_seed_safety([("emperor", "Pangaea", 1053001, 10)])
        assert False, "Expected ValueError on arb1138 overlap"
    except ValueError:
        pass


def test_fail_closed_discovery_verifies_sha_frontier_and_gates(tmp_path: Path):
    mod = _load_mod()

    mod.BIN = tmp_path / "engine"
    mod.BIN.write_bytes(b"engine")

    def _make_ckpt_and_cert(name: str, *, passed=True, frontier=True, parity=1e-6, tamper_sha=False):
        ck = tmp_path / f"{name}.cvfc"
        ck.write_bytes(f"weights-{name}".encode())
        sha = hashlib.sha256(ck.read_bytes()).hexdigest()
        cert_p = tmp_path / f"{name}_cert.json"
        cert_p.write_text(json.dumps({
            "passed": passed,
            "frontier_water_passed": frontier,
            "parity": {"max_abs_diff": parity, "feat_dtype": "fp32", "n_checked": 200},
            "engine_sha256": hashlib.sha256(mod.BIN.read_bytes()).hexdigest(),
            "checkpoint_sha256": ("0" * 64) if tamper_sha else sha,
        }))
        return ck, cert_p

    inc = tmp_path / "tight.cvfc"
    inc.write_bytes(b"incumbent")

    # ss_conv passes everything; early_growth has tampered SHA -> MUST be rejected
    ck_ss, cp_ss = _make_ckpt_and_cert("ss_conv")
    ck_eg, cp_eg = _make_ckpt_and_cert("early_growth", tamper_sha=True)
    s1142 = tmp_path / "s1142.json"
    s1142.write_text(json.dumps({
        "ss_ready": True,
        "eg_ready": True,
        "arms": {"surgical_ss_conv": {"cvfc": str(ck_ss)}, "surgical_early_growth": {"cvfc": str(ck_eg)}},
        "certs": {
            "surgical_ss_conv": {"ok": True, "frontier": True, "cert_path": str(cp_ss)},
            "surgical_early_growth": {"ok": True, "frontier": True, "cert_path": str(cp_eg)},
        },
    }))

    # arb1140 passes real_ready + bug298_tail_clean + cert
    ck_ft, cp_ft = _make_ckpt_and_cert("ft_real")
    s1140 = tmp_path / "s1140.json"
    s1140.write_text(json.dumps({
        "real_ready": True,
        "causal_gate": {"bug298_tail_clean": True, "delta_mid": 0.021},
        "arms": {"ft_clampend_real": {"cvfc": str(ck_ft)}},
        "cert_real": {"ok": True, "frontier": True, "cert_path": str(cp_ft)},
    }))

    # arb1139 fails frontier_water_passed -> MUST be rejected
    ck_ks, cp_ks = _make_ckpt_and_cert("ks_real", frontier=False)
    s1139 = tmp_path / "s1139.json"
    s1139.write_text(json.dumps({
        "kickstart_gate": {"pass_kickstart_gate": True, "delta_mid": 0.013},
        "arms": {"ens4_kickstart_real": {"cvfc": str(ck_ks)}},
        "cert_real": {"ok": True, "frontier": True, "cert_path": str(cp_ks)},
    }))

    arms, diag = mod.discover_certified_arms(
        s1142, s1140, s1139, inc,
        arb1146_summary_path=tmp_path / "missing_1146.json",
        arb1144_summary_path=tmp_path / "missing_1144.json",
        arb1145_summary_path=tmp_path / "missing_1145.json",
    )
    names = [a["name"] for a in arms]
    assert names == ["tight_awr_perm", "surgical_ss_conv", "ft_clampend_real"]
    assert diag["surgical_early_growth"]["cert_verified"] is False
    assert "sha_mismatch" in diag["surgical_early_growth"]["reason"]
    assert diag["ens4_kickstart_real"]["cert_verified"] is False
    assert diag["ens4_kickstart_real"]["reason"] == "cert_json_frontier_water_not_true"

    original = json.loads(cp_ss.read_text())
    for key in ("checkpoint_sha256", "engine_sha256"):
        broken = dict(original)
        del broken[key]
        cp_ss.write_text(json.dumps(broken))
        assert not mod.verify_cert_artifact(ck_ss, {"ok": True, "frontier": True, "cert_path": cp_ss})[0]
    cp_ss.write_text(json.dumps(original))

    # Verify arb1145 preference + surgical_early_defense discovery
    ck_ed, cp_ed = _make_ckpt_and_cert("early_defense")
    s1145 = tmp_path / "s1145.json"
    s1145.write_text(json.dumps({
        "ss_ready": False,
        "eg_ready": False,
        "ed_ready": True,
        "arms": {"surgical_early_defense": {"cvfc": str(ck_ed)}},
        "certs": {"surgical_early_defense": {"ok": True, "frontier": True, "cert_path": str(cp_ed)}},
    }))
    arms2, diag2 = mod.discover_certified_arms(
        s1142, s1140, s1139, inc,
        arb1146_summary_path=tmp_path / "missing_1146.json",
        arb1144_summary_path=tmp_path / "missing_1144.json",
        arb1145_summary_path=s1145,
    )
    assert [a["name"] for a in arms2] == ["tight_awr_perm", "surgical_early_defense", "surgical_ss_conv", "ft_clampend_real"]
    assert diag2["surgical_early_defense"]["cert_verified"] is True


def test_paired_stats_holm_and_mechanism_aggregation():
    mod = _load_mod()
    st = mod.paired_binary_stats([0, 0, 1, 0, 0, 0], [1, 1, 0, 1, 1, 1])
    assert st["gains"] == 5 and st["losses"] == 1
    assert st["delta_pp"] == round((4 / 6) * 100.0, 2)
    adj = mod.holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.20})
    assert adj["a"] == 0.03 and adj["b"] == 0.08 and adj["c"] == 0.20

    agg = mod.aggregate_rows([
        {"official_win": True, "cap_lost": False, "apollo_done_turn": 200, "end_turn": 240, "ss_parts_added": 6, "victory_type": "SPACE", "major_combat_kills": 10, "major_combat_losses": 5, "t100_cities": 4, "t100_workers": 3, "t200_sci": 500, "cp_leak": 0},
        {"official_win": False, "cap_lost": False, "apollo_done_turn": 205, "end_turn": 250, "ss_parts_added": 5, "major_combat_kills": 4, "major_combat_losses": 5, "t100_cities": 3, "t100_workers": 2, "t200_sci": 400, "cp_leak": 0},
    ])
    assert agg["wins"] == 1 and agg["apollo"] == 2 and agg["ap_to_win_rate"] == 0.5
    assert agg["med_ap_to_launch_turns"] == 40.0 and agg["ss5_kept_losses"] == 1
