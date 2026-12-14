from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path("/home/guido/civ-main")


def _load_mod():
    spec = importlib.util.spec_from_file_location(
        "arb1131_run_eval",
        ROOT / "runs/arb1131_imm_deity_closed_loop_eval/run_eval.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_arb1131_seed_safety_and_slices():
    mod = _load_mod()
    mod.assert_seed_safety(mod.SLICES)
    assert len(mod.SLICES) == 6
    assert sum(n for _, _, _, n in mod.SLICES) == 360
    diffs = [d for d, _, _, _ in mod.SLICES]
    assert diffs.count("immortal") == 3
    assert diffs.count("deity") == 3


def test_arb1131_discovery_fail_closed_and_rule7(tmp_path: Path):
    mod = _load_mod()
    fake_ckpt = tmp_path / "cand.cvfc"
    fake_ckpt.write_bytes(b"CVFC")

    # Case 1: both missing -> fail closed (only control)
    arms, diag = mod.discover_imm_deity_arms(
        arb1129_summary_path=tmp_path / "missing_1129.json",
        arb1130_state_path=tmp_path / "missing_1130.json",
        run_cert_if_needed=False,
    )
    assert [a["name"] for a in arms] == ["tight_awr_perm"]
    assert diag["arb1129"]["status"] == "missing"
    assert diag["arb1130"]["status"] == "missing"

    # Case 2: arb1129 failed causal gate & arb1130 Rule #7 recommend_skip_final_eval=True -> fail closed
    s1129 = tmp_path / "s1129.json"
    s1129.write_text(json.dumps({
        "causal_gate": {"pass_causal_gate": False},
        "cert_real": {"ok": True},
        "arms": {"cppo50t_imm_deity_real": {"cvfc": str(fake_ckpt)}},
    }), encoding="utf-8")
    st1130 = tmp_path / "st1130.json"
    st1130.write_text(json.dumps({
        "gens_completed": 2,
        "best_gen": 1,
        "stop_reason": "rule7_stop:smoke_gate_drop",
        "recommend_skip_final_eval": True,
        "best_cvfc": str(fake_ckpt),
    }), encoding="utf-8")
    arms2, _ = mod.discover_imm_deity_arms(
        arb1129_summary_path=s1129,
        arb1130_state_path=st1130,
        run_cert_if_needed=False,
    )
    assert [a["name"] for a in arms2] == ["tight_awr_perm"]

    # Case 3: arb1129 passes causal gate + cert AND arb1130 passes Rule #7 -> discovers both + ref
    s1129.write_text(json.dumps({
        "causal_gate": {"pass_causal_gate": True},
        "cert_real": {"ok": True},
        "cert_perm": {"ok": True},
        "arms": {
            "cppo50t_imm_deity_real": {"cvfc": str(fake_ckpt)},
            "cppo50t_imm_deity_perm": {"cvfc": str(fake_ckpt)},
        },
    }), encoding="utf-8")
    st1130.write_text(json.dumps({
        "gens_completed": 4,
        "best_gen": 3,
        "stop_reason": "max_gens_reached",
        "recommend_skip_final_eval": False,
        "best_cvfc": str(fake_ckpt),
    }), encoding="utf-8")
    arms3, _ = mod.discover_imm_deity_arms(
        arb1129_summary_path=s1129,
        arb1130_state_path=st1130,
        run_cert_if_needed=False,
    )
    names3 = [a["name"] for a in arms3]
    assert "tight_awr_perm" in names3
    assert "cppo50t_imm_deity_real" in names3
    assert "cppo50t_imm_deity_perm" in names3
    assert "imm_deity_ges_g03" in names3


def test_arb1131_paired_stats_exact():
    mod = _load_mod()
    base = {
        ("deity", "Pangaea", 1): {"official_win": False, "cap_lost": True},
        ("deity", "Pangaea", 2): {"official_win": False, "cap_lost": True},
        ("deity", "Pangaea", 3): {"official_win": True, "cap_lost": False},
    }
    cand = {
        ("deity", "Pangaea", 1): {"official_win": True, "cap_lost": False},
        ("deity", "Pangaea", 2): {"official_win": False, "cap_lost": False},
        ("deity", "Pangaea", 3): {"official_win": True, "cap_lost": False},
    }
    p = mod._paired(base, cand)
    assert p["n_paired"] == 3
    assert p["win_gained"] == 1 and p["win_lost"] == 0
    assert p["cap_gained"] == 2 and p["cap_lost"] == 0


def test_bug296_arb1131_certify_local_v17_strict_real_fow_api(monkeypatch, tmp_path: Path):
    """Bug #296: verify certify_local_v17_strict uses real fc_local_fow_cert.certify_arm
    and valid probe constants (not nonexistent FRONTIER_WATER_PROBES/run_local_fow_certificate)."""
    import inspect
    import fc_local_fow_cert as fow_cert

    mod = _load_mod()
    sig = inspect.signature(fow_cert.certify_arm)
    seen = []

    def _fake_certify_arm(**kwargs):
        sig.bind(**kwargs)
        seen.append(kwargs)
        return {"passed": False, "reasons": ["mock"], "parity": {"max_abs_diff": 1e-6}}

    monkeypatch.setattr(mod.fow_cert, "certify_arm", _fake_certify_arm)
    fake_ckpt = tmp_path / "ges.cvfc"
    fake_ckpt.write_bytes(b"CVFC")
    cache = tmp_path / "cert_cache.json"
    out = mod.certify_local_v17_strict(fake_ckpt, cache, "unit_test")
    assert out["ok"] is False
    assert len(seen) == 5
    assert seen[0]["key"].endswith("_war_t115")
    assert cache.is_file()


def test_arb1131_strict_cert_fallback_selects_certified_prior_gen(monkeypatch, tmp_path: Path):
    """If best_gen fails strict v17 cert, fall back to gen03 ONLY if strictly certified; fail closed if none pass."""
    mod = _load_mod()
    for g in (2, 3, 4):
        d = tmp_path / f"gen{g:02d}"
        d.mkdir()
        (d / "es_real.cvfc").write_bytes(f"CVFC_G{g}".encode())
    st1130 = tmp_path / "state.json"
    st1130.write_text(json.dumps({
        "gens_completed": 4,
        "best_gen": 4,
        "stop_reason": "completed_all_gens",
        "recommend_skip_final_eval": False,
        "best_cvfc": str(tmp_path / "gen04" / "es_real.cvfc"),
    }), encoding="utf-8")

    calls = []

    def _fake_cert_g3_pass(ckpt: Path, cache: Path, tag: str):
        calls.append(tag)
        ok = tag.endswith("g03")
        return {"ok": ok, "ckpt": str(ckpt), "probe_set": "alt_3map" if ok else "war_t115"}

    monkeypatch.setattr(mod, "certify_local_v17_strict", _fake_cert_g3_pass)
    arms, diag = mod.discover_imm_deity_arms(
        arb1129_summary_path=tmp_path / "missing_1129.json",
        arb1130_state_path=st1130,
        run_cert_if_needed=True,
    )
    assert calls == ["arb1130_g04", "arb1130_g03"]
    assert any(a["name"] == "imm_deity_ges_g03" and a["role"] == "challenger_arb1130_ges_cert_fallback" for a in arms)
    assert diag["arb1130"]["selected_gen"] == 3

    # If ALL gens fail strict cert -> fail closed (control only)
    monkeypatch.setattr(mod, "certify_local_v17_strict", lambda ckpt, cache, tag: {"ok": False})
    arms_fail, _ = mod.discover_imm_deity_arms(
        arb1129_summary_path=tmp_path / "missing_1129.json",
        arb1130_state_path=st1130,
        run_cert_if_needed=True,
    )
    assert [a["name"] for a in arms_fail] == ["tight_awr_perm"]

