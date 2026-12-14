"""Regression tests for arb1155 clean unconfounded BM1 ens3_imm_def_prob eval driver."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_arb1155_module():
    p = REPO_ROOT / "runs/arb1155_bm1_ens3_imm_def_clean_v26/run_eval.py"
    if not p.is_file():
        pytest.skip("runs/arb1155_bm1_ens3_imm_def_clean_v26/run_eval.py not present")
    spec = importlib.util.spec_from_file_location("arb1155_run_eval", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_arb1155_strict_v26_env_and_seed_safety() -> None:
    mod = _load_arb1155_module()
    mod.assert_seed_safety()
    env = mod.build_strict_v26_env()
    assert env["CIV5_FC_VARLEN_WORLD"] == "1"
    assert env["CIV5_FC_V26_SPACE_CONV"] == "1"
    assert "CIV5_FC_ENSEMBLE_WEIGHTS" not in env


def test_arb1155_summarize_paired_mcnemar() -> None:
    mod = _load_arb1155_module()
    ctrl = [
        {"seed": 1, "official_win": True, "cap_lost": False, "ss_parts_added": 6, "kills_total": 10, "losses_total": 10, "cp_leak": 0},
        {"seed": 2, "official_win": False, "cap_lost": True, "ss_parts_added": 0, "kills_total": 5, "losses_total": 10, "cp_leak": 0},
        {"seed": 3, "official_win": False, "cap_lost": True, "ss_parts_added": 2, "kills_total": 5, "losses_total": 10, "cp_leak": 0},
    ]
    cand = [
        {"seed": 1, "official_win": True, "cap_lost": False, "ss_parts_added": 6, "kills_total": 12, "losses_total": 10, "cp_leak": 0},
        {"seed": 2, "official_win": True, "cap_lost": False, "ss_parts_added": 6, "kills_total": 12, "losses_total": 8, "cp_leak": 0},
        {"seed": 3, "official_win": True, "cap_lost": False, "ss_parts_added": 6, "kills_total": 10, "losses_total": 10, "cp_leak": 0},
    ]
    res = mod.summarize_paired(ctrl, cand)
    assert res["n_pairs"] == 3
    assert res["discordant_gain"] == 2
    assert res["discordant_loss"] == 0
    assert res["delta_pp"] == pytest.approx(66.67, abs=0.02)
    assert res["cp_leaks"] == 0
