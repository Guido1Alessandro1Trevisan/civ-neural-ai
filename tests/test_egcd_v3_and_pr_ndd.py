#!/usr/bin/env python3
"""Unit tests for EGCD-v3 (happiness + early-turn cutoff gate) & PR-NDD (proactive deterrence gate)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_critic_gated_defense_distill as cg  # noqa: E402
import fc_early_growth_citizen_distill as egcd  # noqa: E402


def test_egcd_v3_happiness_and_turn_cutoff_masks() -> None:
    n, c = 6, 8
    sub = np.full(n, egcd.SUB_CITY_CITIZENS, dtype=np.int64)
    turns = np.array([20, 35, 42, 43, 55, 30], dtype=np.int64)
    cm = np.ones((n, c), dtype=bool)
    cf = np.zeros((n, c, 12), dtype=np.float32)
    cf[:, egcd.IDX_FOCUS_FOOD, 0] = 1.0  # happy, pop<12, non-settler, non-threat
    cf[:, egcd.IDX_FOCUS_PRODUCTION, 0] = 0.0
    # Row 5 is settler/threat
    cf[5, egcd.IDX_FOCUS_FOOD, 0] = 0.0
    cf[5, egcd.IDX_FOCUS_PRODUCTION, 0] = 1.0

    # world_feat[:, 0, 10] = excess_happiness / 20.0
    wf = np.zeros((n, 4, 24), dtype=np.float32)
    # Row 0: hap=6 (T20 -> TARGET)
    # Row 1: hap=2 (T35 -> EXCLUDED by hap>=3!)
    # Row 2: hap=3 (T42 -> TARGET boundary)
    # Row 3: hap=8 (T43 -> EXCLUDED by max_turn=42!)
    # Row 4: hap=8 (T55 -> EXCLUDED by max_turn=42!)
    # Row 5: hap=8 (T30, settler -> EXCLUDED)
    wf[:, 0, 10] = np.array([6.0, 2.0, 3.0, 8.0, 8.0, 8.0], dtype=np.float32) / 20.0

    m = egcd.compute_early_growth_citizen_masks_np(
        sub, turns, cf, cm, max_turn=42, world_feat=wf, min_excess_happiness=3.0
    )
    assert m["is_growth_target"].tolist() == [True, False, True, False, False, False]
    assert m["is_low_hap_excluded"].tolist() == [False, True, False, False, False, False]
    assert m["is_post_max_turn"].tolist() == [False, False, False, True, True, False]
    assert m["is_settler_or_threat"].tolist() == [False, False, False, False, False, True]
    assert m["food_tilt"][:, egcd.IDX_FOCUS_FOOD].tolist() == [1.0, 0.0, 1.0, 0.0, 0.0, 0.0]

    # Backward-compatibility: default min_excess_happiness=-999 does not filter Row 1
    m_legacy = egcd.compute_early_growth_citizen_masks_np(sub, turns, cf, cm, max_turn=42)
    assert m_legacy["is_growth_target"].tolist() == [True, True, True, False, False, False]


def test_pr_ndd_proactive_deterrence_gate_fow_safe_and_selective() -> None:
    n = 8
    wf = np.zeros((n, 4, 24), dtype=np.float32)
    turns = np.array([15, 35, 35, 65, 65, 65, 120, 65], dtype=np.int64)
    subs = np.array([1, 1, 1, 1, 3, 1, 1, 10], dtype=np.int64)

    def _set_row(i: int, cities: float, gpt: float, mil: float, wars: float) -> None:
        wf[i, 0, 2] = math.log1p(cities) / 3.0
        wf[i, 0, 5] = gpt / 100.0
        wf[i, 0, 12] = math.log1p(mil) / 4.0
        wf[i, 0, 15] = wars / 4.0

    _set_row(0, 1, 5.0, 1, 0)   # T15 < min_turn=20 -> 0
    _set_row(1, 2, 5.0, 1, 0)   # T35, 2c, 1 mil (target=2.5) -> POSITIVE!
    _set_row(2, 2, 5.0, 5, 0)   # T35, 2c, 5 mil (adequate!) -> 0!
    _set_row(3, 3, -5.0, 1, 0)  # T65, insolvent gpt=-5 < -2 -> 0!
    _set_row(4, 3, 10.0, 2, 0)  # T65, SUB 3, 3c, 2 mil (target~4.29) -> POSITIVE!
    _set_row(5, 3, 10.0, 1, 1)  # T65, at war -> 0 (handled by reactive critic gate)
    _set_row(6, 4, 20.0, 1, 0)  # T120 > max_turn=105 -> 0!
    _set_row(7, 3, 10.0, 1, 0)  # T65, SUB 10 (OP_DEFEND_CITY reactive-only) -> 0!

    g = cg.compute_proactive_deterrence_gate_np(wf, turns, subs, min_turn=20, max_turn=105, min_gpt=-2.0)
    assert g[0] == 0.0
    assert 0.5 < g[1] <= 1.0
    assert g[2] == 0.0
    assert g[3] == 0.0
    assert 0.7 < g[4] <= 1.0
    assert g[5] == 0.0
    assert g[6] == 0.0
    assert g[7] == 0.0


def test_bug276_fow_cert_catches_probe_exception_fail_closed(monkeypatch, tmp_path) -> None:
    """Bug #276 regression: probe AssertionError (e.g. early seat elimination on retry turn)
    must fail closed as passed=False with probe_exception reason instead of crashing certify_arm."""
    import fc_local_fow_cert as fow_cert

    bin_p = tmp_path / "bin"
    ckpt_p = tmp_path / "ckpt.cvfc"
    bin_p.write_bytes(b"bin")
    ckpt_p.write_bytes(b"ckpt")
    out_j = tmp_path / "cert.json"

    def _boom(*args, **kwargs):
        raise AssertionError("seat eliminated before turn")

    monkeypatch.setattr(fow_cert, "run_probe", _boom)
    res = fow_cert.certify_arm(
        key="bug276_test",
        binary=bin_p,
        checkpoint=ckpt_p,
        env_overrides={},
        out_json=out_j,
        probes=[(991025, "Pangaea", 90)],
    )
    assert res["passed"] is False
    assert any("probe_exception 991025@90" in r for r in res["reasons"])
    assert out_j.is_file()

