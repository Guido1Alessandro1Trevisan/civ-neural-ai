"""Unit tests for arb1114 PR-NDD + EGCD-v3 + TRI-FIX-v2 evaluation harness invariants."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MOD_PATH = ROOT / "runs/arb1114_bm2_pr_ndd_egcd_v3_trifix_v2_eval/run_eval.py"


def _load_mod():
    if not MOD_PATH.is_file():
        pytest.skip("arb1114 not created")
    spec = importlib.util.spec_from_file_location("arb1114_eval", MOD_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_arb1114_seed_panels_disjoint_from_protected_and_prior():
    mod = _load_mod()
    forbidden = [
        (900001, 900036),   # sealed Deity
        (970001, 970072),   # promotion panel
        (1044001, 1044450), # arb1103
        (1045001, 1045360), # arb1108
        (1046001, 1046360), # arb1110
        (1540001, 1542880), # arb1111
    ]
    seen = set()
    for _diff, start, n in mod.PANELS:
        end = start + n - 1
        for f0, f1 in forbidden:
            assert end < f0 or start > f1, f"arb1114 panel {start}..{end} overlaps {f0}..{f1}"
        for s in range(start, end + 1):
            assert s not in seen
            seen.add(s)
    assert len(seen) == 450


def test_arb1114_cert_tight_exists_and_matches():
    mod = _load_mod()
    if mod.C_TIGHT.is_file() and mod.BIN.is_file():
        assert mod.CERT_TIGHT.is_file(), f"Missing CERT_TIGHT: {mod.CERT_TIGHT}"
        assert mod.cert_matches(mod.CERT_TIGHT, mod.C_TIGHT) is not None


def test_arb1114_discovers_arb1113_arms_schema(tmp_path: Path):
    mod = _load_mod()
    fake_pr = tmp_path / "pr.cvfc"
    fake_eg = tmp_path / "eg.cvfc"
    fake_as = tmp_path / "as.cvfc"
    for p in (fake_pr, fake_eg, fake_as):
        p.write_bytes(b"cvfc")
    d113 = tmp_path / "arb1113"
    d107 = tmp_path / "arb1107"
    d113.mkdir()
    d107.mkdir()
    (d113 / "summary.json").write_text(
        json.dumps(
            {
                "all_ok": True,
                "arms": {
                    "pr_ndd_from_tight": {
                        "ok": True,
                        "out_cvfc": str(fake_pr),
                        "summary": {"final": {"pass_gate": True}},
                    },
                    "egcd_v3_from_tight": {
                        "ok": True,
                        "out_cvfc": str(fake_eg),
                        "summary": {"final": {"pass_growth_gate": True, "p_food_stu_t0_max": 0.85, "p_food_stu_low_hap": 0.12}},
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (d107 / "summary.json").write_text(
        json.dumps(
            {
                "all_ok": True,
                "results": {
                    "ased_from_tight": {
                        "ok": True,
                        "out_cvfc": str(fake_as),
                        "summary": {"final": {"pass_ased_gate": True}},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    specs, meta = mod.discover_and_build_candidates(dry_run=True, arb1113_dir=d113, arb1107_dir=d107)
    names = [s[0] for s in specs]
    assert names == ["tight_awr_perm", "pr_ndd_from_tight", "egcd_v3_from_tight"]
    assert meta["trifix_v2_components_found"] == ["pr_ndd", "egcd_v3", "ased"]
