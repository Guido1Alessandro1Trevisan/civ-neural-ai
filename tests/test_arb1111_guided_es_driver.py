"""Unit tests for arb1111 Surgical-Delta Bridge-Scope Guided ES driver."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def _load_driver():
    p = Path("/home/guido/civ-main/runs/arb1111_guided_es_surgical_bridge/driver.py")
    spec = importlib.util.spec_from_file_location("arb1111_driver", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_arb1111_selects_winning_parent_and_avoids_duplicate_guided_delta(tmp_path: Path):
    drv = _load_driver()
    ckpts = {}
    for name in (
        "tight_awr_perm",
        "cg_ndd_real",
        "cg_ndd_perm",
        "egcd_v2_from_tight",
        "ased_from_tight",
        "ased_from_cppo",
        "trifix_merge_from_tight",
    ):
        f = tmp_path / f"{name}.cvfc"
        f.write_bytes(b"cvfc")
        ckpts[name] = f

    f103 = tmp_path / "arb1103_final.json"
    f103.write_text(
        json.dumps(
            {
                "pooled": {
                    "tight_awr_perm": {"win_rate_pct": 18.0},
                    "cg_ndd_real": {"win_rate_pct": 21.8},
                    "cg_ndd_perm": {"win_rate_pct": 20.9},
                    "egcd_v2_from_tight": {"win_rate_pct": 19.1},
                }
            }
        ),
        encoding="utf-8",
    )
    f110 = tmp_path / "arb1110_final.json"
    f110.write_text(
        json.dumps(
            {
                "paired_pooled": {
                    "ased_from_tight_vs_tight_awr_perm": {"win": {"delta_pp": 2.5}},
                    "trifix_merge_from_tight_vs_tight_awr_perm": {"win": {"delta_pp": 5.2}},
                }
            }
        ),
        encoding="utf-8",
    )

    pname, pckpt, gspecs, diag = drv.select_base_and_guided_specs(
        arb1103_path=f103, arb1110_path=f110, ckpt_map=ckpts
    )
    assert pname == "trifix_merge_from_tight"
    assert pckpt == ckpts["trifix_merge_from_tight"].resolve()
    assert len(gspecs) >= 3
    for gs in gspecs:
        assert not gs.startswith(f"{pckpt}:")
        assert gs.endswith(f":{ckpts['tight_awr_perm'].resolve()}")


def test_arb1111_fallback_to_tight_when_no_arm_lifts(tmp_path: Path):
    drv = _load_driver()
    ckpts = {
        "tight_awr_perm": tmp_path / "tight.cvfc",
        "cg_ndd_real": tmp_path / "cg_real.cvfc",
        "cg_ndd_perm": tmp_path / "cg_perm.cvfc",
        "egcd_v2_from_tight": tmp_path / "egcd.cvfc",
        "ased_from_tight": tmp_path / "ased_t.cvfc",
        "ased_from_cppo": tmp_path / "ased_c.cvfc",
        "trifix_merge_from_tight": tmp_path / "trifix.cvfc",
    }
    for f in ckpts.values():
        f.write_bytes(b"cvfc")

    f103 = tmp_path / "arb1103_final.json"
    f103.write_text(json.dumps({"paired_vs_base": {"cg_ndd_real": {"delta_wr_pp": -0.5}}}), encoding="utf-8")
    pname, pckpt, gspecs, _ = drv.select_base_and_guided_specs(
        arb1103_path=f103, arb1110_path=tmp_path / "missing.json", ckpt_map=ckpts
    )
    assert pname == "tight_awr_perm"
    assert pckpt == ckpts["tight_awr_perm"].resolve()
    assert len(gspecs) >= 3


def test_arb1111_seed_range_disjoint_from_protected_panels():
    drv = _load_driver()
    start = drv.SEED_BASE
    end = start + drv.G_MAX * drv.N_PAIRS * drv.SEEDS - 1
    assert end < 900001 or start > 900036
    assert end < 970001 or start > 970072
    assert drv.PARAM_SCOPE == "bridge"
    assert drv.FITNESS_MODE == "v4_deity_balanced"
    assert drv.BUDGET_FLOOR >= 300.0


def test_arb1111_real_disk_guided_deltas_resolved():
    drv = _load_driver()
    _, _, gspecs, _ = drv.select_base_and_guided_specs()
    assert len(gspecs) >= 3, f"Expected >=3 real on-disk surgical/RL guided deltas, got {gspecs}"
