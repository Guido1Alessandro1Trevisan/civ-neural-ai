#!/usr/bin/env python3
"""Unit & live v17 binary smoke tests for multi-policy portfolio receding-horizon search (arb1159)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import fc_online_actor_worker as worker_mod  # noqa: E402
import fc_p0_teacher_ceiling as p0  # noqa: E402

BIN = ROOT / "runs/bin/v17-tactsearch-avx2"
TIGHT = ROOT / "runs/arb1074_tight_critic_awr_2xa100/tight_critic_awr_perm/student_critic_awr_bridge_head.cvfc"
RL = ROOT / "runs/arb1129_imm_deity_50t_cppo_2xa100/cppo50t_imm_deity_real/student_critic_awr_bridge_head_u1.cvfc"
CG = ROOT / "runs/arb1101_cg_ndd_2xa100/cg_ndd_real/student_cg_ndd_bridge_head_u1.cvfc"
DB = Path("/home/guido/civ5-work/data/equal.db")
LUA = Path("/home/guido/civ5-work/data/lua")


def test_load_and_materialize_portfolio_dedupes_and_enforces_greedy_slot0(tmp_path: Path) -> None:
    c0 = tmp_path / "a" / "model.cvfc"
    c1 = tmp_path / "b" / "model.cvfc"
    c2 = tmp_path / "c" / "other.cvfc"
    for p in (c0, c1, c2):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"cvfc")

    good_cfg = tmp_path / "good.json"
    good_cfg.write_text(json.dumps([
        {"name": "tight_greedy", "checkpoint": str(c0), "temp": 0.0},
        {"name": "rl_greedy", "checkpoint": str(c1), "temp": 0.0},
        {"name": "ens3_prob", "checkpoint": str(c0), "ensemble_weights": [str(c1), str(c2)], "ensemble_mode": "prob", "temp": 0.0},
    ]), encoding="utf-8")

    specs = p0.load_portfolio_specs(good_cfg)
    assert len(specs) == 3
    uploads, remote_specs = p0.materialize_remote_portfolio(specs, "/tmp/rr/weights")
    assert len(uploads) == 3
    # Same filename in different dirs must receive distinct collision-free remote basenames
    rnames = [rn for _, rn in uploads]
    assert len(set(rnames)) == 3
    assert remote_specs[0]["checkpoint"] != remote_specs[1]["checkpoint"]
    assert remote_specs[2]["checkpoint"] == remote_specs[0]["checkpoint"]
    assert remote_specs[2]["ensemble_weights"] == [remote_specs[1]["checkpoint"], f"/tmp/rr/weights/{rnames[2]}"]
    assert remote_specs[2]["ensemble_mode"] == "prob"

    # Non-greedy slot 0 must be rejected
    bad_cfg = tmp_path / "bad.json"
    bad_cfg.write_text(json.dumps([
        {"name": "stoch_slot0", "checkpoint": str(c0), "temp": 0.2},
        {"name": "rl_greedy", "checkpoint": str(c1), "temp": 0.0},
    ]), encoding="utf-8")
    with pytest.raises(ValueError, match="greedy anchor"):
        p0.load_portfolio_specs(bad_cfg)


def test_live_v17_portfolio_receding_smoke() -> None:
    if not (BIN.is_file() and TIGHT.is_file() and RL.is_file() and CG.is_file() and DB.is_file() and LUA.is_dir()):
        pytest.skip("Local v17 binary / checkpoints / data not present")
    lua_flags = worker_mod._discover_lua_flags(LUA)
    specs = [
        {"name": "tight_g0", "checkpoint": str(TIGHT), "temp": 0.0, "ensemble_weights": [], "ensemble_mode": ""},
        {"name": "rl_g0", "checkpoint": str(RL), "temp": 0.0, "ensemble_weights": [], "ensemble_mode": ""},
        {"name": "ens3_prob_g0", "checkpoint": str(TIGHT), "temp": 0.0, "ensemble_weights": [str(RL), str(CG)], "ensemble_mode": "prob"},
    ]
    res = p0.run_receding_horizon_game(
        seed=1749901,
        map_name="Pangaea.lua",
        arm="receding_portfolio_k6",
        temps=(),
        horizon=10,
        max_turns=20,
        binary=str(BIN),
        db_path=str(DB),
        lua_root=str(LUA),
        lua_flags=lua_flags,
        checkpoint=str(TIGHT),
        inner_workers=3,
        opp_handicap="HANDICAP_IMMORTAL",
        use_v26_env=True,
        reseed_verify=True,
        record_ei_reseed=True,
        unit_order_keep_prob=1.0,
        portfolio_specs=specs,
    )
    assert res["ok"] is True
    assert int(res["cp_leak"]) == 0
    assert res["n_segments"] >= 2
    assert sum((res.get("slot_pick_counts") or {}).values()) == res["n_segments"]
    assert isinstance(res.get("_ei_recs"), dict)
