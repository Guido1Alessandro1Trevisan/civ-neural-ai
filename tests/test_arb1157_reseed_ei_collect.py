from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import fc_online_actor_worker as worker_mod
import fc_p0_teacher_ceiling as p0
import fc_tactical_ei_diagnostic as ei


def test_parse_handicap_specs_disjoint_and_safe() -> None:
    specs = p0.parse_handicap_specs("HANDICAP_EMPEROR:16,HANDICAP_IMMORTAL:8", 12, 1731001)
    assert specs == [
        ("HANDICAP_EMPEROR", 16, 1731001),
        ("HANDICAP_IMMORTAL", 8, 1732001),
    ]
    assert p0._handicap_to_diff_id("HANDICAP_EMPEROR") == 2
    assert p0._handicap_to_diff_id("HANDICAP_IMMORTAL") == 3
    assert p0._handicap_to_diff_id("HANDICAP_DEITY") == 4

    s_emp = {s for s, _ in p0.make_matched_king_seeds(16, seed_base=1731001)}
    s_imm = {s for s, _ in p0.make_matched_king_seeds(8, seed_base=1732001)}
    protected = set(range(900001, 900037)) | set(range(970001, 970073))
    assert len(s_emp) == 48 and len(s_imm) == 24
    assert not (s_emp & s_imm)
    assert not ((s_emp | s_imm) & protected)


def test_parse_handicap_specs_single_legacy() -> None:
    specs = p0.parse_handicap_specs("HANDICAP_EMPEROR", 12, 1730001)
    assert specs == [("HANDICAP_EMPEROR", 12, 1730001)]


def test_live_receding_ei_reseed_record_and_merge(tmp_path: Path) -> None:
    binary = Path("/home/guido/civ/runs/bin/v17-tactsearch-avx2")
    ckpt = Path("/home/guido/civ/runs/arb1074_tight_critic_awr_2xa100/tight_critic_awr_perm/student_critic_awr_bridge_head.cvfc")
    db_path = Path("/home/guido/civ5-work/data/equal.db")
    lua_root = Path("/home/guido/civ5-work/data/lua")
    if not (binary.is_file() and ckpt.is_file() and db_path.is_file() and lua_root.is_dir()):
        pytest.skip("Local v17 binary / checkpoint / data not present")

    lua_flags = worker_mod._discover_lua_flags(lua_root)
    row_ctrl = p0.run_receding_horizon_game(
        seed=1739001,
        map_name="Pangaea.lua",
        arm="receding_greedy_k1_ctrl",
        temps=(0.0,),
        horizon=10,
        max_turns=20,
        binary=str(binary),
        db_path=str(db_path),
        lua_root=str(lua_root),
        lua_flags=lua_flags,
        checkpoint=str(ckpt),
        inner_workers=1,
        opp_handicap="HANDICAP_EMPEROR",
        use_v26_env=True,
        reseed_verify=False,
        record_ei_reseed=True,
        unit_order_keep_prob=1.0,
    )
    assert row_ctrl["ok"] is True
    assert row_ctrl["cp_leak"] == 0
    assert row_ctrl["difficulty"] == "emperor"
    ctrl_recs = row_ctrl["_ei_recs"]["ei_ctrl_k1"]
    assert len(ctrl_recs) > 20
    assert all(int(r["diff_id"]) == 2 for r in ctrl_recs)

    p1 = tmp_path / "train_ei_ctrl_k1_shard_00.npz"
    worker_mod.pack_31key_batch_npz(ctrl_recs, p1)
    merged = tmp_path / "train_ei_ctrl_k1.npz"
    n_merged = ei.merge_npz_files([p1], merged)
    assert n_merged == len(ctrl_recs)
    with np.load(merged, allow_pickle=True) as z:
        assert "world_rel_packed" in z.files
        assert "cf_score" in z.files
        assert "cf_group_id" in z.files
        assert len(np.unique(z["decision_id"])) == n_merged
        assert np.all(z["diff_id"] == 2)
