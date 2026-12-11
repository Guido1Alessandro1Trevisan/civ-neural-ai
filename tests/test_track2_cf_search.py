"""Unit tests for Track 2: Matched-RNG Counterfactual Action Search & -30T Subsystem Decomposition."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fc_track2_cf_search as t2  # noqa: E402


def test_select_diverse_candidates_puts_chosen_first_and_prioritizes_tactical_tags() -> None:
    dec = {
        "chosen_idx": 2,
        "candidates": [
            {"id": 0, "sub_id": 0, "x": 1, "y": 1, "tag": "MOVE_EXPLORE"},
            {"id": 1, "sub_id": 0, "x": 2, "y": 2, "tag": "RANGED_ATTACK"},
            {"id": 2, "sub_id": 0, "x": 3, "y": 3, "tag": "UNIT_SWAP"},
            {"id": 3, "sub_id": 0, "x": 4, "y": 4, "tag": "MOVE_WITHDRAW"},
            {"id": 4, "sub_id": 0, "x": 5, "y": 5, "tag": "RANGED_ATTACK"},
            {"id": 5, "sub_id": 0, "x": 6, "y": 6, "tag": "FORTIFY"},
            {"id": 6, "sub_id": 0, "x": 7, "y": 7, "tag": "MOVE_EXPLORE"},
        ],
    }
    picked = t2.select_diverse_candidates(dec, max_k=5)
    assert picked[0] == 2
    assert len(picked) == 5
    assert 1 in picked  # RANGED_ATTACK
    assert 3 in picked  # MOVE_WITHDRAW
    assert 5 in picked  # FORTIFY


def test_build_replay_command_line_serializes_exact_fields() -> None:
    dec = {
        "turn": 61,
        "seat": 0,
        "sub_id": 11,
        "actor_id": 1339,
        "candidates": [{"id": 7, "sub_id": 2, "x": 41, "y": 24, "tag": "MOVE_WITHDRAW"}],
    }
    obj = json.loads(t2.build_replay_command_line(dec, 0))
    assert obj["turn"] == 61
    assert obj["sub_id"] == 11
    assert obj["actor_id"] == 1339
    assert obj["tag"] == "MOVE_WITHDRAW"
    assert obj["x"] == 41 and obj["y"] == 24
    assert obj["exact_turn"] is True and obj["consume_once"] is True


def test_compute_cf_branch_score_rejects_leak_and_ranks_survival_then_kd() -> None:
    leaked = {"ok": True, "cp_leak": 1, "cap_lost": False, "cities_lost": 0, "kills_total": 10, "losses_total": 0}
    lost = {"ok": True, "cp_leak": 0, "cap_lost": True, "cities_lost": 1, "kills_total": 5, "losses_total": 1}
    surv_bad = {"ok": True, "cp_leak": 0, "cap_lost": False, "cities_lost": 0, "kills_total": 0, "losses_total": 2}
    surv_good = {"ok": True, "cp_leak": 0, "cap_lost": False, "cities_lost": 0, "kills_total": 2, "losses_total": 1}
    assert t2.compute_cf_branch_score(leaked) < t2.compute_cf_branch_score(lost)
    assert t2.compute_cf_branch_score(lost) < t2.compute_cf_branch_score(surv_bad)
    assert t2.compute_cf_branch_score(surv_bad) < t2.compute_cf_branch_score(surv_good)


def test_submask_arm_envs_preserve_prince_vs_king_and_bitmasks() -> None:
    e_pb = t2.build_submask_arm_env(
        "builtin_prod_buy", engine_profile="v26_space_conv_r6", db_path="d", lua_path="l", checkpoint="w.cvfc", audit_path="a", seed=1
    )
    assert e_pb["CIV5_NN_OPPONENT_HANDICAP"] == "HANDICAP_KING"
    assert int(e_pb["CIV5_FC_SUBSYSTEM_MASK"], 16) == (0x7FFF & ~((1 << 1) | (1 << 3)))
    e_diplo = t2.build_submask_arm_env(
        "builtin_diplo", engine_profile="v26_space_conv_r6", db_path="d", lua_path="l", checkpoint="w.cvfc", audit_path="a", seed=1
    )
    assert int(e_diplo["CIV5_FC_SUBSYSTEM_MASK"], 16) == (0x7FFF & ~(1 << 12))
