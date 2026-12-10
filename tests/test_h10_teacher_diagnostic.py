"""Unit tests for Hypothesis #10 teacher diagnostic & multi-horizon ladder."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import fc_h10_teacher_diagnostic as h10  # noqa: E402


def test_disjoint_fullgame_jobs_strictly_outside_forbidden_and_eval_ranges():
    jobs = h10.build_disjoint_fullgame_jobs()
    assert len(jobs) == 36
    maps = [j["map"] for j in jobs]
    assert maps.count("Pangaea.lua") == 12
    assert maps.count("Continents.lua") == 12
    assert maps.count("Archipelago.lua") == 12
    seeds = {j["seed"] for j in jobs}
    assert len(seeds) == 36
    assert all(not (810_001 <= s <= 999_999) for s in seeds)
    assert all(not (8_500_001 <= s <= 8_500_200) for s in seeds)


def test_arm_envs_enforce_strict_prince_asymmetric_handicap_for_all_arms():
    for arm in ("w7_greedy", "w7_stoch", "tact_sub", "builtin_ai"):
        env = h10.build_arm_env(
            arm,
            engine_profile="v26_space_conv_r6",
            db_path="/tmp/equal.db",
            lua_path="/tmp/lua",
            checkpoint="/tmp/w7.cvfc",
            audit_path="/tmp/audit.json",
            seed=8600001,
            fct1_path="/tmp/g.fct1",
        )
        assert env["CIV5_VARIANT_MASK"] == "1"
        assert env["CIV5_NN_OPPONENT_HANDICAP"] == "HANDICAP_KING"
        assert env["CIV5_NN_OPPONENT_HANDICAP_PCT"] == "100"
        if arm in ("w7_greedy", "w7_stoch"):
            assert env["CIV5_FULL_CONTROL_MASK"] == "1"
            assert env["CIV5_FULL_CONTROL_STRICT"] == "1"
            assert "CIV5_FC_TACTICAL_SUBSTITUTE" not in env
        elif arm == "tact_sub":
            assert env["CIV5_FULL_CONTROL_MASK"] == "1"
            assert env["CIV5_FC_TACTICAL_SUBSTITUTE"] == "1"
            assert env["CIV5_FC_TEACHER_MASK"] == "1"
            assert env["CIV5_FC_TEACHER_STRICT_MATCH"] == "1"
        else:
            assert env["CIV5_FULL_CONTROL_MASK"] == "0"
            assert env["CIV5_FC_TEACHER_MASK"] == "1"
            assert env["CIV5_FC_TEACHER_STRICT_MATCH"] == "1"


def test_paired_summary_and_mcnemar():
    base = [
        {"seed": 1, "ok": True, "cap_lost": True, "official_win": False, "net_kd": -10},
        {"seed": 2, "ok": True, "cap_lost": True, "official_win": False, "net_kd": -5},
        {"seed": 3, "ok": True, "cap_lost": False, "official_win": False, "net_kd": 2},
        {"seed": 4, "ok": True, "cap_lost": True, "official_win": False, "net_kd": -8},
    ]
    cand = [
        {"seed": 1, "ok": True, "cap_lost": False, "official_win": True, "net_kd": 4},
        {"seed": 2, "ok": True, "cap_lost": False, "official_win": False, "net_kd": 2},
        {"seed": 3, "ok": True, "cap_lost": False, "official_win": True, "net_kd": 5},
        {"seed": 4, "ok": True, "cap_lost": True, "official_win": False, "net_kd": -2},
    ]
    p = h10.summarize_paired_vs_base(base, cand)
    assert p["n_paired"] == 4
    assert p["cap_rescued"] == 2
    assert p["cap_regressed"] == 0
    assert p["cap_delta_pp"] == -50.0
    assert p["win_gained"] == 2
    assert p["win_lost"] == 0
    assert p["net_kd_diff_mean"] > 0


def test_pack_teacher_only_records_succeeds_with_zero_old_logp(tmp_path):
    import math
    import numpy as np
    import fc_online_actor_worker as worker_mod

    w = {
        "world_feat": np.zeros((64, 24), dtype=np.float16),
        "world_type": np.zeros((64,), dtype=np.uint8),
        "world_mask": np.zeros((64,), dtype=bool),
        "world_hex_qr": np.zeros((64, 2), dtype=np.int16),
        "world_rel_packed": np.zeros((1024,), dtype=np.uint8),
        "mem_prev": np.zeros((64,), dtype=np.float16),
        "plan_probs": np.full((10,), 0.1, dtype=np.float16),
        "map_w": 52,
        "world_len": 64,
    }
    w["world_mask"][:4] = True
    rec = {
        "w": w,
        "sub_id": 11,
        "turn": 95,
        "seed": 8500004,
        "act_feat": np.zeros((16,), dtype=np.float16),
        "act_qr": np.zeros((2,), dtype=np.int16),
        "k": 4,
        "cand_verb": np.zeros((4,), dtype=np.uint8),
        "cand_ptr": np.zeros((4,), dtype=np.int16),
        "cand_rel_qr": np.zeros((4, 2), dtype=np.int16),
        "cand_feat": np.zeros((4, 16), dtype=np.float16),
        "chosen_idx": 1,
        "old_logp": -math.log(4),
        "ret": 0.0,
        "is_teacher": True,
        "turn_reward": 0.0,
        "done": False,
        "episode_id": 1,
        "diff_id": 1,
        "behavior_temp": 1.0,
        "cap_risk_20t_label": 0.0,
        "cap_risk_20t_valid": True,
        "cf_score": 1.0,
        "cf_group_id": 8500004,
        "official_outcome": 1,
        "decision_id": 1000000,
    }
    out_npz = tmp_path / "teacher.npz"
    worker_mod.pack_31key_batch_npz([rec], out_npz, max_cands=64)
    assert out_npz.is_file()
    arr = np.load(out_npz)
    assert int(arr["chosen_idx"][0]) == 1
    assert float(arr["cf_score"][0]) == 1.0



def test_first_capital_loss_turn_and_space_fields_use_real_fc_eval_keys(tmp_path):
    """Regression: v2 read parser keys that do not exist, so cap_loss_turn/Apollo/SS/T200 science were all empty."""
    ev = tmp_path / "events.csv"
    ev.write_text(
        "turn,type,a,b,detail\n"
        "90,capture,2,0,city=Foo\n"
        "131,capture,3,1,city=Bar capital=1\n"
        "142,capture,2,0,city=Rome capital=1\n"
        "150,capture,0,2,city=Rome capital=1\n"
        "170,capture,4,0,city=Rome capital=1\n"
    )
    assert h10.first_capital_loss_turn(ev, seat=0) == 142
    assert h10.first_capital_loss_turn(tmp_path / "missing.csv", seat=0) is None
    import fc_eval

    e_info = fc_eval.parse_events_csv(ev, seat=0)
    assert e_info["cap_lost"] is True and "cap_loss_turn" not in e_info
    apollo, ss, sci = h10.extract_space_and_science(
        {"snapshots": {"t200": {"sci": 141}}},
        {"space": {"apollo_done_turn": 251, "ss_parts_added": 3}},
    )
    assert (apollo, ss, sci) == (True, 3, 141.0)
    assert h10.extract_space_and_science({}, e_info) == (False, 0, 0.0)
