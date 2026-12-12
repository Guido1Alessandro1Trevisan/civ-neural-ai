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


def test_teacher_never_proposes_disband_but_keeps_parent_control() -> None:
    candidates = [{"tag": "FORTIFY"}, {"tag": "UNIT_DISBAND"}, {"tag": "RANGED_ATTACK"}]
    assert t2.select_diverse_candidates({"chosen_idx": 0, "candidates": candidates}) == [0, 2]
    assert t2.select_diverse_candidates({"chosen_idx": 1, "candidates": candidates}) == [1, 2, 0]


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
    e_po = t2.build_submask_arm_env(
        "builtin_prod_only", engine_profile="v26_space_conv_r6", db_path="d", lua_path="l", checkpoint="w.cvfc", audit_path="a", seed=1
    )
    assert int(e_po["CIV5_FC_SUBSYSTEM_MASK"], 16) == (0x7FFF & ~(1 << 1))
    e_bo = t2.build_submask_arm_env(
        "builtin_buy_only", engine_profile="v26_space_conv_r6", db_path="d", lua_path="l", checkpoint="w.cvfc", audit_path="a", seed=1
    )
    assert int(e_bo["CIV5_FC_SUBSYSTEM_MASK"], 16) == (0x7FFF & ~(1 << 3))
    e_res = t2.build_submask_arm_env(
        "builtin_research", engine_profile="v26_space_conv_r6", db_path="d", lua_path="l", checkpoint="w.cvfc", audit_path="a", seed=1
    )
    assert int(e_res["CIV5_FC_SUBSYSTEM_MASK"], 16) == (0x7FFF & ~(1 << 0))


def test_compute_cf_branch_score_blocks_disband_reward_hacking_and_values_material() -> None:
    # A unit that fights and dies (losses=1, mil_units=3) must STILL beat disbanding to dodge a loss
    # (losses=0, mil_units=3, tag=UNIT_DISBAND) because disband carries an explicit anti-hack penalty.
    fought = {"ok": True, "cp_leak": 0, "cap_lost": False, "cities_lost": 0, "kills_total": 0, "losses_total": 1, "term_mil_units": 3}
    disbanded = {"ok": True, "cp_leak": 0, "cap_lost": False, "cities_lost": 0, "kills_total": 0, "losses_total": 0, "term_mil_units": 3}
    assert t2.is_disband_candidate_tag("UNIT_DISBAND")
    assert not t2.is_disband_candidate_tag("RANGED_ATTACK")
    assert t2.compute_cf_branch_score(disbanded, cand_tag="UNIT_DISBAND") < t2.compute_cf_branch_score(fought, cand_tag="RANGED_ATTACK")
    # Preserving more surviving army material & science must score higher at equal K/D
    richer = dict(fought, term_mil_units=5, term_sci=120, term_prod=50)
    assert t2.compute_cf_branch_score(richer) > t2.compute_cf_branch_score(fought)


def test_bug54_retest_rollouts_must_pass_reseed_flag(tmp_path: Path, monkeypatch) -> None:
    """Bug #54 regression: --load-save restores saved CvRandom and ignores --seed unless --reseed is passed."""
    captured_cmds = []

    class _FakeProc:
        returncode = 1
        stdout = ""

    def _fake_run(cmd, **kwargs):
        captured_cmds.append(list(cmd))
        return _FakeProc()

    db = tmp_path / "equal.db"
    db.write_bytes(b"sqlite")
    sv = tmp_path / "snap.Civ5Save"
    sv.write_bytes(b"snap")
    monkeypatch.setattr(t2.subprocess, "run", _fake_run)

    t2.run_one_rollout_custom(
        env={}, seed=123, map_name="Pangaea.lua", binary="/bin/true",
        db_path=str(db), lua_flags=[], turns=5, load_save=sv, reseed=False,
    )
    t2.run_one_rollout_custom(
        env={}, seed=456, map_name="Pangaea.lua", binary="/bin/true",
        db_path=str(db), lua_flags=[], turns=5, load_save=sv, reseed=True,
    )
    assert "--reseed" not in captured_cmds[0]
    assert "--reseed" in captured_cmds[1]

    # Verify the retest block in fc_track2_cf_search.py explicitly passes reseed=True for both rt_ch and rt_best
    src = Path(t2.__file__).read_text(encoding="utf-8")
    rt_pos = src.index("rt_ch = run_one_rollout_custom(")
    rt_block = src[rt_pos : rt_pos + 1200]
    assert rt_block.count("reseed=True") >= 2, "Both rt_ch and rt_best must pass reseed=True (Bug #54)"


def test_counterfactual_rejects_silent_replay_fallback(tmp_path: Path, monkeypatch) -> None:
    db = tmp_path / "equal.db"
    db.touch()

    candidate = {"tag": "MOVE_TACTICAL", "id": 1, "sub_id": 2, "x": 3, "y": 4}
    decision = {"turn": 61, "seat": 0, "sub_id": 11, "actor_id": 31, "candidates": [candidate]}

    def run_with_origins(origins, cp_leak=0, *, observed_tag=candidate["tag"]):
        def fake_run(cmd, *, env, **kwargs):
            Path(cmd[cmd.index("--summary") + 1]).touch()
            trace = Path(env["CIV5_FC_RECORD_BC_PATH"])
            trace.write_text("".join(json.dumps({
                **decision, "origin": origin, "chosen_idx": 0,
                "candidates": [dict(candidate, tag=observed_tag)],
            }) + "\n" for origin in origins))
            if cp_leak is not None:
                Path(env["CIV5_FC_AUDIT_PATH"]).write_text(json.dumps({"cp_leak": cp_leak}))
            return t2.subprocess.CompletedProcess(cmd, 0, stdout="")

        monkeypatch.setattr(t2.subprocess, "run", fake_run)
        return t2.run_one_rollout_custom(
            env={}, seed=123, map_name="Pangaea.lua", binary="/bin/true",
            db_path=str(db), lua_flags=[], turns=5,
            load_save=tmp_path / "snap.Civ5Save", replay_line=t2.build_replay_command_line(decision, 0),
        )

    for origins in ([], ["neural"], ["replay_script", "replay_script"]):
        result = run_with_origins(origins)
        assert result["rc"] == 0
        assert result["replay_matched"] is False
        assert result["ok"] is False

    result = run_with_origins(["neural", "replay_script"])
    assert result["replay_matched"] is True
    assert result["ok"] is True

    fallback = run_with_origins(["replay_script"], observed_tag="MOVE_TACTICAL_FALLBACK")
    assert fallback["replay_matched"] is False
    assert fallback["ok"] is False

    for cp_leak in (None, 1):
        result = run_with_origins(["replay_script"], cp_leak)
        assert result["replay_matched"] is True
        assert result["ok"] is False


def test_replay_rejects_same_move_at_wrong_decision(tmp_path, monkeypatch):
    # Continents 991502 T10. The unit could explore the same hex both
    # before and after visiting a ruin. The engine matched the earlier menu.
    move = dict(tag="MOVE_EXPLORE", id=6, sub_id=1002, x=10, y=23)
    hut = dict(move, tag="MOVE_GOODY_HUT", x=11)
    first = dict(turn=10, seat=0, sub_id=11, actor_id=1002, candidates=[hut, move, dict(move, x=11, y=22)],
                 chosen_idx=0, origin="neural")
    second = dict(first, candidates=[move, dict(move, x=11, y=22)])
    forced = dict(second, chosen_idx=1, origin="replay_script")
    db = tmp_path / "equal.db"
    db.touch()

    def check(rows):
        def emit(cmd, *, env, **kwargs):
            Path(cmd[cmd.index("--summary") + 1]).touch()
            Path(env["CIV5_FC_RECORD_BC_PATH"]).write_text(
                "".join(json.dumps(r) + "\n" for r in rows))
            Path(env["CIV5_FC_AUDIT_PATH"]).write_text('{"cp_leak":0}')
            return t2.subprocess.CompletedProcess(cmd, 0, stdout="")

        monkeypatch.setattr(t2.subprocess, "run", emit)
        r = t2.run_one_rollout_custom(
            env={}, seed=991502, map_name="Continents.lua", binary="/bin/true",
            db_path=str(db), lua_flags=[], turns=5, load_save=tmp_path / "snap",
            replay_line=t2.build_replay_command_line(second, 1),
            reference_prefix=[first, second],
        )
        assert r["replay_matched"] == r["ok"]
        return r["ok"]

    assert check([first, forced])
    assert not check([forced, second])
    assert not check([dict(first, chosen_idx=1), forced])
    assert not check([first, dict(forced, candidates=[hut, forced["candidates"][1]])])


def test_p0_macro_plan_arm_env_and_portfolio_summary(tmp_path) -> None:
    import json
    import fc_p0_teacher_ceiling as p0

    env_ctrl = p0.build_macro_plan_arm_env(
        "w7_greedy", engine_profile="v26_space_conv_r6",
        db_path="/tmp/db", lua_path="/tmp/lua", checkpoint="/tmp/c.cvfc",
        audit_path="/tmp/a.json", seed=8600001,
    )
    assert env_ctrl["CIV5_FC_PLAN_BIAS"] == "none"
    assert env_ctrl["CIV5_FC_SUBSYSTEM_MASK"] == hex(p0.SUBMASK_ALL_NEURAL)

    env_plan = p0.build_macro_plan_arm_env(
        "macro_expand_nc", engine_profile="v26_space_conv_r6",
        db_path="/tmp/db", lua_path="/tmp/lua", checkpoint="/tmp/c.cvfc",
        audit_path="/tmp/a.json", seed=8600001, strength=3.5,
    )
    assert env_plan["CIV5_FC_PLAN_BIAS"] == "macro_expand_nc"
    assert env_plan["CIV5_FC_PLAN_BIAS_STRENGTH"] == "3.50"
    assert env_plan["CIV5_FC_SUBSYSTEM_MASK"] == hex(p0.SUBMASK_ALL_NEURAL)

    shard = {
        "shard_idx": 0,
        "exp": "macro-plans",
        "rows": [
            {"arm": "w7_greedy", "seed": 8600001, "map": "Pangaea.lua", "ok": True, "rc": 0, "cp_leak": 0,
             "official_win": False, "cap_lost": True, "cap_loss_turn": 160, "cities_lost": 2,
             "kills_total": 10, "losses_total": 20, "major_kills": 8, "major_losses": 18, "net_kd": -10,
             "bankrupt_turns": 20, "unhappy_turns": 50, "apollo": 0, "ss_parts_added": 0, "t200_sci": 120.0, "t200_wonders": 9.0},
            {"arm": "macro_expand_nc", "seed": 8600001, "map": "Pangaea.lua", "ok": True, "rc": 0, "cp_leak": 0,
             "official_win": True, "cap_lost": False, "cap_loss_turn": None, "cities_lost": 0,
             "kills_total": 20, "losses_total": 10, "major_kills": 18, "major_losses": 8, "net_kd": 10,
             "bankrupt_turns": 2, "unhappy_turns": 10, "apollo": 1, "ss_parts_added": 6, "t200_sci": 420.0, "t200_wonders": 2.0},
        ],
    }
    (tmp_path / "p0_shard_00.json").write_text(json.dumps(shard))
    s = p0.summarize_p0(tmp_path, baseline_h10_dir=tmp_path / "none")
    assert s["macro_portfolio_oracle"]["any_plan_wins"] == 1
    assert s["macro_curves"]["macro_expand_nc"]["t200_sci"] == 420.0
    assert s["macro_curves"]["w7_greedy"]["t200_wonders"] == 9.0




def test_worker_requires_parent_parity_and_every_fresh_retest(tmp_path, monkeypatch):
    from argparse import Namespace

    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    targets = tmp_path / "targets.json"
    targets.write_text("[]")
    save = {"seed": 123, "map": "Pangaea.lua", "save_turn": 60, "save_rel": "test.Civ5Save"}
    decision = {
        "turn": 61,
        "seat": 0,
        "sub_id": 11,
        "actor_id": 31,
        "chosen_idx": 0,
        "candidates": [{"tag": "FORTIFY"}, {"tag": "RANGED_ATTACK"}],
    }
    monkeypatch.setattr(t2.ei, "split_king_siege_saves", lambda *args, **kwargs: ([save], []))
    monkeypatch.setattr(t2.worker_mod, "_discover_lua_flags", lambda *args: [])
    monkeypatch.setattr(t2.h10, "build_arm_env", lambda *args, **kwargs: {})
    monkeypatch.setattr(t2, "select_decisions_for_search", lambda *args, **kwargs: [0])
    exports = {}
    monkeypatch.setattr(t2.worker_mod, "pack_31key_batch_npz", lambda rows, path, **kw: exports.update({path.name: rows}))

    def exercise(name, *, parent_matches, retests_complete):
        def rollout(*, replay_line=None, reseed=False, seed, turns, **kwargs):
            assert turns == (15 if reseed else 5)
            alt = replay_line and json.loads(replay_line)["tag"] == "RANGED_ATTACK"
            kills = 4 if alt else int(bool(replay_line and not reseed and not parent_matches))
            return {
                "ok": not (reseed and seed == 200129 and alt and not retests_complete),
                "cp_leak": 0, "cap_lost": False, "cities_lost": 0, "kills_total": kills,
                "losses_total": 0, "net_kd": kills, "bc_rows": [decision],
                "recs": [{"turn": 61, "sub_id": 11, "chosen_idx": 0}],
                "cap_loss_turn": None, "end_turn": 60 + turns, "official_outcome": 0,
            }

        monkeypatch.setattr(t2, "run_one_rollout_custom", rollout)
        out_dir = tmp_path / name
        t2.run_worker(Namespace(
            lua_root=str(tmp_path), shard_idx=0, num_shards=1, out_dir=str(out_dir),
            targets_json=str(targets), bank_dir=str(tmp_path), db_path="db", checkpoint="ckpt",
            workers=1, binary="engine", cf_max_unit=1, cf_max_k=2, cf_horizon=5,
            retest_rng_reps=2, retest_horizon=15,
        ))
        return json.loads((out_dir / "track2_shard_00.json").read_text())["cf_decisions"][0]

    assert not exercise("wrong-parent", parent_matches=False, retests_complete=True)["strict_improved"]
    incomplete = exercise("missing-retest", parent_matches=True, retests_complete=False)
    assert incomplete["valid_retest_pairs"] == 1
    assert not incomplete["retest_confirmed"]
    assert not incomplete["strict_improved"]
    assert not exports
    assert exercise("complete", parent_matches=True, retests_complete=True)["strict_improved"]
    assert set(exports) == {"shard_00_cf_improved.npz", "shard_00_cf_ctrl.npz"}
    for (row,) in exports.values():
        assert row["cap_risk_20t_label"] == -1.0
        assert row["cap_risk_20t_valid"] is False
        assert row["official_outcome"] == 0


def test_worker_assigns_unique_cf_group_per_decision_and_distinct_decision_ids(tmp_path, monkeypatch):
    """Bug #83 regression: multiple decisions from the same seed must NOT share cf_group_id, and imp/ctrl must have distinct decision_ids."""
    from argparse import Namespace

    (tmp_path / "manifest.json").write_text("{}")
    targets = tmp_path / "targets.json"
    targets.write_text("[]")
    save = {"seed": 123, "map": "Pangaea.lua", "save_turn": 60, "save_rel": "test.Civ5Save"}
    decisions = [
        {"turn": 61, "seat": 0, "sub_id": 11, "actor_id": 31, "chosen_idx": 0,
         "candidates": [{"tag": "FORTIFY"}, {"tag": "RANGED_ATTACK"}]},
        {"turn": 62, "seat": 0, "sub_id": 11, "actor_id": 32, "chosen_idx": 0,
         "candidates": [{"tag": "FORTIFY"}, {"tag": "RANGED_ATTACK"}]},
    ]
    monkeypatch.setattr(t2.ei, "split_king_siege_saves", lambda *a, **kw: ([save], []))
    monkeypatch.setattr(t2.worker_mod, "_discover_lua_flags", lambda *a: [])
    monkeypatch.setattr(t2.h10, "build_arm_env", lambda *a, **kw: {})
    monkeypatch.setattr(t2, "select_decisions_for_search", lambda *a, **kw: [0, 1])
    exports = {}
    monkeypatch.setattr(t2.worker_mod, "pack_31key_batch_npz", lambda rows, path, **kw: exports.update({path.name: rows}))

    singleton = dict(decisions[0], candidates=[{"tag": "SKIP"}])
    trace = [singleton, *decisions]

    def rollout(*, replay_line=None, reseed=False, seed, turns, **kwargs):
        if replay_line:
            end = 2 if json.loads(replay_line)["turn"] == 61 else 3
            assert kwargs["reference_prefix"] == trace[:end]
        alt = replay_line and json.loads(replay_line)["tag"] == "RANGED_ATTACK"
        kills = 4 if alt else 0
        return {
            "ok": True, "cp_leak": 0, "cap_lost": False, "cities_lost": 0,
            "kills_total": kills, "losses_total": 0, "net_kd": kills,
            "bc_rows": trace,
            "recs": [{"turn": 61, "sub_id": 11, "chosen_idx": 0}, {"turn": 62, "sub_id": 11, "chosen_idx": 0}],
            "cap_loss_turn": None, "end_turn": 60 + turns, "official_outcome": 0,
        }

    monkeypatch.setattr(t2, "run_one_rollout_custom", rollout)
    out_dir = tmp_path / "two_decs"
    t2.run_worker(Namespace(
        lua_root=str(tmp_path), shard_idx=0, num_shards=1, out_dir=str(out_dir),
        targets_json=str(targets), bank_dir=str(tmp_path), db_path="db", checkpoint="ckpt",
        workers=1, binary="engine", cf_max_unit=2, cf_max_k=2, cf_horizon=5,
        retest_rng_reps=2, retest_horizon=15,
    ))
    imp_rows = exports["shard_00_cf_improved.npz"]
    ctrl_rows = exports["shard_00_cf_ctrl.npz"]
    assert len(imp_rows) == 2 and len(ctrl_rows) == 2
    # Each decision pair shares cf_group_id, but distinct decisions on the same seed have distinct cf_group_id
    assert imp_rows[0]["cf_group_id"] == ctrl_rows[0]["cf_group_id"]
    assert imp_rows[1]["cf_group_id"] == ctrl_rows[1]["cf_group_id"]
    assert imp_rows[0]["cf_group_id"] != imp_rows[1]["cf_group_id"]
    # All 4 exported rows have distinct decision_ids
    all_dids = [r["decision_id"] for r in imp_rows + ctrl_rows]
    assert len(set(all_dids)) == 4
