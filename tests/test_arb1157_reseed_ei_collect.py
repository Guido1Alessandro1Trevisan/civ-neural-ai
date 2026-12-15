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


def test_stage_aware_score_log_caps_kd_upweights_space_and_penalizes_siege() -> None:
    base_row = {
        "ok": True,
        "cp_leak": 0,
        "official_win": False,
        "dead": False,
        "cap_lost": False,
        "cities_lost": 0,
        "term_cities": 4,
        "term_pop": 40,
        "term_sci": 150.0,
        "term_prod": 100.0,
        "term_techs": 35,
        "term_mil_units": 6,
        "term_mil_str": 500,
        "apollo": 0,
        "apollo_done": 0,
        "ss_parts_added": 0,
        "bankrupt_turns": 0,
        "unhappy_turns": 0,
        "end_turn": 160,
    }
    skirmish_farmer = {**base_row, "net_kd": 40}
    space_converter = {
        **base_row,
        "net_kd": 2,
        "term_sci": 260.0,
        "term_techs": 45,
        "apollo": 1,
        "apollo_done": 1,
        "ss_parts_added": 1,
    }

    # Legacy default stays unchanged and lets linear net_kd farming beat Space conversion
    leg_farm = p0.compute_fow_horizon_score(skirmish_farmer)
    leg_space = p0.compute_fow_horizon_score(space_converter)
    assert leg_farm == p0.compute_fow_horizon_score(skirmish_farmer, score_mode="legacy")
    assert leg_farm > leg_space

    # stage_aware log-caps net_kd and steeply upweights post-T125 Space conversion
    sa_farm = p0.compute_fow_horizon_score(skirmish_farmer, score_mode="stage_aware")
    sa_space = p0.compute_fow_horizon_score(space_converter, score_mode="stage_aware")
    assert sa_space > sa_farm + 100.0

    # Log compression: jumping net_kd from 2 -> 40 adds far less than legacy's linear 1.5*38=57.0
    low_kd = {**base_row, "net_kd": 2}
    kd_gain_sa = p0.compute_fow_horizon_score(skirmish_farmer, score_mode="stage_aware") - p0.compute_fow_horizon_score(
        low_kd, score_mode="stage_aware"
    )
    kd_gain_leg = p0.compute_fow_horizon_score(skirmish_farmer, score_mode="legacy") - p0.compute_fow_horizon_score(
        low_kd, score_mode="legacy"
    )
    assert kd_gain_leg == pytest.approx(1.5 * 38.0)
    assert 0.0 < kd_gain_sa < 10.0

    # Post-T125 Space conversion bonus strictly exceeds pre-T125
    early_space_gain = p0.compute_fow_horizon_score(
        {**space_converter, "end_turn": 80}, score_mode="stage_aware"
    ) - p0.compute_fow_horizon_score({**low_kd, "end_turn": 80}, score_mode="stage_aware")
    late_space_gain = sa_space - p0.compute_fow_horizon_score(low_kd, score_mode="stage_aware")
    assert late_space_gain > early_space_gain + 80.0

    # FoW-visible siege penalty for min_own_city_hp_frac < 0.85 and cities_lost > 0
    healthy = {**low_kd, "min_own_city_hp_frac": 0.90}
    healthy_none = {**low_kd, "min_own_city_hp_frac": None}
    damaged = {**low_kd, "min_own_city_hp_frac": 0.40}
    lost_city = {**low_kd, "cities_lost": 1}
    assert p0.compute_fow_horizon_score(healthy, score_mode="stage_aware") == p0.compute_fow_horizon_score(
        healthy_none, score_mode="stage_aware"
    )
    assert p0.compute_fow_horizon_score(damaged, score_mode="stage_aware") < p0.compute_fow_horizon_score(
        healthy, score_mode="stage_aware"
    ) - 30.0
    assert p0.compute_fow_horizon_score(lost_city, score_mode="stage_aware") < p0.compute_fow_horizon_score(
        healthy, score_mode="stage_aware"
    ) - 40.0


def test_p0_cli_iter2_search_args() -> None:
    ap = p0.build_arg_parser()
    base_argv = ["--exp", "receding-search", "--out-dir", "out_dir"]
    args_def = ap.parse_args(base_argv)
    assert args_def.reseed_gate_commits is False
    assert args_def.late_horizon == 0
    assert args_def.score_mode == "legacy"

    args_iter2 = ap.parse_args([
        *base_argv,
        "--reseed-verify",
        "--reseed-gate-commits",
        "--horizon", "25",
        "--late-horizon", "40",
        "--score-mode", "stage_aware",
    ])
    assert args_iter2.reseed_verify is True
    assert args_iter2.reseed_gate_commits is True
    assert args_iter2.horizon == 25
    assert args_iter2.late_horizon == 40
    assert args_iter2.score_mode == "stage_aware"


def test_reseed_gate_commits_and_late_horizon_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_turns: list[tuple[int, bool]] = []

    def _fake_rollout(
        *,
        turns: int,
        save_turn: int = -1,
        save_out: Path | None = None,
        reseed: bool = False,
        score_mode: str = "legacy",
        load_save: Path | None = None,
        **kwargs,
    ):
        assert score_mode == "stage_aware"
        seen_turns.append((int(turns), bool(reseed)))
        if save_out is not None:
            save_out.parent.mkdir(parents=True, exist_ok=True)
            save_out.write_text("save", encoding="utf-8")
        # Candidate rollout:
        #   Seg 0 (save_turn=125): cand 1 beats cand 0 in-sample, reseed FAILS -> must fall back to slot 0
        #   Seg 1 (save_turn=165): cand 1 beats cand 0 in-sample, reseed PASSES -> must commit slot 1
        #   Seg 2 (save_turn=205): slot 0 wins in-sample -> ends cleanly at max_turns=205
        is_cand1 = (save_out is not None and "cand_01" in save_out.name)
        is_rs_best = (reseed and load_save is not None and "cand_01" in load_save.name)
        if not reseed:
            end_t = int(save_turn)
            if end_t >= 205:
                fow = 95.0 if is_cand1 else 100.0
            else:
                fow = 120.0 if is_cand1 else 100.0
        else:
            seg0 = load_save is not None and "seg_00" in str(load_save)
            if seg0:
                fow = 90.0 if is_rs_best else 105.0
            else:
                fow = 140.0 if is_rs_best else 110.0
            end_t = 165 if seg0 else 205
        return {
            "ok": True,
            "rc": 0,
            "cp_leak": 0,
            "end_turn": end_t,
            "game_over": end_t >= 205 and not reseed,
            "official_win": False,
            "winner": None,
            "victory_type": "",
            "dead": False,
            "cap_lost": False,
            "cap_loss_turn": None,
            "cities_lost": 0,
            "kills_total": 0,
            "losses_total": 0,
            "major_kills": 0,
            "major_losses": 0,
            "net_kd": 0,
            "bankrupt_turns": 0,
            "unhappy_turns": 0,
            "apollo": 0,
            "ss_parts_added": 0,
            "term_sci": 150.0,
            "term_cities": 4,
            "fow_score": fow,
        }

    monkeypatch.setattr(p0, "run_segment_rollout", _fake_rollout)
    res = p0.run_receding_horizon_game(
        seed=1739002,
        map_name="Pangaea.lua",
        arm="receding_fow_k6",
        temps=(0.0, 0.25),
        horizon=125,
        late_horizon=40,
        max_turns=205,
        binary="/bin/true",
        db_path="/dev/null",
        lua_root="/tmp",
        lua_flags=[],
        checkpoint="/dev/null",
        inner_workers=1,
        reseed_verify=True,
        reseed_gate_commits=True,
        score_mode="stage_aware",
    )
    assert res["ok"] is True
    assert res["score_mode"] == "stage_aware"
    assert res["late_horizon"] == 40
    assert res["reseed_gate_commits"] is True
    assert res["reseed_gated_fallbacks"] == 1
    assert res["non_greedy_picks"] == 1
    assert len(res["seg_trace"]) == 3
    # Seg 0: cur_turn=0 -> step=125, reseed margin=-15 <= 0 -> gated fallback to slot 0
    assert res["seg_trace"][0]["step_horizon"] == 125
    assert res["seg_trace"][0]["raw_best_ci"] == 1
    assert res["seg_trace"][0]["best_ci"] == 0
    assert res["seg_trace"][0]["reseed_gated_fallback"] is True
    # Seg 1: cur_turn=125 -> step=40 (late_horizon!), reseed margin=+30 > 0 -> commits slot 1
    assert res["seg_trace"][1]["step_horizon"] == 40
    assert res["seg_trace"][1]["raw_best_ci"] == 1
    assert res["seg_trace"][1]["best_ci"] == 1
    assert res["seg_trace"][1]["reseed_gated_fallback"] is False
    # Verify reseed step at target_turn=125 also used late_horizon=40
    assert (40, True) in seen_turns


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


@pytest.mark.parametrize("cutoff, widths", [(0, [2, 2, 2]), (125, [2, 1, 1]), (160, [2, 1, 1])])
def test_search_cutoff_keeps_reload_schedule_and_separate_control(monkeypatch, cutoff, widths):
    calls = []
    def rollout(*, save_out, save_turn, reseed=False, load_save=None, **kwargs):
        branch = "cand_01" in (load_save if reseed else save_out).name
        if not reseed:
            calls.append((save_turn, branch))
            save_out.touch()
        return dict(ok=True, rc=0, cp_leak=0, end_turn=save_turn, fow_score=float(branch),
                    official_win=False, game_over=False, _recs=[{}])

    monkeypatch.setattr(p0, "run_segment_rollout", rollout)
    args = p0.build_arg_parser().parse_args([
        "--exp", "receding-search", "--out-dir", "out", "--search-until-turn", str(cutoff)])
    res = p0.run_receding_horizon_game(
        seed=1739002, map_name="Pangaea.lua", arm="receding_fow_k6", temps=(0., .25),
        horizon=125, late_horizon=40, max_turns=205, binary="/bin/true", db_path="/dev/null",
        lua_root="/tmp", lua_flags=[], checkpoint="/dev/null", inner_workers=1,
        reseed_verify=True, reseed_gate_commits=True, record_ei_reseed=True,
        search_until_turn=args.search_until_turn, score_mode="stage_aware")
    assert res["ok"] and res["search_until_turn"] == cutoff
    assert [s["candidates_run"] for s in res["seg_trace"]] == widths
    assert calls == [(t, bool(i)) for t, w in zip((125, 165, 205), widths) for i in range(w)]
    assert res["seg_trace"][0]["best_ci"] == 1
    assert not res["_ei_recs"].get("ei_ctrl_k1")
    if cutoff:
        assert [s["best_ci"] for s in res["seg_trace"][1:]] == [0, 0]
        assert len(res["_ei_recs"]["ei_reseed_pos"]) == 1
