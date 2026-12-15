"""Unit tests for P0.3 Full-Game Teacher Ceiling diagnostics (`scripts/fc_p0_teacher_ceiling.py`)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fc_p0_teacher_ceiling as p0c  # noqa: E402


def test_make_matched_king_seeds_balances_maps_and_matches_h10_prefix() -> None:
    s18 = p0c.make_matched_king_seeds(6)
    assert len(s18) == 18
    maps = [m for _, m in s18]
    assert maps.count("Pangaea.lua") == 6
    assert maps.count("Continents.lua") == 6
    assert maps.count("Archipelago.lua") == 6
    # Strictly inside 8600001..8600036 and never touches sealed 900001..900036
    assert all(8600001 <= s <= 8600036 for s, _ in s18)


def test_build_hybrid_arm_envs_preserve_prince_vs_king_and_bitmasks() -> None:
    for arm, want_mask in [
        ("w7_greedy", 0x7FFF),
        ("w7_builtin_prod_buy", 0x7FFF & ~((1 << 1) | (1 << 3))),
        ("w7_builtin_res_cit", 0x7FFF & ~((1 << 0) | (1 << 2))),
        ("w7_builtin_macro", 0x7FFF & ~((1 << 0) | (1 << 1) | (1 << 2) | (1 << 3))),
        ("w7_builtin_war_pkg", 0x7FFF & ~((1 << 1) | (1 << 3))),
    ]:
        env = p0c.build_hybrid_arm_env(
            arm, engine_profile="v26_space_conv_r6", db_path="d", lua_path="l",
            checkpoint="w.cvfc", audit_path="a", seed=8600001,
        )
        assert env["CIV5_NN_OPPONENT_HANDICAP"] == "HANDICAP_KING"
        assert int(env["CIV5_FC_SUBSYSTEM_MASK"], 16) == want_mask
        if arm == "w7_builtin_war_pkg":
            assert env.get("CIV5_FC_TACTICAL_SUBSTITUTE") == "1"


def test_compute_fow_horizon_score_orders_win_survive_caploss_leak() -> None:
    leaked = {"ok": True, "cp_leak": 1, "official_win": True}
    cap_lost = {"ok": True, "cp_leak": 0, "cap_lost": True, "term_cities": 2, "term_sci": 50}
    surv_weak = {"ok": True, "cp_leak": 0, "cap_lost": False, "term_cities": 2, "term_sci": 40, "bankrupt_turns": 10}
    surv_strong = {"ok": True, "cp_leak": 0, "cap_lost": False, "term_cities": 4, "term_sci": 120, "net_kd": 3, "bankrupt_turns": 0}
    won = {"ok": True, "cp_leak": 0, "official_win": True, "cap_lost": False, "term_cities": 4, "term_sci": 200}
    assert p0c.compute_fow_horizon_score(leaked) < p0c.compute_fow_horizon_score(cap_lost)
    assert p0c.compute_fow_horizon_score(cap_lost) < p0c.compute_fow_horizon_score(surv_weak)
    assert p0c.compute_fow_horizon_score(surv_weak) < p0c.compute_fow_horizon_score(surv_strong)
    assert p0c.compute_fow_horizon_score(surv_strong) < p0c.compute_fow_horizon_score(won)


def test_bug55_seat_win_is_derived_from_winner_not_a_missing_official_win_key(tmp_path) -> None:
    """Bug #55: fc_eval.parse_events_csv has no `official_win` key; diagnostics scored every game as a non-win."""
    import fc_eval
    import fc_h10_teacher_diagnostic as h10

    ev = tmp_path / "events.csv"
    ev.write_text("turn,type,a,b,detail\n324,victory,0,-1,victory_id=1\n", encoding="utf-8")
    e_info = fc_eval.parse_events_csv(ev, seat=0)
    assert "official_win" not in e_info, "parser contract changed; revisit seat_official_win"
    assert h10.seat_official_win(e_info, {}, seat=0) == (True, 0)

    ev.write_text("turn,type,a,b,detail\n297,victory,5,-1,victory_id=1\n", encoding="utf-8")
    assert h10.seat_official_win(fc_eval.parse_events_csv(ev, seat=0), {}, seat=0) == (False, 5)

    ev.write_text("turn,type,a,b,detail\n", encoding="utf-8")
    e_none = fc_eval.parse_events_csv(ev, seat=0)
    assert h10.seat_official_win(e_none, {"summary_winner": -1}, seat=0) == (False, -1)
    assert h10.seat_official_win(e_none, {"summary_winner": 0}, seat=0) == (True, 0)

    # No diagnostic may read the non-existent key from the parser output again.
    scripts = Path(h10.__file__).resolve().parent
    for name in ("fc_h10_teacher_diagnostic.py", "fc_p0_teacher_ceiling.py", "fc_track2_cf_search.py"):
        src = (scripts / name).read_text(encoding="utf-8")
        assert 'e_info.get("official_win"' not in src and 's_info.get("official_win"' not in src, name


def test_macro_plan_search_game_commits_with_reseed_on_loaded_segments(tmp_path, monkeypatch) -> None:
    calls = []

    def _fake_rollout(*, env, seed, map_name, binary, db_path, lua_flags, turns, load_save=None, save_turn=-1, save_out=None, timeout_sec=180.0, record_fct1=False, ep_id_base=0, reseed=False):
        plan = env.get("CIV5_FC_PLAN_BIAS", "none")
        calls.append({"plan": plan, "load": load_save is not None, "reseed": reseed, "save_turn": save_turn})
        if save_out is not None:
            Path(save_out).write_bytes(b"FCST_DUMMY")
        score = 50.0 if plan == "macro_active_solvency" else 10.0
        return {
            "ok": True,
            "cp_leak": 0,
            "end_turn": int(save_turn),
            "fow_score": score,
            "cap_lost": False,
            "official_win": False,
            "dead": False,
            "game_over": int(save_turn) >= 110,
            "kills_total": 1,
            "losses_total": 1,
            "major_kills": 1,
            "major_losses": 1,
            "bankrupt_turns": 0,
            "true_bankrupt_turns": 0,
            "unhappy_turns": 0,
            "apollo": 0,
            "ss_parts_added": 0,
        }

    monkeypatch.setattr(p0c, "run_segment_rollout", _fake_rollout)
    res = p0c.run_macro_plan_search_game(
        seed=8800001,
        map_name="Pangaea.lua",
        arm="macro_plan_search_reseed",
        plan_arms=("w7_greedy", "macro_active_solvency"),
        plan_strength=3.5,
        horizon=55,
        max_turns=110,
        binary="/bin/false",
        db_path="d",
        lua_root="l",
        lua_flags=[],
        checkpoint="w.cvfc",
        inner_workers=2,
        commit_reseed=True,
    )
    assert res["ok"] is True
    assert res["cp_leak"] == 0
    assert res["plan_picks"] == ["macro_active_solvency", "macro_active_solvency"]
    # Seg 0: 2 pass-1 calls (no load, reseed=False); Seg 1: 2 pass-1 calls (load=True, reseed=False) + 1 commit call (load=True, reseed=True)
    reseed_calls = [c for c in calls if c["reseed"]]
    assert len(reseed_calls) == 1
    assert reseed_calls[0]["plan"] == "macro_active_solvency"
    assert reseed_calls[0]["load"] is True


def test_bug333_empty_player_csv_row_does_not_crash(tmp_path: Path, monkeypatch) -> None:
    """Regression guard for Bug #333 (arb1210 shard_06): blank/malformed player field in summary.csv
    must be skipped cleanly instead of raising ValueError."""
    import subprocess as _sp

    def _fake_run(cmd, **kwargs):
        sc_idx = cmd.index("--summary") + 1
        ev_idx = cmd.index("--events") + 1
        sc_path = Path(cmd[sc_idx])
        ev_path = Path(cmd[ev_idx])
        sc_path.write_text(
            "turn,player,alive,cities,pop,sci,prod,gold,gold_per_turn,mil,units,techs\n"
            "10,,1,1,2,4,5,10,2,50,1,2\n"
            "10,0,1,1,2,4,5,10,2,50,1,2\n"
            "20,bad,1,1,2,4,5,10,2,50,1,2\n"
            "20,0,1,2,5,9,11,30,4,120,3,5\n",
            encoding="utf-8",
        )
        ev_path.write_text("turn,event,player,detail\n", encoding="utf-8")
        return _sp.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(p0c.subprocess, "run", _fake_run)
    monkeypatch.setattr(p0c.fc_eval, "parse_summary_csv", lambda _p, **_kw: {"valid": True, "end_turn": 20, "snapshots": {"terminal": {"alive": True}}})
    monkeypatch.setattr(p0c.fc_eval, "parse_events_csv", lambda _p, **_kw: {"cap_lost": False, "official_win": False, "kills_total": 0, "losses_total": 0})
    monkeypatch.setattr(p0c.fc_eval, "parse_audit_json", lambda _p, **_kw: {"cp_leak": 0})

    db_file = tmp_path / "db.sqlite"
    db_file.write_bytes(b"")
    res = p0c.run_segment_rollout(
        env={"CIV5_FULL_CONTROL_MASK": "0"},
        seed=1805001,
        map_name="Pangaea.lua",
        binary="/bin/false",
        db_path=str(db_file),
        lua_flags=[],
        turns=20,
    )
    assert res["ok"] is True
    assert res["term_cities"] == 2
    assert res["term_sci"] == 9.0

