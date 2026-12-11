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
