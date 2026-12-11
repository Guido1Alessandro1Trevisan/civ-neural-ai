"""Unit tests for v25_3 authoritative sparse X-Ray telemetry, investigator rendering, and v25_3 profile wiring."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

import sys
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_civ_investigator as inv  # noqa: E402
import fc_eval  # noqa: E402
import fc_online_actor_worker as worker  # noqa: E402
import fc_online_rl as online_rl  # noqa: E402


def _write_events(path: Path, rows: list[str]) -> Path:
    header = "turn,type,a,a_civ,b,b_civ,detail"
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    return path


def test_parse_xray_true_dow_overrides_legacy_war_bug(tmp_path: Path) -> None:
    """True `dow` events must override symmetric `a < b` legacy `war` rows where Seat 0 was wrongly blamed."""
    ev = _write_events(tmp_path / "events.csv", [
        # Rival (seat 3) actually declared war on Seat 0; legacy `war` row wrongly lists a=0, b=3
        "62,dow,3,Netherlands,0,Poland,declared",
        "62,war,0,Poland,3,Netherlands,declared",
        # Rival (seat 4) triggered defensive pact against Seat 0
        "90,dow,4,Egypt,0,Poland,defensive_pact",
        # City-state ally (seat 28 >= 22) should not count as major DoW
        "90,dow,28,CS_Geneva,0,Poland,minor_ally",
        # Seat 0 proactively declared war on rival (seat 2)
        "120,dow,0,Poland,2,Korea,declared",
        "120,war,0,Poland,2,Korea,declared",
    ])

    xr = fc_eval.parse_xray_events_csv(ev, seat=0)
    assert xr["xray_events_present"] is True
    assert xr["has_dow_events"] is True
    assert xr["seat_dows_source"] == "dow"
    assert xr["seat_dows_initiated"] == 1
    assert xr["seat_dows_received"] == 2

    pe = fc_eval.parse_events_csv(ev, seat=0)
    assert pe["seat_dows"] == 1
    assert pe["xray"]["seat_dows_received"] == 2


def test_parse_xray_legacy_pre_v25_3_backward_compatibility(tmp_path: Path) -> None:
    """Pre-v25_3 logs with no X-Ray events must fall back to legacy `war` and NEVER fabricate milestones/K/D."""
    ev = _write_events(tmp_path / "events.csv", [
        "55,war,0,Poland,2,Korea,declared",
        "80,war,0,Poland,3,Egypt,unknown_declarer",
        "110,capture,2,Korea,0,Poland,Krakow",
        "140,turn_time,-1,-,-1,-,0.123",
    ])

    xr = fc_eval.parse_xray_events_csv(ev, seat=0)
    assert xr["xray_events_present"] is False
    assert xr["has_dow_events"] is False
    assert xr["seat_dows_source"] == "legacy_war"
    assert xr["seat_dows_initiated"] == 1
    assert xr["seat_dows_received"] is None

    # No milestone or combat K/D may be fabricated on legacy logs
    for k in (
        "nc_turn", "edu_turn", "sci_theory_turn", "plastics_turn",
        "rocketry_turn", "apollo_done_turn", "ss_parts_added_events",
        "first_expand_turn", "gs_born_count",
        "units_killed_land", "units_killed_naval", "units_killed_embarked",
        "units_lost_land", "units_lost_naval", "units_lost_embarked",
        "combat_kd_ratio",
    ):
        assert xr[k] is None, f"Expected None on legacy log for {k}, got {xr[k]!r}"

    pe = fc_eval.parse_events_csv(ev, seat=0)
    assert pe["seat_dows"] == 1
    assert pe["cities_lost"] == 1


def test_parse_xray_milestones_and_missing_none(tmp_path: Path) -> None:
    """Extract exact milestone turns for evaluated seat only, ignoring rivals, and leave missing ones None."""
    ev = _write_events(tmp_path / "events.csv", [
        # Rival milestones should NOT leak into Seat 0
        "20,city_found,1,Korea,-1,-,Seoul|capital=1|num_cities=1",
        "28,city_found,1,Korea,-1,-,Busan|capital=0|num_cities=2",
        "55,building,1,Korea,-1,-,BUILDING_NATIONAL_COLLEGE|BUILDINGCLASS_NATIONAL_COLLEGE|count=1",
        "70,tech,1,Korea,-1,-,TECH_EDUCATION",
        "120,tech,1,Korea,-1,-,TECH_SCIENTIFIC_THEORY",
        "150,tech,1,Korea,-1,-,TECH_PLASTIC",
        "170,tech,1,Korea,-1,-,TECH_ROCKETRY",
        "180,project,1,Korea,-1,-,PROJECT_APOLLO_PROGRAM|count=1",
        "185,ss_part_added,1,Korea,-1,-,PROJECT_SS_COCKPIT|ss_parts_added=1",
        "60,gp_born,1,Korea,-1,-,UNITCLASS_SCIENTIST|UNIT_SCIENTIST",
        # Seat 0 milestones
        "1,city_found,0,Babylon,-1,-,Babylon|capital=1|num_cities=1",
        "34,city_found,0,Babylon,-1,-,Akkad|capital=0|num_cities=2",
        "49,city_found,0,Babylon,-1,-,Dur-Kurigalzu|capital=0|num_cities=3",
        "68,building,0,Babylon,-1,-,BUILDING_NATIONAL_COLLEGE|BUILDINGCLASS_NATIONAL_COLLEGE|count=1",
        "88,tech,0,Babylon,-1,-,TECH_EDUCATION",
        "95,gp_born,0,Babylon,-1,-,UNITCLASS_SCIENTIST|UNIT_SCIENTIST",
        "102,gp_born,0,Babylon,-1,-,UNITCLASS_ENGINEER|UNIT_ENGINEER",
        "118,gp_born,0,Babylon,-1,-,UNITCLASS_SCIENTIST|UNIT_SCIENTIST",
        "132,tech,0,Babylon,-1,-,TECH_SCIENTIFIC_THEORY",
        "162,tech,0,Babylon,-1,-,TECH_PLASTIC",
        "184,tech,0,Babylon,-1,-,TECH_ROCKETRY",
        "196,project,0,Babylon,-1,-,PROJECT_APOLLO_PROGRAM|count=1",
        "205,ss_part_added,0,Babylon,-1,-,PROJECT_SS_COCKPIT|ss_parts_added=1",
        "212,ss_part_added,0,Babylon,-1,-,PROJECT_SS_BOOSTER|ss_parts_added=2",
        "218,ss_part_added,0,Babylon,-1,-,PROJECT_SS_BOOSTER|ss_parts_added=3",
    ])

    xr = fc_eval.parse_xray_events_csv(ev, seat=0)
    assert xr["xray_events_present"] is True
    assert xr["first_expand_turn"] == 34
    assert xr["nc_turn"] == 68
    assert xr["edu_turn"] == 88
    assert xr["sci_theory_turn"] == 132
    assert xr["plastics_turn"] == 162
    assert xr["rocketry_turn"] == 184
    assert xr["apollo_done_turn"] == 196
    assert xr["ss_parts_added_events"] == 3
    assert xr["gs_born_count"] == 2

    # Seat 0 peaceful X-Ray game with no wars: initiated=0, received=0
    assert xr["seat_dows_initiated"] == 0
    assert xr["seat_dows_received"] == 0

    # Verify TECH_PLASTICS alias and missing milestones remaining None
    ev2 = _write_events(tmp_path / "events_partial.csv", [
        "1,city_found,0,Babylon,-1,-,Babylon|capital=1|num_cities=1",
        "170,tech,0,Babylon,-1,-,TECH_PLASTICS",
    ])
    xr2 = fc_eval.parse_xray_events_csv(ev2, seat=0)
    assert xr2["plastics_turn"] == 170
    assert xr2["nc_turn"] is None
    assert xr2["edu_turn"] is None
    assert xr2["sci_theory_turn"] is None
    assert xr2["rocketry_turn"] is None
    assert xr2["apollo_done_turn"] is None
    assert xr2["ss_parts_added_events"] is None
    assert xr2["first_expand_turn"] is None
    assert xr2["gs_born_count"] == 0


def test_parse_xray_combat_kd_land_naval_embarked(tmp_path: Path) -> None:
    """Verify exact land, naval, and embarked combat K/D accounting and edge cases."""
    ev = _write_events(tmp_path / "events_kd.csv", [
        # Seat 0 kills: 2 land, 1 naval, 1 embarked = 4 total
        "40,unit_killed,0,Poland,63,Barbarian,land|UNITCLASS_WARRIOR|embarked=0",
        "45,unit_killed,0,Poland,2,Korea,land|UNITCLASS_ARCHER|embarked=0",
        "70,unit_killed,0,Poland,2,Korea,naval|UNITCLASS_TRIREME|embarked=0",
        "72,unit_killed,0,Poland,2,Korea,land|UNITCLASS_SPEARMAN|embarked=1",
        # Seat 0 losses: 1 land, 1 naval, 2 embarked = 4 total -> K/D = 1.0
        "50,unit_killed,2,Korea,0,Poland,land|UNITCLASS_WARRIOR|embarked=0",
        "75,unit_killed,2,Korea,0,Poland,naval|UNITCLASS_GALLEASS|embarked=0",
        "76,unit_killed,2,Korea,0,Poland,land|UNITCLASS_CROSSBOWMAN|embarked=1",
        "77,unit_killed,63,Barbarian,0,Poland,land|UNITCLASS_SCOUT|1",
        # Rival vs rival kill (ignored for Seat 0)
        "80,unit_killed,2,Korea,3,Egypt,land|UNITCLASS_SWORDSMAN|embarked=0",
    ])

    xr = fc_eval.parse_xray_events_csv(ev, seat=0)
    assert xr["units_killed_land"] == 2
    assert xr["units_killed_naval"] == 1
    assert xr["units_killed_embarked"] == 1
    assert xr["units_lost_land"] == 1
    assert xr["units_lost_naval"] == 1
    assert xr["units_lost_embarked"] == 2
    assert xr["combat_kd_ratio"] == pytest.approx(1.0, abs=1e-6)

    # Zero losses + positive kills -> ratio equals kill count (no ZeroDivisionError)
    ev_noloss = _write_events(tmp_path / "events_noloss.csv", [
        "20,unit_killed,0,Poland,63,Barbarian,land|UNITCLASS_WARRIOR|embarked=0",
        "25,unit_killed,0,Poland,63,Barbarian,land|UNITCLASS_ARCHER|embarked=0",
    ])
    xr_nl = fc_eval.parse_xray_events_csv(ev_noloss, seat=0)
    assert xr_nl["combat_kd_ratio"] == pytest.approx(2.0, abs=1e-6)

    # Zero combat for seat 0 -> combat_kd_ratio is None
    ev_nocombat = _write_events(tmp_path / "events_nocombat.csv", [
        "1,city_found,0,Poland,-1,-,Warsaw|capital=1|num_cities=1",
    ])
    xr_nc = fc_eval.parse_xray_events_csv(ev_nocombat, seat=0)
    assert xr_nc["units_killed_land"] == 0
    assert xr_nc["combat_kd_ratio"] is None


def test_parse_xray_on_real_v25_3_gate0_events() -> None:
    """Validate unified X-Ray parser against real Gate-0 v25_3 game event logs."""
    gate0_dir = REPO_ROOT / "runs/v25_3_gate0"
    arch_ev = gate0_dir / "v25_3_archipelago_925303_events.csv"
    cont_ev = gate0_dir / "v25_3_continents_925302_events.csv"
    pang_ev = gate0_dir / "v25_3_pangaea_925301_events.csv"
    if not (arch_ev.is_file() and cont_ev.is_file() and pang_ev.is_file()):
        pytest.skip("Real v25_3 Gate-0 events.csv fixtures not present")

    xr_a = fc_eval.parse_xray_events_csv(arch_ev, seat=0)
    assert xr_a["xray_events_present"] is True
    assert xr_a["has_dow_events"] is True
    assert xr_a["seat_dows_initiated"] == 0
    assert xr_a["seat_dows_received"] == 1
    assert xr_a["first_expand_turn"] == 43
    assert xr_a["edu_turn"] == 153
    assert xr_a["nc_turn"] == 187
    assert xr_a["gs_born_count"] >= 2
    assert xr_a["units_killed_land"] == 28
    assert xr_a["units_lost_land"] == 26
    assert xr_a["units_killed_embarked"] == 1
    assert xr_a["units_lost_embarked"] == 1
    assert xr_a["combat_kd_ratio"] == pytest.approx(29 / 27, abs=1e-3)

    xr_c = fc_eval.parse_xray_events_csv(cont_ev, seat=0)
    assert xr_c["seat_dows_initiated"] == 0
    assert xr_c["seat_dows_received"] == 2
    assert xr_c["first_expand_turn"] == 47
    assert xr_c["units_killed_naval"] == 2
    assert xr_c["units_lost_embarked"] == 1

    xr_p = fc_eval.parse_xray_events_csv(pang_ev, seat=0)
    assert xr_p["seat_dows_initiated"] == 0
    assert xr_p["seat_dows_received"] == 1
    assert xr_p["first_expand_turn"] == 44
    assert xr_p["units_lost_embarked"] == 4
    assert xr_p["nc_turn"] is None
    assert xr_p["combat_kd_ratio"] < 0.2


def test_investigator_renders_xray_milestones_kd_and_resolves_blind_spots(tmp_path: Path) -> None:
    """fc_civ_investigator must display authoritative X-Ray milestones/DoW/K/D and mark covered blind spots RESOLVED."""
    src_file = tmp_path / "runs/eval_v25_3/eval_games.jsonl"
    src_file.parent.mkdir(parents=True, exist_ok=True)
    xray_loss = {
        "arm": "challenger",
        "rc": 0,
        "cp_leak": 0,
        "difficulty": "Emperor",
        "map": "Continents",
        "seed": 925302,
        "official_win": False,
        "end_turn": 240,
        "bankrupt_turns": 12,
        "apollo_done_turn": None,
        "ss_parts_added": 0,
        "xray_events_present": True,
        "seat_dows": 0,
        "seat_dows_initiated": 0,
        "seat_dows_received": 2,
        "first_expand_turn": 45,
        "nc_turn": 82,
        "edu_turn": 110,
        "sci_theory_turn": 158,
        "plastics_turn": 192,
        "rocketry_turn": None,
        "gs_born_count": 3,
        "units_killed_land": 41,
        "units_killed_naval": 2,
        "units_killed_embarked": 0,
        "units_lost_land": 44,
        "units_lost_naval": 0,
        "units_lost_embarked": 1,
        "combat_kd_ratio": 0.956,
        "snapshots": {
            "t50": {"cities": 2, "pop": 8, "sci": 14, "happiness": 2, "workers": 1, "gpt": 4},
            "t100": {"cities": 4, "pop": 24, "sci": 70, "happiness": 1, "workers": 3, "techs": 21, "gpt": 5},
            "t150": {"cities": 4, "pop": 45, "sci": 190, "happiness": 0, "techs": 34},
            "t200": {"cities": 4, "pop": 62, "sci": 340, "happiness": 0, "techs": 48},
        },
    }
    src_file.write_text(json.dumps(xray_loss) + "\n", encoding="utf-8")

    loss_rep = inv.reconstruct_recent_losses(tmp_path, source_files=[src_file])
    xs = loss_rep["xray_summary"]
    assert xs["xray_games"] == 1
    assert xs["milestone_deltas"]["nc_turn"]["measured"] == 82.0
    assert xs["milestone_deltas"]["edu_turn"]["measured"] == 110.0
    assert xs["milestone_deltas"]["sci_theory_turn"]["measured"] == 158.0
    assert xs["milestone_deltas"]["plastics_turn"]["measured"] == 192.0
    assert xs["dow"]["total_initiated"] == 0
    assert xs["dow"]["total_received"] == 2
    assert xs["combat_kd"]["units_killed_land"] == 41
    assert xs["combat_kd"]["units_lost_embarked"] == 1

    packet = inv.build_evidence_packet(
        inv.CIV5_DOMAINS[0],
        loss_rep,
        inv.DEFAULT_BLIND_SPOTS,
        ts_utc="2026-12-09T01:00:00Z",
    )
    assert "## Authoritative X-Ray Telemetry vs Strong Human Deity Quick Benchmarks" in packet
    assert "`nc_turn`" in packet and "82.00" in packet
    assert "`edu_turn`" in packet and "110.00" in packet
    assert "`sci_theory_turn`" in packet and "158.00" in packet
    assert "`plastics_turn`" in packet and "192.00" in packet
    assert "DoW=0i/2r" in packet
    assert "KD=0.956[L:41/44,N:2/0,E:0/1]" in packet
    assert "### Resolved Telemetry Blind Spots (X-Ray Active)" in packet
    assert "`tactical_combat_exchange_ratio` [RESOLVED]" in packet

    # Pre-v25_3 rows must NOT falsely mark tactical_combat_exchange_ratio as RESOLVED
    legacy_file = tmp_path / "runs/eval_legacy/eval_games.jsonl"
    legacy_file.parent.mkdir(parents=True, exist_ok=True)
    legacy_row = {k: v for k, v in xray_loss.items() if k not in (
        "xray_events_present", "seat_dows_initiated", "seat_dows_received",
        "first_expand_turn", "nc_turn", "edu_turn", "sci_theory_turn", "plastics_turn",
        "rocketry_turn", "gs_born_count", "units_killed_land", "units_killed_naval",
        "units_killed_embarked", "units_lost_land", "units_lost_naval", "units_lost_embarked",
        "combat_kd_ratio",
    )}
    legacy_file.write_text(json.dumps(legacy_row) + "\n", encoding="utf-8")
    leg_rep = inv.reconstruct_recent_losses(tmp_path, source_files=[legacy_file])
    assert leg_rep["xray_summary"]["xray_games"] == 0
    leg_bs = inv.resolve_xray_blind_spots(inv.DEFAULT_BLIND_SPOTS, leg_rep)
    tact_bs = next(b for b in leg_bs if b["lens_id"] == "tactical_combat_exchange_ratio")
    assert tact_bs["status"] == "OPEN"


def test_v25_3_engine_profile_wiring_and_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify v25_3 profile in fc_online_rl, fc_online_actor_worker, and patch/binary presence."""
    assert "v25_3" in online_rl.VALID_ENGINE_PROFILES
    assert "v25_3" in worker.VALID_ENGINE_PROFILES
    assert "v25_3" in online_rl.ENGINE_PROFILES
    assert "v25_3" in worker.ENGINE_PROFILES

    # Exact v25_2 env flags including SAFE_EMERG_SS=0
    for env in (online_rl.build_engine_actor_env("v25_3"), worker.build_engine_env("v25_3", include_mimalloc=False)):
        assert env["CIV5_FC_V23_INTERFACE"] == "1"
        assert env["CIV5_FC_V24_PLAN_PERSIST"] == "1"
        assert env["CIV5_FC_V24_PLAN_EMA"] == "0.15"
        assert env["CIV5_FC_V24_RIVAL_OBS"] == "1"
        assert env["CIV5_FC_V25_NAVAL_ECON"] == "1"
        assert env["CIV5_FC_V25_SAFE_EMERG_SS"] == "0"

    assert online_rl.resolve_engine_profile("auto", binary="/home/guido/civ5-work/bin/civ5-headless-fc-pure-v25_3-avx2") == "v25_3"
    assert worker.resolve_engine_profile("auto", binary="/home/guido/civ5-work/bin/civ5-headless-fc-pure-v25_3-avx2") == "v25_3"
    assert online_rl._detect_binary_profile_tag("civ5-headless-fc-pure-v25_3-avx2") == "v25_3"

    cfg = online_rl.OnlineRLConfig(lineage_id="v25_3_cfg", engine_profile="v25_3", work_dir=tmp_path / "w")
    assert cfg.engine_profile == "v25_3"
    assert cfg.binary.endswith("civ5-headless-fc-pure-v25_3-avx2")

    # Fail-closed: v25_3 profile refuses v25_2 binary path
    with pytest.raises(ValueError, match="mismatch"):
        online_rl.resolve_local_binary_path(
            "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v25_2-avx2",
            engine_profile="v25_3",
        )

    # Fail-closed: missing local v25_3 binary raises FileNotFoundError
    patched = copy.deepcopy(online_rl.ENGINE_PROFILES)
    missing_bin = tmp_path / "missing_civ5-headless-fc-pure-v25_3-avx2"
    patched["v25_3"]["local_binary"] = str(missing_bin)
    monkeypatch.setattr(online_rl, "ENGINE_PROFILES", patched)
    with pytest.raises(FileNotFoundError, match="v25_3"):
        online_rl.resolve_local_binary_path(str(missing_bin), engine_profile="v25_3")

    # Saved patch diff exists everywhere; compiled Linux binary checked when runs/bin is present
    assert (REPO_ROOT / "cpp/patches/v25_3_xray_events.diff").is_file()
    if (REPO_ROOT / "runs/bin").is_dir():
        assert (REPO_ROOT / "runs/bin/civ5-headless-fc-pure-v25_3-avx2").is_file()


def test_bug74_investigator_uses_pooled_kd_not_ratio_mean_mirage(tmp_path: Path) -> None:
    """Bug #74 regression: fc_civ_investigator must report pooled K/D, not unweighted ratio-mean mirage."""
    src_file = tmp_path / "runs/eval_kd_mirage/eval_games.jsonl"
    src_file.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        # Game 1: peaceful 5/0 -> ratio 5.0
        {
            "arm": "challenger", "rc": 0, "cp_leak": 0, "difficulty": "King", "map": "Archipelago", "seed": 960001,
            "official_win": False, "end_turn": 300, "bankrupt_turns": 0, "xray_events_present": True,
            "units_killed_land": 5, "units_killed_naval": 0, "units_killed_embarked": 0,
            "units_lost_land": 0, "units_lost_naval": 0, "units_lost_embarked": 0,
            "combat_kd_ratio": 5.0, "snapshots": {},
        },
        # Game 2: heavy combat loss 5/40 -> ratio 0.125
        {
            "arm": "challenger", "rc": 0, "cp_leak": 0, "difficulty": "King", "map": "Pangaea", "seed": 960002,
            "official_win": False, "end_turn": 160, "bankrupt_turns": 10, "xray_events_present": True,
            "units_killed_land": 5, "units_killed_naval": 0, "units_killed_embarked": 0,
            "units_lost_land": 40, "units_lost_naval": 0, "units_lost_embarked": 0,
            "combat_kd_ratio": 0.125, "snapshots": {},
        },
    ]
    src_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    rep = inv.reconstruct_recent_losses(tmp_path, source_files=[src_file])
    kd = rep["xray_summary"]["combat_kd"]
    ms_kd = rep["xray_summary"]["milestone_deltas"]["combat_kd_ratio"]
    # True pooled K/D = 10 / 40 = 0.25, whereas unweighted ratio mean = 2.5625!
    assert kd["pooled_kd"] == pytest.approx(0.25, abs=1e-4)
    assert ms_kd["measured"] == pytest.approx(0.25, abs=1e-3)
    assert ms_kd["estimator"] == "pooled_kills_over_losses"
    pkt = inv.build_evidence_packet(inv.CIV5_DOMAINS[0], rep, inv.DEFAULT_BLIND_SPOTS, ts_utc="2026-12-11T10:20:00Z")
    assert "**Pooled K/D:** 0.25" in pkt


def test_eval_fleet_blocks_sealed_deity_seeds_pre_boot(tmp_path: Path) -> None:
    """fc_eval_fleet must refuse 900001..900036 before claiming/booting VMs unless --sealed is passed."""
    import fc_eval_fleet

    fake_ckpt = tmp_path / "c.cvfc"
    fake_ckpt.write_bytes(b"x")
    with pytest.raises(SystemExit, match="900001..900036"):
        fc_eval_fleet.main([
            "--mode", "sealed",
            "--checkpoint", str(fake_ckpt),
            "--tag", "accidental_sealed",
            "--difficulties", "deity",
            "--seed-start", "900001",
            "--n-seeds", "36",
            "--out-dir", str(tmp_path / "out"),
            "--dry-run",
        ])

