"""Focused unit tests for Autonomous Methodology Discovery Loop:
reward-quality auditing, bottleneck routing, and structured EXPERIMENT_LEDGER.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fc_eval  # noqa: E402
import fc_eval_fleet as fleet  # noqa: E402


def _make_row(
    *,
    seed: int,
    map_name: str = "Pangaea.lua",
    difficulty: str = "king",
    official_win: bool = False,
    cap_lost: bool = False,
    combat_kd_ratio: float | None = 1.1,
    kd_net: int = 2,
    t200_sci: float = 210.0,
    bankrupt_turns: int = 8,
    apollo_done_turn: int | None = None,
    ss_parts_offered: int = 0,
    ss_parts_picked: int = 0,
    ss_parts_added: int = 0,
    shaping_score: float | None = None,
    rc: int = 0,
    cp_leak: int = 0,
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "arm": "challenger",
        "difficulty": difficulty,
        "seed": seed,
        "seat": 0,
        "map": map_name,
        "rc": rc,
        "cp_leak": cp_leak,
        "summary_valid": rc == 0,
        "official_ended": True,
        "official_win": official_win,
        "non_time_win": official_win,
        "time_win": False,
        "rival_win": not official_win,
        "victory_type": "SPACE" if official_win else "CUTOFF",
        "end_turn": 300 if official_win else (120 if cap_lost else 320),
        "cap_lost": cap_lost,
        "t200_sci": t200_sci,
        "bankrupt_turns": bankrupt_turns,
        "unhappy_turns": 2,
        "zero_wonder_vts": 0.34 if official_win else (0.08 if cap_lost else 0.20),
        "zero_wonder_vts_rank": 1 if official_win else (6 if cap_lost else 3),
        "combat_kd_ratio": combat_kd_ratio,
        "kd_net": kd_net,
        "apollo_done_turn": apollo_done_turn,
        "ss_parts_offered": ss_parts_offered,
        "ss_parts_picked": ss_parts_picked,
        "ss_parts_added": ss_parts_added,
        "ss_launched": official_win and ss_parts_added >= 6,
        "snapshots": {
            "t100": {"cities": 4, "workers": 4, "sci": 65, "alive": True},
            "t150": {"cities": 4, "workers": 4, "sci": 130, "alive": not cap_lost},
            "t200": {"cities": 4, "workers": 4, "sci": t200_sci, "alive": not cap_lost},
            "terminal": {"cities": 0 if cap_lost else 4, "alive": not cap_lost, "techs": 68},
        },
    }
    if shaping_score is not None:
        row["shaping_score"] = shaping_score
    return row


def test_pangaea_kd_collapse_routes_to_tactical_combat() -> None:
    """(a) Pangaea 0.30 K/D collapse + high Pangaea cap_lost triggers tactical_combat & map_specific_collapse."""
    rows: List[Dict[str, Any]] = []
    # 12 Pangaea games: 0.30 K/D and 10/12 cap_lost (83.3% >= 75%)
    for i in range(12):
        lost = i < 10
        rows.append(
            _make_row(
                seed=810001 + i,
                map_name="Pangaea.lua",
                official_win=False,
                cap_lost=lost,
                combat_kd_ratio=0.30,
                kd_net=-7,
                t200_sci=140.0 if not lost else 60.0,
            )
        )
    # 12 Continents games: 0.55 K/D, 6/12 cap_lost (50%)
    for i in range(12):
        lost = i < 6
        rows.append(
            _make_row(
                seed=810013 + i,
                map_name="Continents.lua",
                official_win=(i == 11),
                cap_lost=lost,
                combat_kd_ratio=0.55,
                kd_net=-4,
                t200_sci=210.0 if not lost else 80.0,
            )
        )
    # 12 Archipelago games: 0.85 K/D, 2/12 cap_lost (16.7% <= 50%), 4 wins
    for i in range(12):
        lost = i < 2
        won = i >= 8
        rows.append(
            _make_row(
                seed=810025 + i,
                map_name="Archipelago.lua",
                official_win=won,
                cap_lost=lost,
                combat_kd_ratio=0.85,
                kd_net=3,
                t200_sci=250.0 if won else (180.0 if not lost else 70.0),
                apollo_done_turn=250 if won else None,
                ss_parts_added=6 if won else 0,
            )
        )

    res = fc_eval.compute_reward_quality_and_routing(rows)
    assert res["combat_kd_pangaea"] == pytest.approx(0.30, abs=1e-4)
    assert res["combat_kd_mean"] < 0.60
    assert res["cap_lost_by_map"]["pangaea"] == pytest.approx(10 / 12, abs=1e-4)
    assert res["cap_lost_by_map"]["archipelago"] == pytest.approx(2 / 12, abs=1e-4)
    assert res["cap_lost_frac"] == pytest.approx(18 / 36, abs=1e-4)
    assert "map_specific_collapse" in res["triggered_audits"]
    assert res["shaping_vs_outcome_auc"] is not None and res["shaping_vs_outcome_auc"] >= 0.65
    assert res["shaping_vs_survival_auc"] is not None and res["shaping_vs_survival_auc"] >= 0.65
    assert res["recommended_track"] == "tactical_combat"


def test_apollo_without_ss_conversion_routes_to_endgame_conversion() -> None:
    """(b) apollo=8, ss_add=2 (0.25 < 0.50) with healthy combat/shaping triggers endgame_conversion."""
    rows: List[Dict[str, Any]] = []
    maps = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")
    for i in range(12):
        has_apollo = i < 8
        # Exactly 2 total ss_parts_added across 8 Apollo games -> 0.25 < 0.50
        ss_add = 1 if i < 2 else 0
        won = i < 2
        rows.append(
            _make_row(
                seed=820001 + i,
                map_name=maps[i % 3],
                official_win=won,
                cap_lost=(i == 11),
                combat_kd_ratio=1.25,
                kd_net=3,
                t200_sci=240.0 if won else 190.0,
                apollo_done_turn=255 if has_apollo else None,
                ss_parts_offered=4 if has_apollo else 0,
                ss_parts_picked=2 if has_apollo else 0,
                ss_parts_added=ss_add,
            )
        )

    res = fc_eval.compute_reward_quality_and_routing(rows)
    assert res["apollo_count"] == 8
    assert res["ss_parts_added"] == 2
    assert res["ss_add_per_apollo"] == pytest.approx(0.25, abs=1e-4)
    assert res["shaping_cap_saturation_frac"] == 0.0
    assert res["recommended_track"] == "endgame_conversion"


def test_saturated_shaping_routes_to_methodology_research_audit() -> None:
    """(c.1) >25% games hitting R6 K/D cap (>=40), bankruptcy cap (>=200), or t200_sci >= 850 triggers audit."""
    rows: List[Dict[str, Any]] = []
    maps = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")
    for i in range(12):
        # 4/12 = 33.3% > 25% saturated via all 3 R6 saturation channels;
        # mid-range R6 values (bkr=150, t200_sci=420) must NOT falsely trigger saturation.
        kd_net = 42 if i == 0 else (-41 if i == 1 else 2)
        bkr = 205 if i == 2 else (150 if i == 4 else 10)
        sci = 860.0 if i == 3 else (420.0 if i == 5 else 200.0)
        rows.append(
            _make_row(
                seed=830001 + i,
                map_name=maps[i % 3],
                official_win=(i < 4),
                cap_lost=False,
                combat_kd_ratio=1.2,
                kd_net=kd_net,
                bankrupt_turns=bkr,
                t200_sci=sci,
                shaping_score=0.80 if i < 4 else 0.20,
            )
        )

    res = fc_eval.compute_reward_quality_and_routing(rows)
    assert res["shaping_cap_saturation_frac"] == pytest.approx(4 / 12, abs=1e-4)
    assert "shaping_cap_saturation" in res["triggered_audits"]
    assert res["recommended_track"] == "methodology_research_audit"


def test_r6_midrange_science_and_bankruptcy_do_not_falsely_saturate() -> None:
    """Regression: R6 two-tier science (300..849) and bkr (125..199) must not trigger false saturation."""
    rows: List[Dict[str, Any]] = []
    maps = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")
    for i in range(12):
        rows.append(
            _make_row(
                seed=835001 + i,
                map_name=maps[i % 3],
                official_win=(i < 4),
                cap_lost=False,
                combat_kd_ratio=1.2,
                kd_net=15,
                bankrupt_turns=150 if i < 6 else 20,
                t200_sci=520.0,
                shaping_score=0.80 if i < 4 else 0.20,
                ss_parts_added=2,
            )
        )
    res = fc_eval.compute_reward_quality_and_routing(rows)
    assert res["shaping_cap_saturation_frac"] == 0.0
    assert "shaping_cap_saturation" not in res["triggered_audits"]
    assert res["recommended_track"] == "scale_up"


def test_inverted_shaping_auc_routes_to_methodology_research_audit() -> None:
    """(c.2) Inverted episode proxy score vs official_win (AUC < 0.65) triggers methodology_research_audit."""
    rows: List[Dict[str, Any]] = []
    maps = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")
    # Winners receive LOWER shaping scores than losers -> exact Mann-Whitney AUC == 0.0 < 0.65
    for i in range(12):
        won = i < 4
        rows.append(
            _make_row(
                seed=840001 + i,
                map_name=maps[i % 3],
                official_win=won,
                cap_lost=False,
                combat_kd_ratio=1.2,
                kd_net=2,
                t200_sci=210.0,
                shaping_score=0.25 if won else 0.85,
            )
        )

    res = fc_eval.compute_reward_quality_and_routing(rows)
    assert res["shaping_vs_outcome_auc"] == 0.0
    assert res["shaping_vs_survival_auc"] is None  # all survived (single class -> null)
    assert "low_shaping_auc" in res["triggered_audits"]
    assert res["recommended_track"] == "methodology_research_audit"

    # Also verify exact null outcome AUC when 0 wins, while inverted survival AUC (< 0.65) still triggers
    no_win_rows = [
        _make_row(
            seed=845001 + i,
            map_name=maps[i % 3],
            official_win=False,
            cap_lost=(i < 4),
            combat_kd_ratio=1.1,
            kd_net=1,
            t200_sci=180.0,
            shaping_score=0.90 if i < 4 else 0.20,  # cap_lost outscores survivors!
        )
        for i in range(12)
    ]
    res_nowin = fc_eval.compute_reward_quality_and_routing(no_win_rows)
    assert res_nowin["shaping_vs_outcome_auc"] is None
    assert res_nowin["shaping_vs_survival_auc"] == 0.0
    assert "low_shaping_auc" in res_nowin["triggered_audits"]
    assert res_nowin["recommended_track"] == "methodology_research_audit"


def test_two_flat_ledger_waves_route_to_methodology_research_audit() -> None:
    """(c.3) Two consecutive waves lifting primary win rate by < +5pp triggers methodology_research_audit."""
    maps = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")
    # Current wave: 3/12 = 25.0% wins, healthy combat/shaping/space
    rows = [
        _make_row(
            seed=850001 + i,
            map_name=maps[i % 3],
            official_win=(i < 3),
            cap_lost=(i >= 10),
            combat_kd_ratio=1.3,
            kd_net=3,
            t200_sci=220.0 if i < 3 else 170.0,
            apollo_done_turn=250 if i < 3 else None,
            ss_parts_added=6 if i < 3 else 0,
            shaping_score=0.85 if i < 3 else (0.10 if i >= 10 else 0.45),
        )
        for i in range(12)
    ]

    # Wave 1: 20.0%, Wave 2: 22.0% (+2.0pp < 5pp), Wave 3 (current): 25.0% (+3.0pp < 5pp)
    flat_history = [
        {"tag": "wave_1", "primary_win_rate_pct": 20.0, "mean_bankrupt_turns": 8.0},
        {"tag": "wave_2", "primary_win_rate_pct": 22.0, "mean_bankrupt_turns": 8.0},
    ]
    res_flat = fc_eval.compute_reward_quality_and_routing(rows, ledger_history=flat_history)
    assert res_flat["win_rate_delta_pp"] == pytest.approx(3.0, abs=1e-4)
    assert "two_flat_waves" in res_flat["triggered_audits"]
    assert res_flat["recommended_track"] == "methodology_research_audit"

    # By contrast, if previous wave jumped +8.0pp, NOT two consecutive flat waves -> scale_up!
    healthy_history = [
        {"tag": "wave_1", "primary_win_rate_pct": 14.0, "mean_bankrupt_turns": 8.0},
        {"tag": "wave_2", "primary_win_rate_pct": 22.0, "mean_bankrupt_turns": 8.0},
    ]
    res_ok = fc_eval.compute_reward_quality_and_routing(rows, ledger_history=healthy_history)
    assert "two_flat_waves" not in res_ok["triggered_audits"]
    assert res_ok["recommended_track"] == "scale_up"


def test_behavioral_triggers_funnel_economy_zero_win_infra() -> None:
    """Verify remaining behavioral anomaly triggers (funnel_cliff, economy_drift, zero_win_streak, infra_friction)."""
    rows = [
        _make_row(
            seed=860001 + i,
            map_name="Continents.lua",
            official_win=False,
            cap_lost=False,
            combat_kd_ratio=1.1,
            kd_net=1,
            bankrupt_turns=35,
            apollo_done_turn=250 if i < 2 else None,
            ss_parts_picked=3 if i < 2 else 0,
            ss_parts_added=0,
        )
        for i in range(6)
    ]
    # Add 1 infra-failed row (rc != 0)
    rows.append(_make_row(seed=860099, rc=-9, cp_leak=-1))

    history = [
        {"tag": "w1", "primary_win_rate_pct": 0.0, "mean_bankrupt_turns": 10.0},
        {"tag": "w2", "primary_win_rate_pct": 0.0, "mean_bankrupt_turns": 12.0},
        {"tag": "w3", "primary_win_rate_pct": 0.0, "mean_bankrupt_turns": 15.0},
    ]
    res = fc_eval.compute_reward_quality_and_routing(rows, ledger_history=history)
    assert "funnel_cliff" in res["triggered_audits"]
    assert "economy_drift" in res["triggered_audits"]
    assert "zero_win_streak" in res["triggered_audits"]
    assert "infra_friction" in res["triggered_audits"]


def test_append_experiment_ledger_jsonl_round_trip_and_fleet_wiring(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """(d) append_experiment_ledger atomic JSONL round-trip + fc_eval_fleet merge_and_summarize integration."""
    ledger_path = tmp_path / "runs" / "EXPERIMENT_LEDGER.jsonl"
    entry_1 = {"tag": "wave_1", "primary_win_rate_pct": 16.7, "recommended_track": "tactical_combat"}
    entry_2 = {"tag": "wave_2", "primary_win_rate_pct": 19.4, "recommended_track": "endgame_conversion"}
    fc_eval.append_experiment_ledger(ledger_path, entry_1)
    fc_eval.append_experiment_ledger(ledger_path, entry_2)

    loaded = fc_eval.load_experiment_ledger(ledger_path)
    assert loaded == [entry_1, entry_2]
    lines = ledger_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0]) == entry_1
    assert json.loads(lines[1]) == entry_2

    # End-to-end merge_and_summarize wiring on a sealed eval: embeds routing, prints [eval_routing], appends 1 record
    shard_p = tmp_path / "shard_0_games.jsonl"
    eval_rows = [
        _make_row(
            seed=870001 + i,
            map_name=("Pangaea.lua", "Continents.lua", "Archipelago.lua")[i % 3],
            official_win=(i < 1),
            cap_lost=(i % 3 == 0),
            combat_kd_ratio=0.35 if i % 3 == 0 else 1.0,
            kd_net=-5 if i % 3 == 0 else 2,
            t200_sci=210.0 if i < 1 else 150.0,
        )
        for i in range(6)
    ]
    shard_p.write_text("\n".join(json.dumps(r) for r in eval_rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out_sealed"
    out_dir.mkdir()
    ns = argparse.Namespace(
        mode="sealed",
        tag="wave_3_sealed",
        checkpoint="/tmp/wave3.cvfc",
        sealed=True,
        dev_ladder=False,
        fast=False,
        no_record_fct1=False,
        gate_metric="official_win",
        target_difficulty="",
        max_fair_drop_pp=None,
        max_bankrupt_delta_turns=15.0,
    )
    capsys.readouterr()
    payload = fleet.merge_and_summarize(
        [shard_p],
        out_dir=out_dir,
        args=ns,
        wall_s=42.0,
        fleet_used=["civ5-rl-exp4"],
        experiment_ledger_path=ledger_path,
    )
    stdout = capsys.readouterr().out
    assert "[eval_routing]" in stdout
    assert "reward_quality_and_routing" in payload
    summary_disk = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))
    assert summary_disk["reward_quality_and_routing"] == payload["reward_quality_and_routing"]
    # Prior ledger had 16.7% -> 19.4% (+2.7pp), wave_3 has 1/6 = 16.67% (-2.73pp) -> 2 consecutive flat waves!
    assert "two_flat_waves" in payload["reward_quality_and_routing"]["triggered_audits"]
    assert payload["reward_quality_and_routing"]["recommended_track"] == "methodology_research_audit"

    loaded_after = fc_eval.load_experiment_ledger(ledger_path)
    assert len(loaded_after) == 3
    assert loaded_after[-1]["tag"] == "wave_3_sealed"
    assert loaded_after[-1]["recommended_track"] == "methodology_research_audit"
    assert loaded_after[-1]["total_games"] == 6

    # Verify fc_eval_fleet auto-populated sibling scientific_registry.db cleanly
    import fc_lab_memory  # noqa: WPS433

    reg_db = ledger_path.parent / "scientific_registry.db"
    assert reg_db.is_file()
    recent_exps = fc_lab_memory.query_recent("experiments", limit=5, db_path=reg_db)
    assert len(recent_exps) == 1
    assert recent_exps[0]["tag"] == "wave_3_sealed"
    assert recent_exps[0]["checkpoint"] == "/tmp/wave3.cvfc"
    assert recent_exps[0]["win_rate_pct"] == pytest.approx(100.0 / 6.0, abs=1e-2)
    assert "two_flat_waves" in recent_exps[0]["notes"]


def test_lab_memory_propose_next_experiments_flags_p0_and_stagnation(tmp_path: Path) -> None:
    """`propose_next_experiments` + `--next-experiments` flags P0 bugs & >=2 flat waves and ranks by IG/USD."""
    import fc_lab_memory  # noqa: WPS433

    db_path = tmp_path / "scientific_registry.db"
    fc_lab_memory.init_db(db_path)

    # Seed 3 flat waves: 15.0% -> 16.5% (+1.5pp) -> 18.0% (+1.5pp) => 2 consecutive flat waves!
    fc_lab_memory.record_experiment(
        tag="wave_1", win_rate_pct=15.0, cap_lost_frac=0.50, combat_kd=0.45,
        apollo_count=4, ss_parts_added=1, verdict="NO-PROMOTE", ts_utc="2026-12-01T00:00:00Z", db_path=db_path,
    )
    fc_lab_memory.record_experiment(
        tag="wave_2", win_rate_pct=16.5, cap_lost_frac=0.48, combat_kd=0.50,
        apollo_count=5, ss_parts_added=1, verdict="NO-PROMOTE", ts_utc="2026-12-02T00:00:00Z", db_path=db_path,
    )
    fc_lab_memory.record_experiment(
        tag="wave_3", win_rate_pct=18.0, cap_lost_frac=0.47, combat_kd=0.52,
        apollo_count=6, ss_parts_added=1, verdict="NO-PROMOTE", ts_utc="2026-12-03T00:00:00Z", db_path=db_path,
    )
    fc_lab_memory.record_hypothesis(
        program="pbrs_reward",
        statement="Policy-invariant PBRS potential shaping removes shaping saturation without altering optimal policy.",
        discriminating_experiment="Compare PBRS vs R6 shaping AUC on 36-seed King/Prince eval.",
        status="PROPOSED",
        db_path=db_path,
    )

    plan_clean = fc_lab_memory.propose_next_experiments(db_path)
    assert plan_clean["stagnation_detected"] is True
    assert plan_clean["consecutive_flat_waves"] == 2
    assert any(a["type"] == "STAGNATION_FLAT_WAVES" for a in plan_clean["alerts"])
    tracks = plan_clean["ranked_tracks"]
    assert len(tracks) == 4
    # Strictly sorted by info_gain_per_usd descending
    ig_per_usd = [t["info_gain_per_usd"] for t in tracks]
    assert ig_per_usd == sorted(ig_per_usd, reverse=True)
    # Naive Turn-0 baseline must be deprioritized below PBRS/Backwards/Counterfactual under stagnation
    assert tracks[-1]["track"] == "turn0_baseline_rl"
    pbrs_row = next(t for t in tracks if t["track"] == "pbrs_reward_shaping")
    assert len(pbrs_row["linked_hypotheses"]) == 1

    # Now insert an OPEN P0 bug -> must surface OPEN_P0_BUGS alert and rank p0_bug_remediation #1!
    fc_lab_memory.record_bug(
        category="serialization",
        severity="P0",
        title="Simulated open P0 serializer regression",
        reproducer="python3 scripts/fc_continuous_verifier.py --offline-only",
        status="OPEN",
        db_path=db_path,
    )
    plan_p0 = fc_lab_memory.propose_next_experiments(db_path)
    assert len(plan_p0["open_p0_bugs"]) == 1
    assert plan_p0["alerts"][0]["type"] == "OPEN_P0_BUGS"
    assert plan_p0["ranked_tracks"][0]["track"] == "p0_bug_remediation"
    assert all(t["blocked_by_p0"] for t in plan_p0["ranked_tracks"][1:])

    # Verify CLI `--next-experiments --json` works cleanly
    rc = fc_lab_memory.main(["--db", str(db_path), "--next-experiments", "--json"])
    assert rc == 0


def test_pooled_combat_kd_eliminates_peaceful_ratio_mirage() -> None:
    """Pooled K/D (`sum(kills) / max(1, sum(losses))`) prevents peaceful 6.0-ratio games from masking 0.547 K/D."""
    rows: List[Dict[str, Any]] = []
    # 4 peaceful games: 6 kills, 0 losses each -> per-game combat_kd_ratio = 6.0!
    for i in range(4):
        r = _make_row(
            seed=880001 + i,
            map_name="Archipelago.lua",
            official_win=True,
            cap_lost=False,
            combat_kd_ratio=6.0,
            kd_net=6,
            t200_sci=230.0,
            apollo_done_turn=250,
            ss_parts_added=6,
        )
        r.update({
            "units_killed_land": 6,
            "units_killed_naval": 0,
            "units_killed_embarked": 0,
            "units_lost_land": 0,
            "units_lost_naval": 0,
            "units_lost_embarked": 0,
        })
        rows.append(r)

    # 12 Pangaea war games: 12 kills / 25 losses each (per-game ratio 0.48; pooled = 144/300 = 0.48)
    for i in range(12):
        r = _make_row(
            seed=880101 + i,
            map_name="Pangaea.lua",
            official_win=False,
            cap_lost=(i < 6),
            combat_kd_ratio=0.48,
            kd_net=-13,
            t200_sci=170.0 if i >= 6 else 70.0,
        )
        r.update({
            "units_killed_land": 10,
            "units_killed_naval": 1,
            "units_killed_embarked": 1,
            "units_lost_land": 20,
            "units_lost_naval": 2,
            "units_lost_embarked": 3,
        })
        rows.append(r)

    # 20 Continents war games: 10 kills / 20 losses each (per-game ratio 0.50; pooled = 200/400 = 0.50)
    # Total across all 36 games: kills = 24 + 144 + 200 = 368, losses = 0 + 300 + 400 = 700
    # Pooled K/D = 368 / 700 = 0.5257 (< 0.60 -> routes to tactical_combat!),
    # whereas unweighted mean-of-ratios would be (4*6.0 + 12*0.48 + 20*0.50) / 36 = 1.1044!
    for i in range(20):
        r = _make_row(
            seed=880201 + i,
            map_name="Continents.lua",
            official_win=(i < 2),
            cap_lost=(i >= 14),
            combat_kd_ratio=0.50,
            kd_net=-10,
            t200_sci=210.0 if i < 2 else 150.0,
            apollo_done_turn=255 if i < 2 else None,
            ss_parts_added=6 if i < 2 else 0,
        )
        r.update({
            "units_killed_land": 8,
            "units_killed_naval": 2,
            "units_killed_embarked": 0,
            "units_lost_land": 16,
            "units_lost_naval": 2,
            "units_lost_embarked": 2,
        })
        rows.append(r)

    res = fc_eval.compute_reward_quality_and_routing(rows)
    assert res["combat_kd_mean"] == pytest.approx(368.0 / 700.0, abs=1e-4)
    assert res["combat_kd_pangaea"] == pytest.approx(144.0 / 300.0, abs=1e-4)
    assert res["recommended_track"] == "tactical_combat"

    # Zero-loss edge case: denominator clamped at max(1, sum(losses))
    zero_loss_row = _make_row(seed=880999, map_name="Pangaea.lua", combat_kd_ratio=5.0, kd_net=5)
    zero_loss_row.update({
        "units_killed_land": 5,
        "units_killed_naval": 0,
        "units_killed_embarked": 0,
        "units_lost_land": 0,
        "units_lost_naval": 0,
        "units_lost_embarked": 0,
    })
    res_zl = fc_eval.compute_reward_quality_and_routing([zero_loss_row])
    assert res_zl["combat_kd_mean"] == pytest.approx(5.0, abs=1e-4)
    assert res_zl["combat_kd_pangaea"] == pytest.approx(5.0, abs=1e-4)


def test_recovery_rows_are_not_wave_predecessors():
    import fc_lab_memory as memory
    panel = dict(tag="panel", win_rate_pct=20.0)
    assert memory._is_comparable_production_wave(panel)
    for shard in (dict(tag="panel_shard6"), dict(out_dir="runs/arb998/recovery_m12_s3"),
                  dict(config_json='{"out_dir":"runs/arb997/recovery6"}')):
        entry = {**panel, **shard, "win_rate_pct": 30.0}
        assert not memory._is_comparable_production_wave(entry)
        result = fc_eval.compute_reward_quality_and_routing([dict(rc=0, cp_leak=0, official_win=True)],
                                                           ledger_history=[panel, entry])
        assert result["win_rate_delta_pp"] == 80.0


def test_specialist_matches_evaluator_major_combat_counts():
    from fc_specialist_analysts import _row_kills_losses
    broad = dict(units_killed_land=15, units_lost_land=8, units_lost_naval=2)
    for row in (broad, dict(broad, major_combat_kills=4, major_combat_losses=9),
                dict(broad, major_combat_kills=0, major_combat_losses=0), dict(units_lost_land=3)):
        assert _row_kills_losses(row) == fc_eval._row_combat_kills_losses(row)


def test_routing_excludes_other_difficulties_and_unscoped_deltas():
    rows = [_make_row(seed=i, difficulty="emperor", official_win=i < 3,
                      shaping_score=float(i < 3), bankrupt_turns=22) for i in range(10)]
    king = dict(difficulties=["King"], primary_win_rate_pct=31, mean_bankrupt_turns=1)
    old = dict(difficulty="EMPEROR", primary_win_rate_pct=29,
               mean_bankrupt_turns=22, win_rate_delta_pp=-2)
    history = [dict(king, primary_win_rate_pct=33), king]
    result = fc_eval.compute_reward_quality_and_routing(rows, history)
    assert result["win_rate_delta_pp"] is None
    assert "two_flat_waves" not in result["triggered_audits"]
    assert "economy_drift" not in result["triggered_audits"]
    # Legacy deltas may themselves cross difficulties. Require two scoped rates.
    result = fc_eval.compute_reward_quality_and_routing(rows, [old, *history])
    assert result["win_rate_delta_pp"] == 1
    assert "two_flat_waves" not in result["triggered_audits"]
    earlier = dict(difficulties="emperor", primary_win_rate_pct=28)
    result = fc_eval.compute_reward_quality_and_routing(rows, [earlier, old, *history])
    assert "two_flat_waves" in result["triggered_audits"]
    result = fc_eval.compute_reward_quality_and_routing(
        rows, [dict(king, difficulties=["emperor", "king"]), dict(primary_win_rate_pct=33)])
    assert result["win_rate_delta_pp"] is None


def test_first_deity_fleet_receipt_has_no_king_predecessor(tmp_path):
    ledger = tmp_path / "EXPERIMENT_LEDGER.jsonl"
    # Reproduce arb1030. The fleet used to drop labelled King receipts
    # before routing, leaving an unlabelled King write-up as the last rate.
    for entry in (dict(tag="king_writeup", win_rate_pct=14.48),
                  dict(tag="king_elite", difficulties=["king"], primary_win_rate_pct=31.78)):
        fc_eval.append_experiment_ledger(ledger, entry)
    shard = tmp_path / "shard.jsonl"
    shard.write_text(json.dumps(_make_row(seed=888100, difficulty="deity")) + "\n")
    args = argparse.Namespace(mode="sealed", tag="deity_screen", checkpoint="model.cvfc",
                              sealed=False, dev_ladder=False, fast=False, no_record_fct1=True,
                              gate_metric="official_win", target_difficulty="",
                              max_fair_drop_pp=None, max_bankrupt_delta_turns=15.0)
    result = fleet.merge_and_summarize([shard], out_dir=tmp_path, args=args, wall_s=1.,
                                       fleet_used=["worker"], experiment_ledger_path=ledger)
    assert result["reward_quality_and_routing"]["win_rate_delta_pp"] is None
    assert fc_eval.load_experiment_ledger(ledger)[-1]["win_rate_delta_pp"] is None


def test_bug208_counterfactual_verifier_requires_overall_paired_lift():
    """Bug #208: conditioning McNemar solely on baseline losses forces n10=0 so two equal-strength
    complementary policies mutually 'verify' each other. Require overall paired win-rate lift."""
    base_rows, intv_rows = [], []
    for s in range(24):
        if s < 12:
            base_rows.append({"difficulty": "king", "seed": s, "seat": 0, "official_win": False, "loss_cause": "military_collapse"})
            intv_rows.append({"difficulty": "king", "seed": s, "seat": 0, "official_win": True, "loss_cause": "win"})
        else:
            base_rows.append({"difficulty": "king", "seed": s, "seat": 0, "official_win": True, "loss_cause": "win"})
            intv_rows.append({"difficulty": "king", "seed": s, "seat": 0, "official_win": False, "loss_cause": "military_collapse"})

    res_ab = fc_eval.verify_loss_cause_counterfactual(base_rows, intv_rows, target_cause="military_collapse", n_boot=500)
    res_ba = fc_eval.verify_loss_cause_counterfactual(intv_rows, base_rows, target_cause="military_collapse", n_boot=500)
    assert res_ab["status"] == fc_eval.LOSS_CAUSE_CONFIDENCE_REFUTED
    assert res_ba["status"] == fc_eval.LOSS_CAUSE_CONFIDENCE_REFUTED
    assert res_ab["overall_n_flipped_to_win"] == 12 and res_ab["overall_n_regressed_to_loss"] == 12
    assert res_ab["overall_mcnemar_p"] == 1.0

    # Genuine intervention rescuing 12 military_collapse losses with 0 regressions MUST still VERIFY
    good_intv = [dict(r, official_win=True, loss_cause="win") for r in base_rows]
    res_good = fc_eval.verify_loss_cause_counterfactual(base_rows, good_intv, target_cause="military_collapse", n_boot=500)
    assert res_good["status"] == fc_eval.LOSS_CAUSE_CONFIDENCE_VERIFIED
    assert res_good["overall_n_flipped_to_win"] == 12 and res_good["overall_n_regressed_to_loss"] == 0


def test_bug329_invalid_eval_rows_excluded_from_reward_routing_and_non_circular_auc() -> None:
    """Bug #329 regression: rc=0 rows with summary_valid=False, cp_leak!=0, missing_audit=True,
    or loss_cause='infra_error' must be excluded from n_games/WR/routing and counted in infra_friction;
    also verify non-circular survival AUC removes direct cap_lost terms from fallback proxy."""
    for bad in (
        {"summary_valid": False, "cp_leak": 0},
        {"cp_leak": 1},
        {"missing_audit": True, "cp_leak": 0},
        {"loss_cause": "infra_error", "cp_leak": 0},
    ):
        row = dict(bad, rc=0, official_win=True)
        res = fc_eval.compute_reward_quality_and_routing([row])
        assert res["n_games"] == 0
        assert res["official_wins"] == 0
        assert res["primary_win_rate_pct"] == 0.0
        assert "infra_friction" in res["triggered_audits"]
        assert res["recommended_track"] == "infra_debug"

    # Non-circular survival AUC must NOT report 1.0 when only cap_lost varies and all other features are identical
    circ_rows = [
        {"rc": 0, "cp_leak": 0, "cap_lost": True, "end_turn": 200, "t200_sci": 200.0},
        {"rc": 0, "cp_leak": 0, "cap_lost": False, "end_turn": 200, "t200_sci": 200.0},
    ]
    res_circ = fc_eval.compute_reward_quality_and_routing(circ_rows)
    assert res_circ["shaping_vs_survival_auc"] == 1.0
    assert res_circ["shaping_vs_survival_non_circular_auc"] == 0.5


def test_bug340_bug341_counterfactual_integrity_and_fleet_100p_min(tmp_path) -> None:
    """Council #105 regression (Bugs #340/#341):
    1. verify_loss_cause_counterfactual MUST reject cp_leak>0, mismatched opening context
       (while allowing intentional engine_hash diffs), invalid audit, and duplicate keys.
    2. fc_eval_fleet.merge_and_summarize MUST default official fleet promotion to min_paired_games=100
       (refusing PROMOTE on an 18-pair panel when dev_ladder=False).
    """
    base = [
        dict.fromkeys(fc_eval._PAIR_CONTEXT, "x")
        | dict(
            seed=i,
            seat=0,
            difficulty="king",
            rc=0,
            cp_leak=0,
            official_ended=True,
            summary_valid=True,
            missing_audit=False,
            unhandled=0,
            neural_ownership_pct=100,
            official_win=False,
            non_time_win=False,
            loss_cause="siege",
        )
        for i in range(18)
    ]
    cand = [dict(r, official_win=True, non_time_win=True, loss_cause="win") for r in base]

    # Clean match with intentional engine_hash counterfactual diff MUST still verify
    cand_eng = [dict(r, engine_hash="new_eng_sha") for r in cand]
    assert fc_eval.verify_loss_cause_counterfactual(base, cand_eng, "siege", n_boot=300)["status"] == fc_eval.LOSS_CAUSE_CONFIDENCE_VERIFIED

    # FoW leak, mismatched map/db/civ context, missing audit, or duplicate key MUST fail closed
    for bad_patch in (
        {"cp_leak": 1},
        {"map": "Archipelago"},
        {"db_hash": "other_db"},
        {"missing_audit": True},
        {"summary_valid": False},
    ):
        bad_cand = [dict(r, **bad_patch) for r in cand]
        res = fc_eval.verify_loss_cause_counterfactual(base, bad_cand, "siege", n_boot=300)
        assert res["status"] == fc_eval.LOSS_CAUSE_CONFIDENCE_REFUTED, f"Expected REFUTED for {bad_patch}, got {res}"
        assert "INTEGRITY_FAIL" in res["reason"]

    dup_cand = list(cand) + [dict(cand[0])]
    res_dup = fc_eval.verify_loss_cause_counterfactual(base, dup_cand, "siege", n_boot=300)
    assert res_dup["status"] == fc_eval.LOSS_CAUSE_CONFIDENCE_REFUTED
    assert "duplicate_key" in res_dup["reason"]

    # Bug #341: Official fleet merge_and_summarize (dev_ladder=False) must NOT promote on 18 pairs
    shard = tmp_path / "fleet18.jsonl"
    rows = [dict(r, arm="champion") for r in base] + [dict(r, arm="challenger") for r in cand]
    shard.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    args = argparse.Namespace(
        mode="sealed",
        tag="bug341_18p_check",
        checkpoint="cand.cvfc",
        sealed=False,
        dev_ladder=False,
        fast=False,
        no_record_fct1=True,
        gate_metric="non_time_win",
        target_difficulty="",
        max_fair_drop_pp=None,
        max_bankrupt_delta_turns=15.0,
    )
    out = fleet.merge_and_summarize(
        [shard],
        out_dir=tmp_path,
        args=args,
        wall_s=1.0,
        fleet_used=["worker"],
        experiment_ledger_path=tmp_path / "ledger.jsonl",
    )
    assert out["promotion_gate"]["verdict"] == "NO-PROMOTE"
    assert out["promotion_gate"]["checks"]["min_paired_games"] == 100


@pytest.mark.parametrize(("anomaly", "track"), [
    ("infra_friction", "infra_debug"),
    ("economy_drift", "methodology_research_audit"),
    ("funnel_cliff", "endgame_conversion"),
])
def test_isolated_anomaly_prevents_scale_up(anomaly, track):
    rows = [_make_row(seed=i, map_name="Continents", bankrupt_turns=20) for i in range(6)]
    history = []
    if anomaly == "infra_friction":
        rows[0]["rc"] = 1
    elif anomaly == "economy_drift":
        history = [{"difficulty": "king", "mean_bankrupt_turns": 5}]
    else:
        rows[0]["ss_parts_picked"] = 6
    result = fc_eval.compute_reward_quality_and_routing(rows, ledger_history=history)
    assert result["triggered_audits"] == [anomaly]
    assert result["recommended_track"] == track


@pytest.mark.parametrize("known", [None, 0, 2])
def test_incomplete_apollo_telemetry_is_not_zero(known: int | None) -> None:
    rows = [_make_row(seed=i, apollo_done_turn=205) for i in range(2)]
    rows[0].update(ss_parts_offered=None, ss_parts_picked=None, ss_parts_added=None)
    rows[1].update(ss_parts_picked=6, ss_parts_added=known)
    result = fc_eval.compute_reward_quality_and_routing(rows)
    assert result["recommended_track"] == "methodology_research_audit"
    assert "incomplete_space_telemetry" in result["triggered_audits"]
    assert "funnel_cliff" not in result["triggered_audits"]
    assert result["ss_parts_added"] is None
    assert result["ss_add_per_apollo"] is None
    assert result["apollo_missing_parts"] == 1 + (known is None)


def test_non_apollo_missing_counts_do_not_hide_measured_zero() -> None:
    rows = [_make_row(seed=1, apollo_done_turn=205), _make_row(seed=2)]
    rows[1]["ss_parts_added"] = None
    result = fc_eval.compute_reward_quality_and_routing(rows)
    assert result["recommended_track"] == "endgame_conversion"
    assert result["ss_add_per_apollo"] == 0


@pytest.mark.parametrize("score", [None, "bad", float("nan"), float("inf")])
@pytest.mark.parametrize("cities", [0, 1, 4])
def test_survival_diagnostic_is_invariant_to_capital_label(score, cities):
    rows = [dict(cp_leak=0, cap_lost=lost, cities_lost=cities, shaping_total=score)
            for lost in (True, False)]
    result = fc_eval.compute_reward_quality_and_routing(rows)
    assert result["shaping_vs_survival_auc"] == 1.
    assert result["shaping_vs_survival_non_circular_auc"] == .5


def test_survival_diagnostic_preserves_finite_proxy_and_city_signal():
    rows = [dict(cp_leak="0", cap_lost=lost, cities_lost=int(lost),
                 shaping_score="bad", shaping_total=int(lost)) for lost in (True, False)]
    for expected in (0., 1.):
        result = fc_eval.compute_reward_quality_and_routing(rows)
        assert result["shaping_vs_survival_non_circular_auc"] == expected
        for row in rows:
            row.pop("shaping_total", None)
