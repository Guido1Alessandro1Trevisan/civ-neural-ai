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
    """(c.1) >25% games hitting K/D cap, bankruptcy cap, or t200_sci >= 280 triggers methodology_research_audit."""
    rows: List[Dict[str, Any]] = []
    maps = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")
    for i in range(12):
        # 4/12 = 33.3% > 25% saturated via all 3 saturation channels
        kd_net = 42 if i == 0 else (-41 if i == 1 else 2)
        bkr = 130 if i == 2 else 10
        sci = 295.0 if i == 3 else 200.0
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
