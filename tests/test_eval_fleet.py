"""Unit tests for Anytime-Valid Sequential Early-Stopping & Multiple-Testing Guard in `scripts/fc_eval_fleet.py`."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fc_eval_fleet as fleet  # noqa: E402


def test_paired_confidence_sequence_bounds_symmetry_and_monotonicity() -> None:
    """CS brackets empirical delta, is anti-symmetric under (b, c) swap, narrows with N, and validates inputs."""
    cs_empty = fleet.compute_paired_confidence_sequence(0, 0, 0, alpha=0.05, n_hypotheses=1)
    assert cs_empty["lower"] == -1.0
    assert cs_empty["upper"] == 1.0
    assert cs_empty["e_value"] == 1.0
    assert cs_empty["anytime_p"] == 1.0
    assert cs_empty["effective_alpha"] == 0.05

    # Exact symmetry under swapping cand_only_wins <-> base_only_wins
    cs_pos = fleet.compute_paired_confidence_sequence(45, 20, 300, alpha=0.05, n_hypotheses=1)
    cs_neg = fleet.compute_paired_confidence_sequence(20, 45, 300, alpha=0.05, n_hypotheses=1)
    assert cs_pos["lower"] <= cs_pos["delta"] <= cs_pos["upper"]
    assert cs_pos["cs_lower_pp"] <= cs_pos["delta_pp"] <= cs_pos["cs_upper_pp"]
    assert abs(cs_pos["delta"] + cs_neg["delta"]) < 1e-6
    assert abs(cs_pos["lower"] + cs_neg["upper"]) < 1e-5
    assert abs(cs_pos["upper"] + cs_neg["lower"]) < 1e-5
    assert abs(cs_pos["e_value"] - cs_neg["e_value"]) < 1e-5
    assert abs(cs_pos["anytime_p"] - cs_neg["anytime_p"]) < 1e-6

    # Monotonic narrowing as N scales up at fixed empirical proportions (10% cand-only, 10% base-only)
    widths: List[float] = []
    for k in (1, 2, 4, 8):
        csk = fleet.compute_paired_confidence_sequence(10 * k, 10 * k, 100 * k, alpha=0.05)
        widths.append(csk["cs_upper_pp"] - csk["cs_lower_pp"])
    assert all(widths[i + 1] < widths[i] for i in range(len(widths) - 1)), f"CS did not narrow: {widths}"

    # Zero-discordant pairs still narrow symmetrically around 0 as N grows
    z1 = fleet.compute_paired_confidence_sequence(0, 0, 180)
    z2 = fleet.compute_paired_confidence_sequence(0, 0, 720)
    assert z1["delta_pp"] == 0.0 and z2["delta_pp"] == 0.0
    assert abs(z1["cs_lower_pp"] + z1["cs_upper_pp"]) < 1e-3
    assert z2["cs_upper_pp"] < z1["cs_upper_pp"]

    # Invalid inputs raise ValueError
    with pytest.raises(ValueError):
        fleet.compute_paired_confidence_sequence(-1, 0, 10)
    with pytest.raises(ValueError):
        fleet.compute_paired_confidence_sequence(6, 5, 10)
    with pytest.raises(ValueError):
        fleet.compute_paired_confidence_sequence(1, 1, 10, alpha=0.0)
    with pytest.raises(ValueError):
        fleet.compute_paired_confidence_sequence(1, 1, 10, alpha=1.0)


def test_sequential_futility_triggers_on_clear_loser_and_guards_min_pairs() -> None:
    """Stops on provable statistical futility when n_pairs >= min_pairs, guards min_pairs, and detects superiority."""
    # Below min_pairs=180 -> MUST continue even with strong negative signal
    early = fleet.evaluate_sequential_futility(3, 15, 90, min_pairs=180, min_improvement_pp=0.0, alpha=0.05)
    assert early["decision"] == "continue"
    assert "below_min_pairs" in early["reason"]

    # Clearly losing arm at N=180 (6 vs 30 => -13.33pp) -> provable futility!
    loser = fleet.evaluate_sequential_futility(6, 30, 180, min_pairs=180, min_improvement_pp=0.0, alpha=0.05)
    assert loser["decision"] == "stop_futile"
    assert loser["delta_pp"] < -13.0
    assert loser["cs_upper_pp"] < 0.0
    assert loser["e_value"] > 100.0
    assert loser["anytime_p"] < 0.01

    # Clearly winning arm at N=720 (96 vs 48 => +6.67pp) -> promote-ready superiority!
    winner = fleet.evaluate_sequential_futility(96, 48, 720, min_pairs=180, min_improvement_pp=0.0, alpha=0.05)
    assert winner["decision"] == "stop_promote_ready"
    assert winner["cs_lower_pp"] > 0.0
    assert winner["anytime_p"] < 0.01


def test_sequential_futility_no_false_stop_on_noisy_pred0171_recovery() -> None:
    """Noisy early 2-3pp dip (pred_0171-style recovery) MUST NOT trigger premature futility stopping."""
    # Single snapshot at N=180 with -2.78pp dip (15 vs 20)
    dip = fleet.evaluate_sequential_futility(15, 20, 180, min_pairs=180, min_improvement_pp=0.0, alpha=0.05)
    assert dip["decision"] == "continue"
    assert dip["cs_upper_pp"] > 0.0

    # Full sequential peeking trajectory that dips -2.5pp early then recovers to +5pp at N=720
    checkpoints = [
        (8, 11, 90),    # -3.3pp (below min_pairs)
        (15, 20, 180),  # -2.8pp (noisy early dip)
        (27, 32, 270),  # -1.9pp (still noisy)
        (42, 41, 360),  # +0.3pp (crossing back positive)
        (72, 54, 540),  # +3.3pp
        (102, 66, 720), # +5.0pp
    ]
    decisions = []
    for b, c, n in checkpoints:
        res = fleet.evaluate_sequential_futility(b, c, n, min_pairs=180, min_improvement_pp=0.0, alpha=0.05)
        decisions.append(res["decision"])
        assert res["decision"] != "stop_futile", f"False futility stop at N={n} ({b}v{c}): {res}"
    assert decisions[-1] in ("continue", "stop_promote_ready")


def test_multiple_testing_n_hypotheses_widens_cs_and_adjusts_effective_alpha() -> None:
    """Bonferroni/Holm n_hypotheses strictly shrinks effective_alpha, widens CS, and protects borderline arms."""
    cs1 = fleet.compute_paired_confidence_sequence(8, 30, 180, alpha=0.05, n_hypotheses=1)
    cs5 = fleet.compute_paired_confidence_sequence(8, 30, 180, alpha=0.05, n_hypotheses=5)
    cs20 = fleet.compute_paired_confidence_sequence(8, 30, 180, alpha=0.05, n_hypotheses=20)

    assert cs1["effective_alpha"] == pytest.approx(0.05)
    assert cs5["effective_alpha"] == pytest.approx(0.01)
    assert cs20["effective_alpha"] == pytest.approx(0.0025)

    w1 = cs1["cs_upper_pp"] - cs1["cs_lower_pp"]
    w5 = cs5["cs_upper_pp"] - cs5["cs_lower_pp"]
    w20 = cs20["cs_upper_pp"] - cs20["cs_lower_pp"]
    assert w1 < w5 < w20
    assert cs20["cs_lower_pp"] < cs5["cs_lower_pp"] < cs1["cs_lower_pp"]
    assert cs1["cs_upper_pp"] < cs5["cs_upper_pp"] < cs20["cs_upper_pp"]
    assert cs5["adjusted_anytime_p"] >= cs1["adjusted_anytime_p"]

    # Borderline loser that triggers stop_futile at K=1 stays continue when corrected for K=20 simultaneous hypotheses
    v1 = fleet.evaluate_sequential_futility(8, 30, 180, min_pairs=180, alpha=0.05, n_hypotheses=1)
    v20 = fleet.evaluate_sequential_futility(8, 30, 180, min_pairs=180, alpha=0.05, n_hypotheses=20)
    assert v1["decision"] == "stop_futile"
    assert v20["decision"] == "continue"


def test_anytime_valid_type1_error_control_under_continuous_peeking() -> None:
    """Under H0 (equal strength), peeking every 30 pairs must respect family-wise alpha=0.05."""
    rng = random.Random(20261213)
    false_stops = 0
    trials = 250
    for _ in range(trials):
        b = c = 0
        for step in range(1, 361):
            u = rng.random()
            if u < 0.10:
                b += 1
            elif u < 0.20:
                c += 1
            if step >= 180 and step % 30 == 0:
                verdict = fleet.evaluate_sequential_futility(b, c, step, min_pairs=180, alpha=0.05)
                if verdict["decision"] in ("stop_futile", "stop_promote_ready"):
                    false_stops += 1
                    break
    assert (false_stops / trials) <= 0.05, f"Anytime Type-I error exceeded 0.05: {false_stops}/{trials}"


def _make_eval_row(arm: str, seed: int, map_name: str, win: bool, diff: str = "emperor") -> Dict[str, Any]:
    return {
        "arm": arm,
        "seed": seed,
        "seat": 0,
        "map": map_name,
        "difficulty": diff,
        "engine_hash": "abc1234567890def",
        "db_hash": "db1234567890abcd",
        "lua_hash": "lua1234567890abc",
        "major_civs": ["CIVILIZATION_BABYLON", "CIVILIZATION_KOREA"],
        "major_leaders": ["LEADER_NEBUCHADNEZZAR", "LEADER_SEJONG"],
        "seat_civ": "CIVILIZATION_BABYLON",
        "seat_leader": "LEADER_NEBUCHADNEZZAR",
        "rc": 0,
        "summary_valid": True,
        "official_ended": True,
        "official_win": win,
        "non_time_win": win,
        "unhandled": 0,
        "neural_ownership_pct": 100,
        "missing_audit": False,
        "cap_lost": not win,
        "zero_wonder_vts_rank": 1 if win else 4,
        "t100_cities": 4,
        "t100_workers": 4,
        "t200_sci": 120.0,
        "bankrupt_turns": 0,
        "cp_leak": 0,
        "audit_cp_leak": 0,
        "apollo_done": win,
        "ss_parts_added": 6 if win else 0,
        "ss_launched": win,
    }


def test_merge_and_summarize_emits_sequential_stats_and_respects_futility_early_stop(tmp_path: Path) -> None:
    """Paired merge_and_summarize emits `sequential_stats` and enforces NO-PROMOTE on sequential futility stop."""
    maps = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")
    rows: List[Dict[str, Any]] = []
    # 180 matched seeds cycling across 3 maps; candidate loses 6 vs 30 discordant pairs (-13.33pp)
    for pair_idx in range(180):
        s = 960001 + pair_idx
        m = maps[pair_idx % 3]
        if pair_idx < 6:
            cw, hw = True, False
        elif pair_idx < 36:
            cw, hw = False, True
        else:
            cw, hw = False, False
        rows.append(_make_eval_row("challenger", s, m, cw))
        rows.append(_make_eval_row("champion", s, m, hw))

    b, c, n = fleet.count_paired_outcomes_from_rows(rows, metric="official_win")
    assert (b, c, n) == (6, 30, 180)

    shard = tmp_path / "shard_0_games.jsonl"
    shard.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    args = argparse.Namespace(
        mode="sealed",
        tag="seq_futile_test",
        gate_metric="official_win",
        target_difficulty="emperor",
        max_fair_drop_pp=None,
        max_bankrupt_delta_turns=15.0,
        dev_ladder=False,
        fast=True,
        no_record_fct1=True,
        sealed=False,
        checkpoint="cand.cvfc",
        n_hypotheses=2,
        min_futility_pairs=180,
        sequential_alpha=0.05,
        sequential_min_improvement_pp=0.0,
    )
    seq_rep = fleet.evaluate_sequential_futility(b, c, n, min_pairs=180, n_hypotheses=2)
    assert seq_rep["decision"] == "stop_futile"

    payload = fleet.merge_and_summarize(
        [shard],
        out_dir=out_dir,
        args=args,
        wall_s=12.5,
        fleet_used=["vm1"],
        sequential_futility_report=seq_rep,
        engine_env={},
        experiment_ledger_path=tmp_path / "ledger.jsonl",
        registry_db_path=tmp_path / "reg.db",
    )
    assert "sequential_stats" in payload
    ss = payload["sequential_stats"]
    assert ss["n_pairs"] == 180
    assert ss["cand_only_wins"] == 6
    assert ss["base_only_wins"] == 30
    assert ss["n_hypotheses"] == 2
    assert ss["effective_alpha"] == pytest.approx(0.025)
    assert ss["decision"] == "stop_futile"
    assert payload["promotion_gate"]["verdict"] == "NO-PROMOTE"
    assert payload["promotion_gate"]["sequential_futility_early_stop"] is True
    assert "SEQUENTIAL_FUTILITY_EARLY_STOP" in payload["promotion_gate"]["reasons"]


def test_cli_dry_run_exposes_sequential_futility_flags_and_wave_planning(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI accepts --sequential-futility / --min-futility-pairs / --n-hypotheses with full backwards compatibility."""
    ckpt = tmp_path / "cand.cvfc"
    champ = tmp_path / "champ.cvfc"
    ckpt.write_bytes(b"cand")
    champ.write_bytes(b"champ")

    waves = fleet.plan_sequential_seed_waves(960001, 120, n_waves=2, align=3)
    assert waves == [(960001, 60), (960061, 60)]
    assert fleet.plan_sequential_seed_waves(960001, 120, n_waves=1, align=3) == [(960001, 120)]

    rc = fleet.main([
        "--checkpoint", str(ckpt),
        "--champion", str(champ),
        "--out-dir", str(tmp_path / "dry"),
        "--difficulties", "emperor",
        "--seed-start", "960001",
        "--n-seeds", "60",
        "--sequential-futility",
        "--min-futility-pairs", "180",
        "--n-hypotheses", "4",
        "--dry-run",
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["sequential_futility"] is True
    assert out["min_futility_pairs"] == 180
    assert out["n_hypotheses"] == 4
