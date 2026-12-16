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


@pytest.mark.parametrize("k,gains,expected", [
    (1, 6, "PROMOTE"), (2, 6, "NO-PROMOTE"), (2, 7, "PROMOTE"),
])
def test_fleet_final_mcnemar_controls_family_error(tmp_path: Path, k: int, gains: int, expected: str) -> None:
    """Six unanimous gains have exact p=.03125, seven have p=.015625."""
    maps = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")
    rows = [
        _make_eval_row(arm, 1500001 + i, maps[i % 3], arm == "challenger" and i < gains)
        for i in range(108) for arm in ("champion", "challenger")
    ]
    shard = tmp_path / "shard.jsonl"
    shard.write_text("".join(json.dumps(row) + "\n" for row in rows))
    args = argparse.Namespace(mode="sealed", tag="family", gate_metric="official_win",
                              target_difficulty="emperor", n_hypotheses=k, checkpoint="test.cvfc")
    result = fleet.merge_and_summarize(
        [shard], out_dir=tmp_path, args=args, wall_s=1, fleet_used=[], engine_env={},
        experiment_ledger_path=tmp_path / "ledger.jsonl", registry_db_path=tmp_path / "reg.db",
    )
    gate = result["promotion_gate"]
    assert gate["mcnemar_p"] == 2 ** (1 - gains)
    assert gate["paired_ci"]["ci_lo"] > 0
    assert gate["verdict"] == expected
    assert gate["checks"]["max_mcnemar_p"] == pytest.approx(.05 / k)
    assert gate["checks"]["mcnemar_p_met"] == (expected == "PROMOTE")
    assert json.loads((tmp_path / "eval_summary.json").read_text())["promotion_gate"] == gate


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


def test_validate_engine_env_contract_accepts_valid_and_rejects_silent_noops() -> None:
    """Fail-closed C++ env-contract guardrail catches hallucinated PLAN_BIAS, bad ENSEMBLE_MODE,
    clamped MACRO_EPS, uncompiled WAR_PORTFOLIO, and inverted plan turn windows."""
    assert fleet.VALID_CIV5_FC_PLAN_BIAS_MODES == (
        "none",
        "buy_defender",
        "reposition_units",
        "buy_and_reposition",
    )
    assert fleet.VALID_CIV5_FC_ENSEMBLE_MODES == (
        "prob", "logit", "war_switch", "war_switch_tact", "critic_router", "critic_router_tact",
    )
    for mode in ("critic_router", "critic_router_tact"):
        with pytest.raises(ValueError, match="CIV5_FC_CRITIC_ENCODER"):
            fleet.validate_engine_env_contract({"CIV5_FC_ENSEMBLE_MODE": mode})

    # Valid combinations pass cleanly (case-insensitive PLAN_BIAS, unbounded negative turns, boundary eps)
    for bias in ("", "none", "buy_defender", "reposition_units", "buy_and_reposition", "BUY_DEFENDER"):
        res = fleet.validate_engine_env_contract({
            "CIV5_FC_PLAN_BIAS": bias,
            "CIV5_FC_ENSEMBLE_MODE": "logit",
            "CIV5_FC_MACRO_EPS": "0.25",
            "CIV5_FC_PATH2_WAR_PORTFOLIO": "off",
            "CIV5_FC_PLAN_START_TURN": "0",
            "CIV5_FC_PLAN_END_TURN": "120",
        })
        assert res["CIV5_FC_ENSEMBLE_MODE"] == "logit"
        assert res["CIV5_FC_MACRO_EPS"] == "0.25"

    # Unbounded negative plan window endpoints and equal endpoints are valid
    fleet.validate_engine_env_contract({"CIV5_FC_PLAN_START_TURN": "100", "CIV5_FC_PLAN_END_TURN": "-1"})
    fleet.validate_engine_env_contract({"CIV5_FC_PLAN_START_TURN": "-1", "CIV5_FC_PLAN_END_TURN": "50"})
    fleet.validate_engine_env_contract({"CIV5_FC_PLAN_START_TURN": "50", "CIV5_FC_PLAN_END_TURN": "50"})
    for off_val in ("", "off", "OFF", "0", "false", "False"):
        fleet.validate_engine_env_contract({"CIV5_FC_PATH2_WAR_PORTFOLIO": off_val})
    for eps_ok in ("0", "0.0", "0.12", "0.25", 0.0, 0.25):
        fleet.validate_engine_env_contract({"CIV5_FC_MACRO_EPS": eps_ok})

    # (a) Hallucinated arb1088/pred_0185 PLAN_BIAS strings MUST fail closed
    for bad_bias in ("macro_balanced_defense", "macro_expand_nc", "macro_defense_solvency", "aggressive"):
        with pytest.raises(ValueError, match="CIV5_FC_PLAN_BIAS"):
            fleet.validate_engine_env_contract({"CIV5_FC_PLAN_BIAS": bad_bias})

    # (b) Invalid CIV5_FC_ENSEMBLE_MODE MUST fail closed
    for bad_ens in ("softmax", "mean", "weighted", "Logit"):
        with pytest.raises(ValueError, match="CIV5_FC_ENSEMBLE_MODE"):
            fleet.validate_engine_env_contract({"CIV5_FC_ENSEMBLE_MODE": bad_ens})

    # (c) Out-of-range or non-finite CIV5_FC_MACRO_EPS MUST fail closed
    for bad_eps in ("-0.01", "0.2501", "0.5", "nan", "inf", "abc"):
        with pytest.raises(ValueError, match="CIV5_FC_MACRO_EPS"):
            fleet.validate_engine_env_contract({"CIV5_FC_MACRO_EPS": bad_eps})

    # (d) Enabled CIV5_FC_PATH2_WAR_PORTFOLIO MUST fail closed (not compiled in v17-tactsearch-avx2)
    for bad_wp in ("1", "on", "true", "v1", "war"):
        with pytest.raises(ValueError, match="CIV5_FC_PATH2_WAR_PORTFOLIO"):
            fleet.validate_engine_env_contract({"CIV5_FC_PATH2_WAR_PORTFOLIO": bad_wp})

    # (e) Inverted non-negative plan turn window MUST fail closed
    with pytest.raises(ValueError, match="CIV5_FC_PLAN_START_TURN"):
        fleet.validate_engine_env_contract({"CIV5_FC_PLAN_START_TURN": "120", "CIV5_FC_PLAN_END_TURN": "60"})
    with pytest.raises(ValueError, match="CIV5_FC_PLAN_START_TURN"):
        fleet.validate_engine_env_contract({"CIV5_FC_PLAN_START_TURN": "not_an_int"})


def test_engine_env_contract_enforced_in_canonical_assert_build_and_cli_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Guardrail fires inside assert_canonical_v26_engine_env, build_canonical_v26_engine_env,
    and fc_eval_fleet.main() BEFORE any VM claims or boots."""
    # Canonical build accepts valid override
    good_env = fleet.build_canonical_v26_engine_env(
        {"PATH": "/usr/bin"},
        overrides={"CIV5_FC_PLAN_BIAS": "buy_and_reposition", "CIV5_FC_ENSEMBLE_MODE": "prob"},
    )
    fwd = fleet.assert_canonical_v26_engine_env(good_env)
    assert fwd["CIV5_FC_PLAN_BIAS"] == "buy_and_reposition"

    # Canonical build rejects hallucinated override
    with pytest.raises(ValueError, match="CIV5_FC_PLAN_BIAS"):
        fleet.build_canonical_v26_engine_env(
            {"PATH": "/usr/bin"},
            overrides={"CIV5_FC_PLAN_BIAS": "macro_balanced_defense"},
        )

    # assert_canonical_v26_engine_env rejects bad PLAN_BIAS, bad MACRO_EPS, and enabled WAR_PORTFOLIO
    bad_canon_bias = dict(good_env, CIV5_FC_PLAN_BIAS="macro_expand_nc")
    with pytest.raises(ValueError, match="CIV5_FC_PLAN_BIAS"):
        fleet.assert_canonical_v26_engine_env(bad_canon_bias)

    bad_canon_eps = dict(good_env, CIV5_FC_MACRO_EPS="0.40")
    with pytest.raises(ValueError, match="CIV5_FC_MACRO_EPS"):
        fleet.assert_canonical_v26_engine_env(bad_canon_eps)

    bad_canon_wp = dict(good_env, CIV5_FC_PATH2_WAR_PORTFOLIO="1")
    with pytest.raises(ValueError, match="CIV5_FC_PATH2_WAR_PORTFOLIO"):
        fleet.assert_canonical_v26_engine_env(bad_canon_wp)

    # CLI main() fails closed BEFORE --dry-run or VM boot when env carries hallucinated PLAN_BIAS
    ckpt = tmp_path / "cand.cvfc"
    ckpt.write_bytes(b"cand")
    monkeypatch.setenv("CIV5_FC_PLAN_BIAS", "macro_defense_solvency")
    with pytest.raises(ValueError, match="CIV5_FC_PLAN_BIAS"):
        fleet.main([
            "--checkpoint", str(ckpt),
            "--out-dir", str(tmp_path / "dry_bad"),
            "--difficulties", "emperor",
            "--seed-start", "960001",
            "--n-seeds", "6",
            "--dry-run",
        ])


def test_bug256_macro_eps_forwarding_and_requires_positive_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bug #256 guard: CIV5_FC_MACRO_EPS must be forwarded 1-to-1 to fc_eval.py AND
    fail closed when > 0 with non-positive --temp / CIV5_FC_TEMP (C++ silent no-op)."""
    assert "CIV5_FC_MACRO_EPS" in fleet.FORWARDED_ENGINE_ENV_KEYS
    fc_eval_src = (Path(__file__).resolve().parents[1] / "scripts" / "fc_eval.py").read_text(encoding="utf-8")
    assert '"CIV5_FC_MACRO_EPS"' in fc_eval_src

    # Forwarded when set alongside positive temp, stripped cleanly by build_canonical_v26_engine_env
    env = fleet.build_canonical_v26_engine_env(
        {"PATH": "/usr/bin", "CIV5_FC_MACRO_EPS": "0.15"},
    )
    assert "CIV5_FC_MACRO_EPS" not in env
    env_active = fleet.build_canonical_v26_engine_env(
        {"PATH": "/usr/bin"},
        overrides={"CIV5_FC_PLAN_SUB_MASK": "4096", "CIV5_FC_MACRO_EPS": "0.15", "CIV5_FC_TEMP": "0.05"},
    )
    fwd = fleet.collect_forwarded_engine_env(env_active, validate=True)
    assert fwd["CIV5_FC_MACRO_EPS"] == "0.15"
    assert fwd["CIV5_FC_PLAN_SUB_MASK"] == "4096"

    # Rejects MACRO_EPS > 0 when temp <= 0 (explicit arg or CIV5_FC_TEMP=0)
    with pytest.raises(ValueError, match="Bug #256"):
        fleet.validate_engine_env_contract({"CIV5_FC_MACRO_EPS": "0.15"}, temp=0.0)
    with pytest.raises(ValueError, match="Bug #256"):
        fleet.validate_engine_env_contract({"CIV5_FC_MACRO_EPS": "0.15", "CIV5_FC_TEMP": "0.0"})
    # Allows MACRO_EPS=0 with temp=0 and MACRO_EPS>0 with temp>0
    fleet.validate_engine_env_contract({"CIV5_FC_MACRO_EPS": "0.0"}, temp=0.0)
    fleet.validate_engine_env_contract({"CIV5_FC_MACRO_EPS": "0.15"}, temp=0.05)

    # CLI main() rejects CIV5_FC_MACRO_EPS > 0 when --temp defaults to 0.0
    ckpt = tmp_path / "cand.cvfc"
    ckpt.write_bytes(b"cand")
    monkeypatch.setenv("CIV5_FC_MACRO_EPS", "0.15")
    with pytest.raises(ValueError, match="Bug #256"):
        fleet.main([
            "--checkpoint", str(ckpt),
            "--out-dir", str(tmp_path / "dry_eps_notemp"),
            "--difficulties", "emperor",
            "--seed-start", "960001",
            "--n-seeds", "6",
            "--dry-run",
        ])


def _mp_record_spot_worker(path_str: str, vm_name: str, count: int) -> None:
    for i in range(count):
        fleet.record_spot_event(Path(path_str), vm_name, bool(i % 2 == 0), window=200)


def test_bug336_sibling_recovery_unique_vms_and_seed_validation(tmp_path: Path, monkeypatch) -> None:
    """Bug #336: sibling recovery must not duplicate VMs across stages, remote_out must be shard-isolated, and seed ranges validated."""
    import subprocess

    v = [
        {"name": "vm-a", "zone": "z1", "vcpus": 96, "remote_root": "/tmp/rr_a"},
        {"name": "vm-b", "zone": "z1", "vcpus": 96, "remote_root": "/tmp/rr_b"},
    ]
    ready_vms = list(v)

    def _on_acquired(dispatch_vms):
        def _cb(shard_idx, replacement, reused_sibling):
            retired_name = str(dispatch_vms[shard_idx].get("name") or "")
            if reused_sibling:
                ready_vms[:] = [m for m in ready_vms if str(m.get("name") or "") != retired_name]
            else:
                for idx, m in enumerate(ready_vms):
                    if str(m.get("name") or "") == retired_name:
                        ready_vms[idx] = replacement
                        break
        return _cb

    def _run_stage1(vm, shard_idx, s0, cnt):
        if vm["name"] == "vm-a":
            raise subprocess.CalledProcessError(255, "ssh")
        return tmp_path / f"s1_{shard_idx}.jsonl"

    dispatch1 = fleet._dedupe_healthy_vms(ready_vms)
    fleet._dispatch_shards_with_preempt_retry(
        [(100, 3), (103, 3)],
        dispatch1,
        run_shard_fn=_run_stage1,
        retire_vm_fn=lambda m: None,
        acquire_backfill_fn=lambda: None,
        on_backfill_acquired=_on_acquired(dispatch1),
    )
    assert [m["name"] for m in ready_vms] == ["vm-b"]

    stage2_vms = fleet._dedupe_healthy_vms(ready_vms)
    assert len(stage2_vms) == 1 and stage2_vms[0]["name"] == "vm-b"
    stage2_chunks = fleet.partition_seeds_weighted(100, 6, [m["vcpus"] for m in stage2_vms], align=3)
    assert stage2_chunks == [(100, 6)]

    # Verify shard-isolated remote_out in _run_shard
    seen_scp_srcs: list[str] = []

    def _fake_subproc(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def _fake_scp(ip, remote_src, local_dst, timeout=0.0):
        seen_scp_srcs.append(remote_src)
        Path(local_dst).write_text("\n".join(
            json.dumps(dict(seed=seed, map=mp, difficulty="emperor", seat=0, arm="challenger"))
            for seed, mp in enumerate(("Pangaea", "Continents", "Archipelago"), 100)
        ), encoding="utf-8")

    monkeypatch.setattr(fleet.subprocess, "run", _fake_subproc)
    monkeypatch.setattr(fleet, "_scp_from", _fake_scp)
    args = argparse.Namespace(
        mode="eval",
        binary="bin",
        db_path="/tmp/db",
        lua_root="/tmp/lua",
        tag="t",
        difficulties="emperor",
        maps="Pangaea,Continents,Archipelago",
        seed_start=100,
        n_seeds=6,
        turns=330,
        temp=0.0,
        feat_schema=2,
        workers_per_vm=48,
        physical_cores=True,
        game_timeout=0,
        mirror_seats=False,
        fast=True,
        no_record_fct1=True,
        sealed=False,
        dev_ladder=False,
    )
    vm = {"name": "vm-b", "zone": "z1", "ip": "1.2.3.4", "vcpus": 96, "remote_root": "/tmp/rr"}
    fleet._run_shard(
        vm, shard_idx=0, seed_start=100, n_seeds=3, args=args,
        checkpoint_name="c.cvfc", champion_name=None, out_dir=tmp_path, stage_label="stage2",
    )
    fleet._run_shard(
        vm, shard_idx=1, seed_start=100, n_seeds=3, args=args,
        checkpoint_name="c.cvfc", champion_name=None, out_dir=tmp_path, stage_label="stage2",
    )
    assert "/tmp/rr/out_stage2_s0/eval_games.jsonl" in seen_scp_srcs
    assert "/tmp/rr/out_stage2_s1/eval_games.jsonl" in seen_scp_srcs
    assert len(set(seen_scp_srcs)) == 2

    # Verify out-of-range seed validation rejects contaminated shard downloads
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text(json.dumps(dict(seed=999, map="Pangaea", difficulty="emperor",
                                         seat=0, arm="challenger")), encoding="utf-8")
    with pytest.raises(fleet.ShardExecutionError):
        fleet._validate_shard_jsonl_seeds(
            bad_jsonl, seed_start=100, n_seeds=3, shard_idx=0, vm_name="vm-b",
            global_seed_start=100, maps=["Pangaea"], difficulties=["emperor"],
            paired=False, mirror_seats=False, fishtest=False, skip_h2h=False,
        )


def test_bug337_record_spot_event_multiprocess_no_lost_updates(tmp_path: Path) -> None:
    """Bug #337: concurrent processes calling record_spot_event must retain 100% of events via flock."""
    import multiprocessing as mp

    spot_path = tmp_path / "spot_health.json"
    ctx = mp.get_context("fork")
    procs = [
        ctx.Process(target=_mp_record_spot_worker, args=(str(spot_path), f"vm_{i}", 30))
        for i in range(4)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0
    data = fleet.load_spot_health(spot_path)
    for i in range(4):
        assert data[f"vm_{i}"]["total"] == 30
        assert data[f"vm_{i}"]["ok"] == 15
        assert data[f"vm_{i}"]["fail"] == 15


def test_bug338_renew_vm_claims_fallback_uses_claims_lock(tmp_path: Path, monkeypatch) -> None:
    """Bug #338: renew_vm_claims fallback path acquires .claims.lock and never overwrites another live owner."""
    import os

    claims_dir = tmp_path / "claims"
    claims_dir.mkdir()
    assert fleet.fc_lab_coord.claim_resource(claims_dir, "vm-x", owner="owner_b", ttl_sec=600, pid=os.getpid())

    lock_calls: list[Path] = []
    orig_flock = fleet.fc_lab_coord._flock_path

    def _wrapped_flock(p):
        lock_calls.append(Path(p))
        return orig_flock(p)

    monkeypatch.delattr(fleet.fc_lab_coord, "renew_claim", raising=False)
    monkeypatch.setattr(fleet.fc_lab_coord, "_flock_path", _wrapped_flock)

    renewed = fleet.renew_vm_claims([("vm-x", "z")], claims_dir=claims_dir, owner="owner_a", ttl_sec=600)
    assert renewed == []
    assert any(p.name == ".claims.lock" for p in lock_calls)
    claim_data = json.loads((claims_dir / "vm-x.json").read_text(encoding="utf-8"))
    assert claim_data["owner"] == "owner_b"



@pytest.mark.parametrize("digest", [
    "7572583055a31b8f3557cef4e84a4a9c8351876cf6cf2fb101af0e0173e90049",
    "cbad3204d7184a8fde60f42c179ad732fb853e59a21069ad87a5963b595a8bc2",
    "4c8f5892f0d261653e2a598cfeb5889bd3f43d8c7b889ab2b554689b7b6f80f9",
    "d1b8160da1bcc70993476eda18fafb61ed4e18bd25f1b6608df1cd87089317b1",
    "15134fcfdf5178f13fa4ef0a46d640d920104c83a7b17cb20c29e8d68ea568f5",
    "a51ffde0183bd4cf8b8c706fcc6946daccac15eb48459a90da9b07427e5ed040",
    "5e6b6bad1e4c2a44ccecf3a028e23870454ca5d52f7e9e4780245bfe0232f9e8",
    "f05de66011f503114197289ef03b1a191637cd7ca5d4d35a012e88d3e1d7331c",
    "fe4fde6142d13122af108f1d7d355756481c1ec5e8c5c90f5c0de8d4fbf1339a",
    "8dc3eed2f7093b2baac5322213db952b927102131fd8bc5fd7063d769b04cf40",
    "97d771ed621af314b6f1c8808b697d11cfd2579b365c5eab7cfdd6e4cbe2a954",
])
def test_quarantined_engine_rejected_before_claims(tmp_path, monkeypatch, digest):
    binary = tmp_path / "renamed-build"
    binary.write_bytes(b"test")
    monkeypatch.setattr(fleet.fc_eval, "sha256_file", lambda path: digest)
    with pytest.raises(ValueError, match="FoW quarantine"):
        fleet.main(["--binary", str(binary), "--checkpoint", "test.cvfc", "--out-dir", str(tmp_path)])


@pytest.mark.parametrize("treatment", [
    {"CIV5_FC_VARLEN_WORLD": "0"}, {}, None,
])
def test_promotion_rejects_unmatched_engine_settings(treatment) -> None:
    control = {"CIV5_FC_VARLEN_WORLD": "1"}
    a = [dict(_make_eval_row("challenger", i, "Pangaea", i < 12), engine_env=control)
         for i in range(108)]
    b = [dict(_make_eval_row("champion", i, "Pangaea", False), engine_env=control)
         for i in range(108)]
    assert fleet.fc_eval.evaluate_promotion_gate(a, b)["verdict"] == "PROMOTE"
    a[-1]["engine_env"] = treatment
    assert fleet.fc_eval.evaluate_promotion_gate(a, b)["verdict"] == "NO-PROMOTE"


def test_declared_policy_treatment_still_checks_shared_settings() -> None:
    control = {"CIV5_FC_VARLEN_WORLD": "1"}
    a = [dict(_make_eval_row("challenger", i, "Pangaea", i < 12),
              engine_env=dict(control, CIV5_FC_ENSEMBLE_SHA256="weights")) for i in range(108)]
    b = [dict(_make_eval_row("champion", i, "Pangaea", False), engine_env=control)
         for i in range(108)]
    def verdict():
        return fleet.fc_eval.evaluate_promotion_gate(
            a, b, treatment_env_keys=("CIV5_FC_ENSEMBLE_SHA256",)
        )["verdict"]

    assert verdict() == "PROMOTE"
    a[-1]["engine_env"]["CIV5_FC_VARLEN_WORLD"] = "0"
    assert verdict() == "NO-PROMOTE"
