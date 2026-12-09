#!/usr/bin/env python3
"""Unit tests for Engineer C deliverables:
  1. fc_eval.py (seed-clustered bootstrap, statistical Stage-1 futility, Two-Tier DEV_ANCHOR,
     active-signal Prince+King, King_Pangaea, space_conversion, NT/T200, loss classifier fix)
  2. fc_taste.py & fc_lab_coord.py (<=8 canonical families, empirical <=0.10 prior,
     paradigm_family scorecard table, idempotent +17 gap backfill)
  3. fc_lab_ledger.py & fc_controller_harness.py (Point-8 KPIs, causal_cf, ISO-8601 UTC &
     non-null confirmed_improvement, deleted GPU_DUTY_LOW & UNDERUTILIZATION, new Point-8
     triggers, kl/family backfill fix, auto-dashboard, Investigator/Referee schedules & P0 blocker)
  4. fc_civ_investigator.py (10-domain rotation, loss reconstruction, 3-role adversarial council,
     living blind-spot ledger)
  5. fc_referee_audit.py (Vanilla BNW rules-parity, statistical integrity, sealed seeds,
     and all 4 zero-PyTorch Training/Tensor/Tactical P0 invariant detectors)
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fc_civ_investigator as inv
import fc_controller_harness as h
import fc_eval
import fc_lab_coord as coord
import fc_lab_ledger as ledger_mod
import fc_referee_audit as ref
import fc_taste as taste


def _game(
    *,
    arm: str = "challenger",
    difficulty: str = "prince",
    seed: int = 800001,
    seat: int = 0,
    map_name: str = "Pangaea.lua",
    official_win: bool = False,
    non_time_win: bool = False,
    end_turn: int = 330,
    cap_lost: bool = False,
    bankrupt_turns: int = 5,
    apollo_done_turn: Any = None,
    ss_launched: bool = False,
    victory_type: str = "TIME",
    rival_win: bool = False,
    snapshots: Any = None,
    cp_leak: int = 0,
    seat_dows: int = 0,
) -> Dict[str, Any]:
    return {
        "arm": arm,
        "rc": 0,
        "cp_leak": cp_leak,
        "difficulty": difficulty,
        "seed": seed,
        "seat": seat,
        "map": map_name,
        "official_win": official_win,
        "non_time_win": non_time_win,
        "time_win": bool(official_win and not non_time_win),
        "end_turn": end_turn,
        "cap_lost": cap_lost,
        "bankrupt_turns": bankrupt_turns,
        "min_gpt": -25.0 if bankrupt_turns >= 25 else 2.0,
        "apollo_done_turn": apollo_done_turn,
        "ss_launched": ss_launched,
        "ss_parts_added": 6 if ss_launched else (2 if apollo_done_turn else 0),
        "victory_type": victory_type,
        "rival_win": rival_win,
        "snapshots": snapshots or {"t50": {"alive": True, "happiness": 4}, "t200": {"alive": not cap_lost}, "terminal": {"alive": not cap_lost, "cities": 0 if cap_lost else 4}},
        "seat_dows": seat_dows,
        "zero_wonder_vts_rank": 1 if official_win else 3,
        "score_rank": 1 if official_win else 3,
        "official_ended": True,
        "summary_valid": True,
    }


# ---------------------------------------------------------------------------
# 1. fc_eval.py Tests
# ---------------------------------------------------------------------------
def test_pair_outcomes_clusters_by_map_seed_not_diff_seed_seat() -> None:
    champ: List[Dict[str, Any]] = []
    cand: List[Dict[str, Any]] = []
    diffs = ("prince", "king", "emperor", "deity")
    for s in range(910001, 910037):  # 36 map seeds
        for d in diffs:  # 4 diffs -> 144 paired games
            h_win = (d == "prince" and s < 910015)
            c_win = (d == "prince" and s < 910025) or (d == "king" and s < 910006)
            champ.append(_game(arm="champion", difficulty=d, seed=s, official_win=h_win, non_time_win=h_win))
            cand.append(_game(arm="challenger", difficulty=d, seed=s, official_win=c_win, non_time_win=c_win))

    grouped = fc_eval._pair_outcomes_by_seed(cand, "official_win")
    assert len(grouped) == 36
    assert all(len(v) == 4 for v in grouped.values())

    gate = fc_eval.evaluate_promotion_gate(cand, champ, gate_metric="official_win", n_boot=500)
    assert gate["paired_ci"]["n_seeds"] == 36
    assert gate["paired_ci"]["n_pairs"] == 144
    assert gate["checks"]["net_additional_wins"] == 15
    assert gate["verdict"] == "PROMOTE"
    assert gate["two_tier_verdict"] == "PROMOTE"


def test_stage1_futility_statistical_threshold_no_false_kill_on_minus_2() -> None:
    # N=36 Prince games: -2 net (n01=3, n10=5 -> -5.56pp, p_worse=0.363) MUST NOT trigger futility!
    rows_minus2: List[Dict[str, Any]] = []
    for i in range(36):
        s = 920001 + i
        h_win = i < 15  # 15/36
        # Challenger flips 3 losses to wins (15,16,17) and 5 wins to losses (0..4) -> net -2
        c_win = (5 <= i < 18)
        rows_minus2.append(_game(arm="champion", difficulty="prince", seed=s, official_win=h_win))
        rows_minus2.append(_game(arm="challenger", difficulty="prince", seed=s, official_win=c_win))

    res_m2 = fc_eval.evaluate_stage1_futility(rows_minus2)
    assert res_m2["early_stop"] is False
    assert res_m2["checks"]["fair_prince_drop_triggered"] is False
    assert res_m2["checks"]["prince_net"] == -2
    assert res_m2["checks"]["fair_mcnemar_p_worse"] > 0.05

    # Genuine statistical futility: -5 net (n01=0, n10=5 -> -13.89pp, p_worse=0.03125 < 0.05) MUST stop!
    rows_minus5: List[Dict[str, Any]] = []
    for i in range(36):
        s = 920001 + i
        h_win = i < 15
        c_win = i < 10  # net -5 (n01=0, n10=5)
        rows_minus5.append(_game(arm="champion", difficulty="prince", seed=s, official_win=h_win))
        rows_minus5.append(_game(arm="challenger", difficulty="prince", seed=s, official_win=c_win))

    res_m5 = fc_eval.evaluate_stage1_futility(rows_minus5)
    assert res_m5["early_stop"] is True
    assert res_m5["checks"]["fair_prince_drop_triggered"] is True
    assert res_m5["checks"]["prince_net"] == -5
    assert res_m5["checks"]["fair_mcnemar_p_worse"] < 0.05
    assert any(r.startswith("FAIR_PRINCE_DROP") for r in res_m5["reasons"])


def test_two_tier_dev_anchor_verdict_and_richer_civ5_telemetry() -> None:
    champ: List[Dict[str, Any]] = []
    cand: List[Dict[str, Any]] = []
    maps = ("Pangaea.lua", "Continents.lua", "Archipelago.lua")
    for i in range(18):
        s = 930001 + i
        mp = maps[i % 3]
        # Prince: champion 8/18, challenger 10/18 (+2 net, noisy CI so NOT full PROMOTE, but DEV_ANCHOR!)
        champ.append(_game(arm="champion", difficulty="prince", seed=s, map_name=mp, official_win=(i < 8), non_time_win=(i < 2), apollo_done_turn=240 if i < 4 else None, ss_launched=(i == 0), victory_type="SPACE" if i == 0 else "TIME"))
        cand.append(_game(arm="challenger", difficulty="prince", seed=s, map_name=mp, official_win=(2 <= i < 12), non_time_win=(2 <= i < 5), apollo_done_turn=235 if i < 6 else None, ss_launched=(2 <= i < 5), victory_type="SPACE" if (2 <= i < 5) else "TIME"))
        # King: champion 0/18 (loses cap on Pangaea), challenger 1/18 (survives Pangaea!)
        champ.append(_game(arm="champion", difficulty="king", seed=s, map_name=mp, official_win=False, cap_lost=(mp == "Pangaea.lua"), end_turn=140 if mp == "Pangaea.lua" else 330))
        cand.append(_game(arm="challenger", difficulty="king", seed=s, map_name=mp, official_win=(i == 0), non_time_win=(i == 0), cap_lost=False, end_turn=330, victory_type="SPACE" if i == 0 else "TIME", ss_launched=(i == 0), apollo_done_turn=250 if i == 0 else None))

    gate = fc_eval.evaluate_promotion_gate(cand, champ, gate_metric="official_win", n_boot=500)
    assert gate["verdict"] == "NO-PROMOTE"  # Strict official champion bar NOT met (CI crosses 0)
    assert gate["two_tier_verdict"] == "DEV_ANCHOR"
    assert gate["dev_anchor"] is True
    assert gate["active_signal_prince_king"]["net_wins"] == 3

    slices = fc_eval.summarize_active_signal_and_slices(cand)
    kp = slices["king_pangaea"]
    assert kp["n"] == 6
    assert kp["cap_survival_pct"] == 100.0
    assert kp["wins"] == 1
    assert kp["non_time_wins"] == 1

    # Space conversion = 4 space wins / 7 apollos built
    assert slices["all_diffs"]["space_wins"] == 4
    assert slices["all_diffs"]["apollo_built"] == 7
    assert slices["all_diffs"]["space_conversion"] == pytest.approx(4 / 7, abs=1e-3)
    assert slices["all_diffs"]["non_time_per_t200_survivor"] == pytest.approx(4 / 36, abs=1e-3)


def test_classify_loss_cause_priority_and_early_unhappiness_trap() -> None:
    # space_stall MUST NOT be overridden by bankrupt_turns >= 25
    row_space_bkr = _game(official_win=False, bankrupt_turns=45, apollo_done_turn=240, ss_launched=False)
    assert fc_eval.classify_loss_cause(row_space_bkr) == "space_stall"

    # rival_victory MUST NOT be overridden by bankrupt_turns >= 25
    row_rival_bkr = _game(official_win=False, bankrupt_turns=50, rival_win=True, victory_type="SPACE")
    assert fc_eval.classify_loss_cause(row_rival_bkr) == "rival_victory"

    # early_unhappiness_trap when t50 happiness < 0 precedes early collapse (<= T150)
    row_unhap = _game(
        official_win=False,
        cap_lost=True,
        end_turn=110,
        snapshots={"t50": {"alive": True, "happiness": -5}, "t150": {"alive": False}, "terminal": {"alive": False, "cities": 0}},
    )
    assert fc_eval.classify_loss_cause(row_unhap) == "early_unhappiness_trap"

    # healthy T50 happiness + early cap fall -> early_cap_fall
    row_early = _game(
        official_win=False,
        cap_lost=True,
        end_turn=110,
        snapshots={"t50": {"alive": True, "happiness": 4}, "t150": {"alive": False}, "terminal": {"alive": False, "cities": 0}},
    )
    assert fc_eval.classify_loss_cause(row_early) == "early_cap_fall"


# ---------------------------------------------------------------------------
# 2. fc_taste.py & fc_lab_coord.py Tests
# ---------------------------------------------------------------------------
def test_canonical_8_coarse_families_and_empirical_prior_and_backfill(tmp_path: Path) -> None:
    assert len(taste.CANONICAL_PARADIGM_FAMILIES) == 8
    assert set(taste.CANONICAL_PARADIGM_FAMILIES) == {
        "online_moving_prev",
        "online_dual_anchor",
        "offline_smdp_vgs",
        "reward_shaping",
        "model_merge",
        "engine_tactical_fix",
        "architecture_rep",
        "curriculum_bank",
    }

    assert taste.normalize_paradigm_family("offline_1step_frozen_ref") == "offline_smdp_vgs"
    assert taste.normalize_paradigm_family("weight_merge_soup") == "model_merge"
    assert taste.normalize_paradigm_family("armD_v25_envfix") == "engine_tactical_fix"
    assert taste.normalize_paradigm_family("", mechanism_tag="s19_dual_anchor_online_ppo", anchor_mode="dual_anchor") == "online_dual_anchor"
    assert taste.normalize_paradigm_family("", mechanism_tag="s21_online_rl_ties70", anchor_mode="moving_prev") == "online_moving_prev"
    assert taste.normalize_paradigm_family("", mechanism_tag="s18_safespace_landexp") == "curriculum_bank"
    assert taste.normalize_paradigm_family("", mechanism_tag="solvency_reward_shaping") == "reward_shaping"
    assert taste.normalize_paradigm_family("", mechanism_tag="pilot_32plan_hl_gauss") == "architecture_rep"

    # Empirical prior <= 0.10 when passes == 0
    assert taste.default_pred_p_pass_prior(n_outcomes=0, n_passes=0) <= 0.10
    assert taste.default_pred_p_pass_prior(n_outcomes=27, n_passes=0) <= 0.10

    ledger = tmp_path / "lab_velocity_ledger.jsonl"
    outcomes = tmp_path / "taste_outcomes.jsonl"
    scorecard = tmp_path / "taste_scorecard.md"
    queue = tmp_path / "candidates.jsonl"

    # 3 virgin gates in ledger, 0 in taste_outcomes -> gap = +3
    ledger.write_text(
        "\n".join([
            json.dumps({"record_type": "virgin_gate", "wave_id": "virgin_w1_910101", "candidate": "m1_ties70", "panel_id": "virgin_910101_910136", "confirmed_improvement": False, "wall_minutes": 10.0}),
            json.dumps({"record_type": "virgin_gate", "wave_id": "virgin_w2_910201", "candidate": "s15_armD_v25_envfix", "panel_id": "virgin_910201_910236", "confirmed_improvement": False, "wall_minutes": 12.0}),
            json.dumps({"record_type": "virgin_gate", "wave_id": "virgin_w3_910301", "candidate": "s16_vgs_smdp_sub12lock", "panel_id": "virgin_910301_910336", "confirmed_improvement": False, "wall_minutes": 11.0}),
        ]) + "\n",
        encoding="utf-8",
    )
    bf = taste.backfill_missing_virgin_outcomes(ledger, outcomes, queue_path=queue, scorecard_md_path=scorecard)
    assert bf["before_gap"] == 3
    assert bf["after_gap"] == 0
    assert bf["backfilled_count"] == 3

    # Idempotent re-run adds 0
    bf2 = taste.backfill_missing_virgin_outcomes(ledger, outcomes, queue_path=queue, scorecard_md_path=scorecard)
    assert bf2["backfilled_count"] == 0
    assert bf2["after_gap"] == 0

    # Scorecard renders Paradigm Families table & all families belong to canonical 8
    sc_txt = scorecard.read_text(encoding="utf-8")
    assert "## Paradigm Families (Canonical <=8 Enum)" in sc_txt
    assert "`model_merge`" in sc_txt
    assert "`engine_tactical_fix`" in sc_txt
    assert "`offline_smdp_vgs`" in sc_txt

    # enqueue_candidate defaults pred_p_pass to empirical prior <= 0.10 & normalizes family
    rec = coord.enqueue_candidate(
        queue,
        candidate_id="s21_online_movingprev",
        checkpoint_path="/tmp/c.cvfc",
        engine_sha256="abc",
        baseline_id="armD",
        mechanism_tag="online_moving_anchor_v25",
        anchor_mode="moving_prev",
    )
    assert rec["paradigm_family"] == "online_moving_prev"
    assert rec["pred_p_pass"] <= 0.10


# ---------------------------------------------------------------------------
# 3. fc_lab_ledger.py & fc_controller_harness.py Point-8 Tests
# ---------------------------------------------------------------------------
def test_lab_ledger_causal_cf_iso8601_nonnull_and_point8_dashboard(tmp_path: Path) -> None:
    lpath = tmp_path / "lab_velocity_ledger.jsonl"
    dpath = tmp_path / "lab_velocity_dashboard.md"

    # Bad ISO-8601 timestamp rejected
    with pytest.raises(ledger_mod.LedgerValidationError, match="ISO-8601"):
        ledger_mod.create_wave_record(
            wave_id="w_bad_ts",
            candidate="c1",
            parent_champion="armD",
            wall_minutes=10.0,
            compute_usd=0.5,
            confirmed_improvement=False,
            timestamp_utc="2026/12/08 12:00:00",
        )

    # Null confirmed_improvement rejected
    with pytest.raises(ledger_mod.LedgerValidationError, match="non-null bool"):
        ledger_mod.create_wave_record(
            wave_id="w_null_conf",
            candidate="c1",
            parent_champion="armD",
            wall_minutes=10.0,
            compute_usd=0.5,
            confirmed_improvement=None,  # type: ignore[arg-type]
        )

    wrec = ledger_mod.create_wave_record(
        wave_id="w_p8_1",
        candidate="s21_ties70",
        parent_champion="armD",
        wall_minutes=15.0,
        compute_usd=1.25,
        confirmed_improvement=False,
        unassisted_official_wins={"Prince": {"n_games": 36, "official_non_time_wins": 4, "official_time_wins": 12}},
    )
    ledger_mod.append_wave_record(lpath, wrec)
    assert dpath.is_file()  # Auto-rendered!

    cf_rec = ledger_mod.create_causal_cf_record(
        wave_id="cf_space_01",
        candidate="s21_space_cf",
        target_cause="space_stall",
        wall_minutes=8.0,
        compute_usd=0.40,
        n_pairs=36,
        win_flips=4,
        survival_flips=2,
        mcnemar_p=0.031,
        confirmed_improvement=False,
    )
    ledger_mod.append_causal_cf_record(lpath, cf_rec)

    md = dpath.read_text(encoding="utf-8")
    assert "## 1. Point-8 North-Star KPIs" in md
    assert "Confirmed Improvements / GPU-hr" in md
    assert "Confirmed Improvements / $10" in md
    assert "Causal Win & Survival Flips / $" in md
    assert "King Pangaea Survival & Wins" in md
    assert "Victory Conversion (`Space/Apollo`, `NT/T200`)" in md
    assert "Held-Out Value Calibration" in md
    assert "Unseen-Map Generalization Gap" in md
    assert "## 5. Infrastructure & Hygiene (Secondary — Not North-Star)" in md


def test_harness_deletes_busywork_fires_point8_and_referee_p0_blocker(tmp_path: Path) -> None:
    cfg = h.HarnessConfig(
        repo_dir=tmp_path,
        ledger_path=tmp_path / "runs" / "lab_velocity_ledger.jsonl",
        claims_dir=tmp_path / "runs" / "claims",
        queue_path=tmp_path / "runs" / "candidates.jsonl",
        state_path=tmp_path / "runs" / "state.json",
        decisions_path=tmp_path / "runs" / "decisions.jsonl",
    )
    t0 = 1_796_770_000.0
    quiet_state = {"last_fired": {"COUNCIL_BACKSTOP": t0, "COUNCIL_ATTEMPT": t0}, "last_audited_failed_gates": 2}

    # 1. Idle VMs & low GPU duty MUST NOT fire deleted GPU_DUTY_LOW or UNDERUTILIZATION
    snap_idle = h.LabSnapshot(
        now_ts=t0,
        total_virgin_gates=2,
        failed_virgin_gates=2,
        recent_zero_promo_streak=2,
        minutes_since_last_promotion=30.0,
        screens_per_hr=1.0,
        virgin_evals_per_hr=0.5,
        total_spend_usd=3.0,
        running_cpu_vms=["c1", "c2", "c3", "c4"],
        terminated_cpu_vms=[f"v{i}" for i in range(8)],
        unclaimed_idle_vms=[f"v{i}" for i in range(8)],
        active_claims={},
        running_gpu_vms=[],
        queued_candidates=[],
        running_gates=[],
        active_subagents=1,
        active_tasks=0,
        controller_idle_at_prompt=False,
        has_queued_messages=False,
        gpu_duty_pct=0.05,
        l4_duty_pct=0.0,
        active_duty_polls=25,
    )
    trigs_idle = h.evaluate_triggers(snap_idle, quiet_state, cfg)
    kinds_idle = [t["kind"] for t in trigs_idle]
    assert "GPU_DUTY_LOW" not in kinds_idle
    assert "UNDERUTILIZATION" not in kinds_idle

    # 2. Point-8 triggers fire cleanly: SCREEN_OVERFIT_ALARM, VALUE_CALIBRATION_DRIFT, LEARNING_VELOCITY_STALL
    snap_p8 = h.LabSnapshot(
        now_ts=t0,
        total_virgin_gates=4,
        failed_virgin_gates=4,
        recent_zero_promo_streak=4,
        minutes_since_last_promotion=180.0,
        screens_per_hr=2.0,
        virgin_evals_per_hr=1.0,
        total_spend_usd=12.0,
        running_cpu_vms=[],
        terminated_cpu_vms=[],
        unclaimed_idle_vms=[],
        active_claims={},
        running_gpu_vms=[],
        queued_candidates=[],
        running_gates=[],
        active_subagents=4,
        active_tasks=0,
        controller_idle_at_prompt=False,
        has_queued_messages=False,
        screen_virgin_gap_pp=-11.5,
        screen_virgin_gap_samples=3,
        heldout_val_ev=0.08,
        heldout_cap_risk_auroc=0.68,
        confirmed_improvements=0,
        spend_since_last_confirmed_usd=8.5,
        causal_cf_count=0,
    )
    trigs_p8 = h.evaluate_triggers(snap_p8, quiet_state, cfg)
    kinds_p8 = [t["kind"] for t in trigs_p8]
    assert "SCREEN_OVERFIT_ALARM" in kinds_p8
    assert "VALUE_CALIBRATION_DRIFT" in kinds_p8
    assert "LEARNING_VELOCITY_STALL" in kinds_p8

    # 3. Standing role triggers: CIV_INVESTIGATOR_DUE & REFEREE_AUDIT_DUE + Referee P0 blocker injection!
    state_armed = {
        "last_fired": {"COUNCIL_BACKSTOP": t0, "COUNCIL_ATTEMPT": t0},
        "last_audited_failed_gates": 4,
        "last_investigator_ts": t0 - 95 * 60.0,
        "last_investigator_failed_gates": 3,
        "last_referee_ts": t0 - 65 * 60.0,
        "last_referee_virgin_gates": 3,
        "last_referee_cpp_hash": "oldhash",
    }
    cfg.state_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.state_path.write_text(json.dumps(state_armed), encoding="utf-8")

    snap_roles = h.LabSnapshot(
        now_ts=t0,
        total_virgin_gates=4,
        failed_virgin_gates=4,
        recent_zero_promo_streak=2,
        minutes_since_last_promotion=30.0,
        screens_per_hr=1.0,
        virgin_evals_per_hr=1.0,
        total_spend_usd=3.0,
        running_cpu_vms=[],
        terminated_cpu_vms=[],
        unclaimed_idle_vms=[],
        active_claims={},
        running_gpu_vms=[],
        queued_candidates=[],
        running_gates=[],
        active_subagents=4,
        active_tasks=0,
        controller_idle_at_prompt=False,
        has_queued_messages=False,
        cpp_policy_diff_hash="newhash",
    )
    injected_msgs: List[str] = []
    res = h.run_once(
        cfg,
        snapshot_fn=lambda _: snap_roles,
        inject_fn=lambda s, m: injected_msgs.append(m),
        peer_critique_fn=lambda s, tr, c: {},
        investigator_fn=lambda c, s: {"domain_id": "science", "report_md": str(tmp_path / "inv.md")},
        referee_fn=lambda c, s: {
            "verdict": "FAIL_HARD_VIOLATION",
            "report_md": str(tmp_path / "ref.md"),
            "p0_findings": [
                {"code": "PPO_STEP0_MISMATCH", "category": "PARADIGM", "message": "approx_kl=0.21 while mean_ema_kl=0.002"}
            ],
        },
    )
    assert res["injected"] is True
    assert any(t["kind"] == "REFEREE_P0_BLOCKER" for t in res["triggers"])
    assert any("REFEREE P0 BLOCKER" in m and "BEFORE launching the next GPU wave" in m for m in injected_msgs)
    open_p0 = coord.list_redteam_actions(cfg.actions_path, states=("OPEN",))
    assert any("PPO_STEP0_MISMATCH" in str(a.get("finding", "")) for a in open_p0)


def test_parse_ledger_backfill_fixes_kl_none_and_normalizes_family(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    queue = tmp_path / "candidates.jsonl"
    outcomes = tmp_path / "taste_outcomes.jsonl"
    now = 1_796_770_000.0
    ledger.write_text(
        json.dumps({
            "ts": now - 600,
            "record_type": "virgin_gate",
            "wave_id": "virgin_s16a_v3_912201",
            "candidate": "s16a_v3_exact_v25_virgin",
            "seed_panel": "912201..912236",
            "promoted": False,
            "est_usd": 0.25,
        }) + "\n",
        encoding="utf-8",
    )
    queue.write_text(
        json.dumps({
            "candidate_id": "s16a_v3",
            "paradigm_family": "armD_v25_envfix",
            "anchor_mode": "frozen_ref",
            "screen_metrics": {"val_mean_sub_kl": 0.023303},
        }) + "\n",
        encoding="utf-8",
    )
    out = h.parse_ledger(ledger, now_ts=now, queue_path=queue, outcomes_path=outcomes)
    g0 = out["recent_virgin_gates"][0]
    assert g0["val_mean_sub_kl"] == pytest.approx(0.023303)
    assert g0["paradigm_family"] == "engine_tactical_fix"
    assert g0["anchor_mode"] == "frozen_ref"
    assert out["consecutive_frozen_ref_fails"] == 1


# ---------------------------------------------------------------------------
# 4. fc_civ_investigator.py Tests
# ---------------------------------------------------------------------------
def test_civ_investigator_10_domains_loss_recon_and_3role_council(tmp_path: Path) -> None:
    assert len(inv.CIV5_DOMAINS) == 10
    eval_dir = tmp_path / "runs" / "virgin_test_912501"
    eval_dir.mkdir(parents=True)
    losses = [
        _game(
            difficulty="prince",
            map_name="Continents.lua",
            seed=912501,
            official_win=False,
            apollo_done_turn=245,
            ss_launched=False,
            snapshots={
                "t50": {"cities": 2, "pop": 7, "sci": 14, "happiness": -3, "workers": 0, "gpt": 1.0},
                "t100": {"cities": 2, "pop": 14, "sci": 34, "happiness": 4, "workers": 1, "gpt": -12.0, "techs": 19},
                "t150": {"cities": 3, "pop": 26, "sci": 88, "happiness": 10, "workers": 2, "techs": 30},
                "t200": {"cities": 3, "pop": 35, "sci": 170, "happiness": 20, "workers": 3, "techs": 44},
                "terminal": {"alive": True, "cities": 3, "techs": 68},
            },
        ),
        _game(
            difficulty="king",
            map_name="Pangaea.lua",
            seed=912502,
            official_win=False,
            cap_lost=True,
            end_turn=105,
            snapshots={
                "t50": {"cities": 2, "pop": 6, "sci": 11, "happiness": 2, "workers": 1, "gpt": 2.0},
                "t100": {"alive": True, "cities": 2, "pop": 10, "sci": 28, "happiness": 1, "workers": 1, "gpt": -5.0, "techs": 18},
                "t150": {"alive": False},
                "terminal": {"alive": False, "cities": 0, "techs": 18},
            },
        ),
    ]
    (eval_dir / "eval_games.jsonl").write_text("\n".join(json.dumps(r) for r in losses) + "\n", encoding="utf-8")

    # Run 1 (dry-run) -> domain 0 (military_tactics), rotates state to domain 1
    r1 = inv.run_investigation(tmp_path, dry_run=True, now_ts=1_796_770_000.0)
    assert r1["domain_id"] == "military_tactics"
    assert r1["total_losses"] == 2
    assert "T50_UNHAPPINESS_TRAP" in r1["earliest_mistake_counts"]
    assert (tmp_path / "runs" / "civ_investigator_latest.md").is_file()
    assert (tmp_path / "runs" / "civ_investigator_ledger.jsonl").is_file()

    # Run 2 (mocked 3-model council peer runner) -> domain 1 (military_strategy), adds new lens!
    def _mock_peer(peer: str, prompt: str, repo_dir: Path, timeout: int) -> str:
        return (
            f"[CIV5_STRATEGIST]: {peer} sees early King Pangaea cap collapse at T105.\n"
            f"[CAUSAL_SKEPTIC]: {peer} warns against survivorship bias; run CPU CF test on seed 912502.\n"
            f"[LENS_INVENTOR]: PROPOSED_LENS {peer}_garrison_strength_t60: log melee/ranged garrison power at T60.\n"
        )

    r2 = inv.run_investigation(tmp_path, dry_run=False, peer_runner=_mock_peer, now_ts=1_796_775_400.0)
    assert r2["domain_id"] == "military_strategy"
    assert "codex" in r2["peers_responded"] and "claude" in r2["peers_responded"]
    assert any(b["lens_id"] == "codex_garrison_strength_t60" for b in r2["new_blind_spots_added"])
    md = (tmp_path / "runs" / "civ_investigator_latest.md").read_text(encoding="utf-8")
    assert "[CIV5_STRATEGIST]" in md and "[CAUSAL_SKEPTIC]" in md and "[LENS_INVENTOR]" in md


# ---------------------------------------------------------------------------
# 5. fc_referee_audit.py Tests (Rules-Parity, Stats & ALL 4 P0 Invariants)
# ---------------------------------------------------------------------------
def _write_npz(
    path: Path,
    *,
    returns: np.ndarray,
    sub_id: np.ndarray,
    cand_mask: np.ndarray,
    cand_ptr: np.ndarray,
    cand_rel_qr: np.ndarray,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        returns=returns,
        sub_id=sub_id,
        cand_mask=cand_mask,
        cand_ptr=cand_ptr,
        cand_rel_qr=cand_rel_qr,
    )
    return path


def test_referee_rules_parity_and_sealed_seeds(tmp_path: Path) -> None:
    bad_diff = (
        "+++ b/cpp/policy/action_filter.cpp\n"
        "+if (turn < 100 && action == DOW) return false; // ban early dow\n"
        "+constexpr int MAX_TURNS = 500;\n"
    )
    findings, meta = ref.audit_cpp_policy_rules_parity(tmp_path, diff_text=bad_diff)
    codes = {f["code"] for f in findings}
    assert "CATEGORY_C_STRATEGIC_OVERRIDE" in codes
    assert "STANDARD_SPEED_CONSTANT_IN_QUICK" in codes
    assert any(f["hard_violation"] for f in findings)

    approved_diff = (
        "+++ b/cpp/policy/action_filter.cpp\n"
        "+constexpr int DOW_COOLDOWN = 10; // APPROVED_CATEGORY_C\n"
        "+constexpr int MAX_TURNS = 500; // QUICK_SPEED_SCALED\n"
    )
    findings_ok, _ = ref.audit_cpp_policy_rules_parity(tmp_path, diff_text=approved_diff)
    assert findings_ok == []

    # Sealed seeds 900001..900036 contamination check
    lpath = tmp_path / "runs" / "lab_velocity_ledger.jsonl"
    lpath.parent.mkdir(parents=True, exist_ok=True)
    lpath.write_text(json.dumps({"record_type": "fast_screen", "wave_id": "fs_bad_900005", "panel_id": "900001_900018"}) + "\n", encoding="utf-8")
    f_seal, d_seal = ref.audit_taste_and_sealed_seeds(tmp_path, ledger_path=lpath, outcomes_path=tmp_path / "runs" / "taste_outcomes.jsonl")
    assert d_seal["sealed_seeds_untouched"] is False
    assert any(f["code"] == "SEALED_SEEDS_CONTAMINATED" and f["hard_violation"] for f in f_seal)


def test_referee_statistical_integrity_baseline_bias_winners_curse_and_pl_elo(tmp_path: Path) -> None:
    sdir = tmp_path / "runs" / "fast_screens" / "s99_screen"
    sdir.mkdir(parents=True)
    (sdir / "cached_screen_report.json").write_text(
        json.dumps({
            "base_prince_wins": 11,
            "base_prince_n": 18,  # 61.1% vs 42.6% true baseline (+18.5pp bias!)
            "candidates": [
                {"candidate_id": "c1", "prince_net_wins": 3, "prince_n": 18},
                {"candidate_id": "c2", "prince_net_wins": 1, "prince_n": 18},
                {"candidate_id": "c3", "prince_net_wins": -2, "prince_n": 18},
            ],
        }),
        encoding="utf-8",
    )
    vdir = tmp_path / "runs" / "virgin_test_913001"
    vdir.mkdir(parents=True)
    (vdir / "eval_games.jsonl").write_text(
        "\n".join([
            json.dumps(_game(arm="champion", difficulty="prince", seed=913001, official_win=False)),
            json.dumps(_game(arm="challenger", difficulty="prince", seed=913001, official_win=True)),
            json.dumps(_game(arm="champion", difficulty="king", seed=913001, official_win=False)),
            json.dumps(_game(arm="challenger", difficulty="king", seed=913001, official_win=False)),
        ]) + "\n",
        encoding="utf-8",
    )
    (vdir / "eval_summary.json").write_text(
        json.dumps({
            "promotion_gate": {"paired_ci": {"n_seeds": 2}},  # Unclustered! Only 1 unique map seed!
            "fishtest_h2h": {"n_pairs": 18, "elo_delta": 35.0},  # 36 games < 120!
        }),
        encoding="utf-8",
    )

    findings, meta = ref.audit_statistical_integrity(tmp_path)
    codes = {f["code"] for f in findings}
    assert "SCREEN_CACHE_BASELINE_BIAS" in codes
    assert "UNCLUSTERED_BOOTSTRAP_SEEDS" in codes
    assert "PL_ELO_UNDERPOWERED" in codes
    assert meta["winners_curse"]["k_candidates"] == 3
    assert meta["winners_curse"]["shrunk_max_pp"] < meta["winners_curse"]["max_raw_pp"]


def test_referee_all_four_training_tensor_tactical_p0_invariants(tmp_path: Path) -> None:
    mpath = tmp_path / "runs" / "online_rl" / "s99" / "iter_0001" / "metrics.json"
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(
        json.dumps({
            "step0_approx_kl": 0.2137,
            "step0_clip_fraction": 0.333,
            "v_win_min": -1.0,
            "v_win_max": 2.5,
            "last_epoch": {
                "approx_kl": 0.2137,
                "clip_fraction": 0.333,
                "mean_ema_kl": 0.0027,
                # val_explained_variance intentionally missing on post-fix run!
                "embarked_land_combat_share": 0.28,
                "avoidable_ranged_adjacent_step_rate": 0.25,
            },
        }),
        encoding="utf-8",
    )

    n = 200
    returns = np.concatenate([np.full(180, 0.5, dtype=np.float32), np.full(20, 3.8, dtype=np.float32)])  # 10% > 2.5!
    sub_id = np.concatenate([np.full(100, 3, dtype=np.uint8), np.full(100, 11, dtype=np.uint8)])
    cand_mask = np.zeros((n, 64), dtype=bool)
    cand_mask[:, :4] = True
    cand_ptr = np.full((n, 64), -1, dtype=np.int8)
    cand_rel_qr = np.full((n, 64, 2), 9999, dtype=np.int16)
    # SUB 3 completely blind (0% ptr/qr = NON_SPATIAL_REL_VAL=9999), SUB 11 has valid qr
    cand_rel_qr[100:, 0, 0] = 2
    cand_rel_qr[100:, 0, 1] = 0

    npz_p = _write_npz(
        tmp_path / "runs" / "online_rl" / "s99" / "iter_0001" / "batch.npz",
        returns=returns,
        sub_id=sub_id,
        cand_mask=cand_mask,
        cand_ptr=cand_ptr,
        cand_rel_qr=cand_rel_qr,
    )

    res = ref.run_referee_audit(
        tmp_path,
        metrics_path=mpath,
        npz_path=npz_p,
        open_p0_actions=True,
        diff_text="",
    )
    codes = {f["code"] for f in res["hard_violations"]}
    assert codes >= {
        "PPO_STEP0_MISMATCH",
        "VALUE_SUPPORT_CLAMP",
        "SUBSYSTEM_POINTER_BLINDNESS",
        "TACTICAL_DEGENERACY",
    }
    assert res["exit_code"] == 2
    assert res["verdict"] == "FAIL_HARD_VIOLATION"
    assert (tmp_path / "runs" / "referee_audit_latest.md").is_file()
    actions = coord.list_redteam_actions(tmp_path / "runs" / "redteam_actions.jsonl", states=("OPEN",))
    assert len(actions) >= 4

    # Clean fixture MUST pass with exit_code == 0 and zero hard violations!
    clean_dir = tmp_path / "clean_repo"
    cm = clean_dir / "runs" / "online_rl" / "s100" / "iter_0001" / "metrics.json"
    cm.parent.mkdir(parents=True, exist_ok=True)
    cm.write_text(
        json.dumps({
            "step0_approx_kl": 0.0001,
            "step0_clip_fraction": 0.001,
            "v_win_min": -1.0,
            "v_win_max": 3.3,
            "offline_val": {"val_explained_variance": 0.32},
            "last_epoch": {
                "approx_kl": 0.045,  # End-of-epoch KL MUST NOT shadow clean step0_approx_kl!
                "clip_fraction": 0.25,
                "mean_ema_kl": 0.010,
                "embarked_land_combat_share": 0.04,
                "avoidable_ranged_adjacent_step_rate": 0.05,
            },
        }),
        encoding="utf-8",
    )
    c_ret = np.full(n, 1.35, dtype=np.float32)  # Valid within [-1.0, 3.3]!
    c_sub = np.concatenate([np.full(100, 1, dtype=np.uint8), np.full(100, 11, dtype=np.uint8)])
    c_mask = np.zeros((n, 64), dtype=bool)
    c_mask[:100, :5] = True
    c_mask[100:, :] = True  # 64-slot occupancy WITHOUT explicit overflow MUST NOT false-positive!
    c_ptr = np.full((n, 64), -1, dtype=np.int8)
    c_ptr[100:, 0] = 3
    c_qr = np.full((n, 64, 2), 9999, dtype=np.int16)  # SUB 1 non-spatial MUST NOT be flagged!
    c_qr[100:, 0, :] = 1
    c_npz = _write_npz(
        clean_dir / "runs" / "online_rl" / "s100" / "iter_0001" / "batch.npz",
        returns=c_ret,
        sub_id=c_sub,
        cand_mask=c_mask,
        cand_ptr=c_ptr,
        cand_rel_qr=c_qr,
    )
    res_clean = ref.run_referee_audit(clean_dir, metrics_path=cm, npz_path=c_npz, diff_text="")
    assert res_clean["exit_code"] == 0
    assert res_clean["verdict"] == "PASS"
    assert res_clean["hard_violations"] == []


def test_referee_co_selection_quickspeed_scaling_results_parser_legacy_val_ev_and_corrupt_npz(tmp_path: Path) -> None:
    # 1. Quick-speed scaling formula getEstimateEndTurn() / 500.0f MUST NOT be flagged!
    scale_diff = (
        "+++ b/cpp/policy/CivFullControlUnits.h\n"
        "+float scale = ClampF(static_cast<float>(getEstimateEndTurn()) / 500.0f, 0.4f, 3.0f);\n"
    )
    f_rules, _ = ref.audit_cpp_policy_rules_parity(tmp_path, diff_text=scale_diff)
    assert f_rules == []

    # 2. Winner's Curse parser reads "results" (not only "candidates")
    sdir = tmp_path / "runs" / "fast_screens" / "s101_results_screen"
    sdir.mkdir(parents=True)
    (sdir / "cached_screen_report.json").write_text(
        json.dumps({
            "results": [
                {"candidate": "a1", "base_prince_wins": 8, "pangaea_prince_n": 6, "prince_net_wins": 3},
                {"candidate": "a2", "base_prince_wins": 8, "pangaea_prince_n": 6, "prince_net_wins": 0},
                {"candidate": "a3", "base_prince_wins": 8, "pangaea_prince_n": 6, "prince_net_wins": -2},
            ]
        }),
        encoding="utf-8",
    )
    _, stat_meta = ref.audit_statistical_integrity(tmp_path)
    assert stat_meta["winners_curse"]["k_candidates"] == 3

    # 3. Co-selection picks metrics.json and .npz from SAME iter_0001 (ignoring newer iter_0002 shard without metrics.json)
    iter1 = tmp_path / "runs" / "online_rl" / "s_cosel" / "iter_0001"
    iter2 = tmp_path / "runs" / "online_rl" / "s_cosel" / "iter_0002"
    iter1.mkdir(parents=True)
    iter2.mkdir(parents=True)
    (iter1 / "metrics.json").write_text(
        json.dumps({"last_epoch": {"approx_kl": 0.15, "mean_ema_kl": 0.005}}),  # Legacy run: missing step0 & val_ev
        encoding="utf-8",
    )
    (iter1 / "batch.npz").write_bytes(b"NOT_A_VALID_NPZ_ARCHIVE")
    (iter2 / "shard_newer.npz").write_bytes(b"IGNORED_CROSS_ITER")
    m_sel, npz_sel = ref._discover_latest_metrics_and_npz(tmp_path)
    assert m_sel == iter1 / "metrics.json"
    assert npz_sel == iter1 / "batch.npz"

    # Legacy missing val_ev -> WARN (NOT P0), legacy last_epoch.approx_kl -> NO PPO_STEP0_MISMATCH P0, corrupt npz -> P1 finding!
    f_inv, _ = ref.audit_training_and_batch_invariants(tmp_path)
    inv_codes = {f["code"]: f for f in f_inv}
    assert "PPO_STEP0_MISMATCH" not in inv_codes
    assert "VALUE_SUPPORT_CLAMP" not in inv_codes
    assert "MISSING_VAL_EV_LEGACY" in inv_codes and not inv_codes["MISSING_VAL_EV_LEGACY"]["hard_violation"]
    assert "CORRUPT_OR_UNREADABLE_NPZ" in inv_codes and not inv_codes["CORRUPT_OR_UNREADABLE_NPZ"]["hard_violation"]


def test_eval_fail_closed_no_matched_pairs_fair_prince_cap_lost_and_futility_reset(tmp_path: Path) -> None:
    # 1. Empty matched_gate_pairs MUST fail closed (NO_MATCHED_PAIRS, NEVER fall back to unmatched rows!)
    cand_unmatched = [_game(arm="challenger", difficulty="prince", seed=940001 + i, official_win=True) for i in range(18)]
    champ_unmatched = [_game(arm="champion", difficulty="king", seed=940001 + i, official_win=False) for i in range(18)]
    gate_unmatched = fc_eval.evaluate_promotion_gate(cand_unmatched, champ_unmatched, gate_metric="official_win", n_boot=200)
    assert gate_unmatched["verdict"] == "NO-PROMOTE"
    assert gate_unmatched["checks"]["paired_ci_positive"] is False
    assert "NO_MATCHED_PAIRS" in gate_unmatched["reasons"]
    # Also Prince was in scope (challenger had Prince rows, champion had 0) -> fair_pass MUST fail closed!
    assert gate_unmatched["checks"]["fair_noninferior"] is False
    assert any(r.startswith("MISSING_FAIR_PRINCE_ROWS") for r in gate_unmatched["reasons"])

    # 2. compute_progress_index reads row["cap_lost"] (not just "capital_lost")
    pi_alive = fc_eval.compute_progress_index({"official_win": False, "non_time_win": False, "zero_wonder_vts_rank": 3, "cap_lost": False})
    pi_dead = fc_eval.compute_progress_index({"official_win": False, "non_time_win": False, "zero_wonder_vts_rank": 3, "cap_lost": True})
    assert pi_alive > pi_dead

    # 3. evaluate_stage1_futility honors explicit max_fair_drop_pp=5.0
    rows_m2: List[Dict[str, Any]] = []
    for i in range(36):
        rows_m2.append(_game(arm="champion", difficulty="prince", seed=941001 + i, official_win=(i < 15)))
        rows_m2.append(_game(arm="challenger", difficulty="prince", seed=941001 + i, official_win=(i < 13)))
    assert fc_eval.evaluate_stage1_futility(rows_m2)["early_stop"] is False
    assert fc_eval.evaluate_stage1_futility(rows_m2, max_fair_drop_pp=5.0)["early_stop"] is True

    # 4. verify_loss_cause_counterfactual clusters bootstrap by map seed
    base_cf: List[Dict[str, Any]] = []
    intv_cf: List[Dict[str, Any]] = []
    for s in range(942001, 942007):
        for d in ("prince", "king"):
            base_cf.append(_game(arm="champion", difficulty=d, seed=s, official_win=False, apollo_done_turn=240, ss_launched=False))
            intv_cf.append(_game(arm="challenger", difficulty=d, seed=s, official_win=True, non_time_win=True, apollo_done_turn=240, ss_launched=True))
    cf_res = fc_eval.verify_loss_cause_counterfactual(base_cf, intv_cf, target_cause="space_stall", n_boot=200)
    assert cf_res["paired_win_rate_ci"]["n_seeds"] == 6
    assert cf_res["paired_win_rate_ci"]["n_pairs"] == 12
    assert cf_res["overall_paired_win_rate_ci"]["n_seeds"] == 6

    # 5. fc_eval_fleet.merge_and_summarize guards ss_parts_added_mean is None & resets dev_anchor on early_stop
    import argparse
    import fc_eval_fleet as fleet

    shard_p = tmp_path / "shard0.jsonl"
    fleet_rows = []
    for i in range(18):
        s = 943001 + i
        r_c = _game(arm="challenger", difficulty="prince", seed=s, official_win=(i < 12))
        r_h = _game(arm="champion", difficulty="prince", seed=s, official_win=(i < 8))
        r_c["ss_parts_added"] = None
        r_c["apollo_done_turn"] = None
        r_c["ss_launched"] = False
        r_h["ss_parts_added"] = None
        r_h["apollo_done_turn"] = None
        r_h["ss_launched"] = False
        fleet_rows.extend([r_c, r_h])
    shard_p.write_text("\n".join(json.dumps(r) for r in fleet_rows) + "\n", encoding="utf-8")
    ns = argparse.Namespace(
        mode="sealed",
        tag="none_ss_test",
        gate_metric="official_win",
        target_difficulty="",
        max_fair_drop_pp=None,
        max_bankrupt_delta_turns=15.0,
        dev_ladder=False,
        fast=False,
        no_record_fct1=True,
    )
    out_fl = tmp_path / "fleet_out"
    out_fl.mkdir(parents=True, exist_ok=True)
    fl_payload = fleet.merge_and_summarize(
        [shard_p],
        out_dir=out_fl,
        args=ns,
        wall_s=10.0,
        fleet_used=["vm1"],
        futility_report={"early_stop": True, "reasons": ["BANKRUPTCY_EXPLOSION"]},
        engine_env={},
    )
    assert fl_payload["promotion_gate"]["verdict"] == "NO-PROMOTE"
    assert fl_payload["promotion_gate"]["two_tier_verdict"] == "NO-PROMOTE"
    assert fl_payload["promotion_gate"]["dev_anchor"] is False


def test_ledger_legacy_aliases_and_net_causal_cf_guard(tmp_path: Path) -> None:
    lpath = tmp_path / "lab_velocity_ledger.jsonl"
    legacy_virgin = {
        "ts": 1796764438.0,
        "record_type": "virgin_gate",
        "wave_id": "virgin_legacy_alias_test",
        "candidate": "s16m_v3_ties70",
        "baseline": "cf_trade_plus_sci_safe_c6",
        "seed_panel": "912301..912336",
        "n_seeds": 36,
        "n_games": 288,
        "cp_leak": 0,
        "promoted": False,
        "challenger_wins": 20,
        "challenger_non_time_wins": 3,
        "prince_wins": 19,
        "king_wins": 1,
        "emperor_wins": 0,
        "deity_wins": 0,
        "challenger_apollos": 20,
        "challenger_launches": 3,
        "wall_s": 820.2,
        "est_usd": 0.53,
    }
    lpath.write_text(json.dumps(legacy_virgin) + "\n", encoding="utf-8")
    recs, non_wave = ledger_mod.load_ledger_partitioned(lpath, strict=False)
    assert len(recs) == 1 and len(non_wave) == 0
    r0 = recs[0]
    assert r0.parent_champion == "cf_trade_plus_sci_safe_c6"
    assert r0.compute_usd == pytest.approx(0.53)
    assert r0.unassisted_official_wins["Prince"].n_games == 36
    assert r0.unassisted_official_wins["Prince"].official_total_wins == 19
    assert r0.space_wins == 3 and r0.apollo_built == 20

    # causal_cf rejects cp_leak > 0 with non-zero flips
    with pytest.raises(ledger_mod.LedgerValidationError, match="cp_leak==0"):
        ledger_mod.create_causal_cf_record(
            wave_id="cf_leaked",
            candidate="c1",
            target_cause="early_cap_fall",
            wall_minutes=5.0,
            compute_usd=0.2,
            n_pairs=12,
            win_flips=0,
            survival_flips=2,
            cp_leak=100,
        )


def test_harness_silent_referee_pass_offline_val_and_startup_grace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = h.HarnessConfig(
        repo_dir=tmp_path,
        ledger_path=tmp_path / "runs" / "lab_velocity_ledger.jsonl",
        claims_dir=tmp_path / "runs" / "claims",
        queue_path=tmp_path / "runs" / "candidates.jsonl",
        state_path=tmp_path / "runs" / "state.json",
        decisions_path=tmp_path / "runs" / "decisions.jsonl",
        daemon_started_ts=1_796_770_000.0,
    )
    t0 = 1_796_770_060.0  # 60s after startup (< 300s grace)

    # 1. Startup grace suppresses AUTO_REVIVE
    monkeypatch.setattr(h.time, "time", lambda: t0)
    revive_calls: List[int] = []
    r_grace = h.run_once(
        cfg,
        session_alive_fn=lambda _: False,
        cleanup_orphans_fn=lambda _: [],
        revive_fn=lambda _: (revive_calls.append(1) or True),
    )
    assert r_grace["injected"] is False
    assert revive_calls == []

    # 2. _collect_latest_heldout_calibration reads offline_val
    mp = tmp_path / "runs" / "online_rl" / "s21" / "iter_0001" / "metrics.json"
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps({"offline_val": {"val_explained_variance": 0.596, "val_cap_risk_auroc": 0.961}}), encoding="utf-8")
    ev, auroc = h._collect_latest_heldout_calibration(tmp_path)
    assert ev == pytest.approx(0.596)
    assert auroc == pytest.approx(0.961)

    # 3. REFEREE_AUDIT_DUE returning PASS + CIV_INVESTIGATOR_DUE succeeding MUST NOT inject "Replenish..."
    cfg2 = h.HarnessConfig(
        repo_dir=tmp_path / "r2",
        ledger_path=tmp_path / "r2" / "runs" / "l.jsonl",
        claims_dir=tmp_path / "r2" / "runs" / "claims",
        queue_path=tmp_path / "r2" / "runs" / "c.jsonl",
        state_path=tmp_path / "r2" / "runs" / "s.json",
        decisions_path=tmp_path / "r2" / "runs" / "d.jsonl",
    )
    cfg2.state_path.parent.mkdir(parents=True, exist_ok=True)
    cfg2.state_path.write_text(
        json.dumps({
            "last_fired": {"COUNCIL_BACKSTOP": t0, "COUNCIL_ATTEMPT": t0},
            "last_audited_failed_gates": 2,
            "last_investigator_ts": t0 - 95 * 60.0,
            "last_investigator_failed_gates": 2,
            "last_referee_ts": t0 - 65 * 60.0,
            "last_referee_virgin_gates": 2,
            "last_referee_cpp_hash": "h1",
        }),
        encoding="utf-8",
    )
    snap_ok = h.LabSnapshot(
        now_ts=t0,
        total_virgin_gates=2,
        failed_virgin_gates=2,
        recent_zero_promo_streak=2,
        minutes_since_last_promotion=30.0,
        screens_per_hr=1.0,
        virgin_evals_per_hr=1.0,
        total_spend_usd=3.0,
        running_cpu_vms=[],
        terminated_cpu_vms=[],
        unclaimed_idle_vms=[],
        active_claims={},
        running_gpu_vms=[],
        queued_candidates=[],
        running_gates=[],
        active_subagents=4,
        active_tasks=0,
        controller_idle_at_prompt=False,
        has_queued_messages=False,
        cpp_policy_diff_hash="h1",
    )
    injected_msgs: List[str] = []
    res_silent = h.run_once(
        cfg2,
        snapshot_fn=lambda _: snap_ok,
        inject_fn=lambda s, m: injected_msgs.append(m),
        investigator_fn=lambda c, s: {"domain_id": "science", "report_md": str(tmp_path / "inv.md")},
        referee_fn=lambda c, s: {"verdict": "PASS", "report_md": str(tmp_path / "ref.md"), "p0_findings": []},
    )
    assert res_silent["injected"] is False
    assert injected_msgs == []

    # 4. LEARNING_VELOCITY_STALL respects STRUCTURAL_PIVOT_ATTEMPT cooldown (no hourly council spam!)
    snap_stall = h.LabSnapshot(
        now_ts=t0,
        total_virgin_gates=5,
        failed_virgin_gates=5,
        recent_zero_promo_streak=5,
        minutes_since_last_promotion=200.0,
        screens_per_hr=1.0,
        virgin_evals_per_hr=1.0,
        total_spend_usd=20.0,
        running_cpu_vms=[],
        terminated_cpu_vms=[],
        unclaimed_idle_vms=[],
        active_claims={},
        running_gpu_vms=[],
        queued_candidates=[],
        running_gates=[],
        active_subagents=4,
        active_tasks=0,
        controller_idle_at_prompt=False,
        has_queued_messages=False,
        confirmed_improvements=0,
        spend_since_last_confirmed_usd=15.0,
        causal_cf_count=0,
    )
    pivot_cool_state = {"last_fired": {"COUNCIL_BACKSTOP": t0, "COUNCIL_ATTEMPT": t0, "STRUCTURAL_PIVOT_ATTEMPT": t0 - 600.0}}
    assert "LEARNING_VELOCITY_STALL" not in [t["kind"] for t in h.evaluate_triggers(snap_stall, pivot_cool_state, cfg2)]

    # 5. Active tmux pane suppresses frozen-pane AUTO_REVIVE
    cfg3 = h.HarnessConfig(
        repo_dir=tmp_path / "r3",
        ledger_path=tmp_path / "r3" / "runs" / "l.jsonl",
        claims_dir=tmp_path / "r3" / "runs" / "claims",
        queue_path=tmp_path / "r3" / "runs" / "c.jsonl",
        state_path=tmp_path / "r3" / "runs" / "s.json",
        decisions_path=tmp_path / "r3" / "runs" / "d.jsonl",
    )
    cfg3.state_path.parent.mkdir(parents=True, exist_ok=True)
    cfg3.state_path.write_text(
        json.dumps({
            "last_fired": {"COUNCIL_BACKSTOP": t0, "COUNCIL_ATTEMPT": t0},
            "last_progress_sig": "stale_sig",
            "last_progress_ts": t0 - 3600.0,
            "frozen_esc_sent": True,
        }),
        encoding="utf-8",
    )
    snap_active_pane = h.LabSnapshot(
        now_ts=t0,
        total_virgin_gates=2,
        failed_virgin_gates=2,
        recent_zero_promo_streak=2,
        minutes_since_last_promotion=30.0,
        screens_per_hr=1.0,
        virgin_evals_per_hr=1.0,
        total_spend_usd=3.0,
        running_cpu_vms=[],
        terminated_cpu_vms=[],
        unclaimed_idle_vms=[],
        active_claims={},
        running_gpu_vms=[],
        queued_candidates=[],
        running_gates=[],
        active_subagents=2,
        active_tasks=1,
        controller_idle_at_prompt=False,
        has_queued_messages=False,
        pane_tail="Working ⠋ esc to cancel",
    )
    kills: List[str] = []
    res_active = h.run_once(cfg3, snapshot_fn=lambda _: snap_active_pane, kill_session_fn=lambda s: (kills.append(s) or True))
    assert kills == []
    assert all(t["kind"] != "AUTO_REVIVE" for t in res_active["triggers"])

    # 6. inject_tmux_message uses tmux load-buffer + paste-buffer and preserves literal "$20"
    tmux_calls: List[List[str]] = []
    loaded_texts: List[str] = []

    def _fake_subproc_run(cmd: List[str], **kwargs: Any) -> Any:
        tmux_calls.append(list(cmd))
        if len(cmd) >= 5 and cmd[0] == "tmux" and cmd[1] == "load-buffer":
            loaded_texts.append(Path(cmd[4]).read_text(encoding="utf-8"))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(h.subprocess, "run", _fake_subproc_run)
    monkeypatch.setattr(h.time, "sleep", lambda _: None)
    h.inject_tmux_message("civ", "Keep $20 budget reserve floor & read UPGRADE_RESUME_BRIEF_20261209.md")
    assert any(c[:2] == ["tmux", "load-buffer"] for c in tmux_calls)
    assert any(c[:2] == ["tmux", "paste-buffer"] for c in tmux_calls)
    assert loaded_texts and "$20" in loaded_texts[0]

    # 7. screen_virgin_gap_pp uses actual Prince/paired denominator (not hardcoded 36.0 for 144-pair net_wins!)
    gap_ledger = tmp_path / "gap_ledger.jsonl"
    gap_ledger.write_text(
        "\n".join([
            json.dumps({
                "record_type": "fast_screen",
                "timestamp_utc": "2026-12-08T18:00:00Z",
                "candidate": "s16m_v3",
                "counts": {"prince_net_wins": 0},
                "unassisted_official_wins": {"Prince": {"n_games": 18}},
            }),
            json.dumps({
                "record_type": "virgin_gate",
                "timestamp_utc": "2026-12-08T19:00:00Z",
                "wave_id": "virgin_s16m_v3_912301",
                "candidate": "s16m_v3",
                "n_games": 288,
                "net_wins": 14,  # 14 / 144 = +9.72pp (NOT 14 / 36 = +38.89pp!)
                "promoted": False,
            }),
        ]) + "\n",
        encoding="utf-8",
    )
    parsed_gap = h.parse_ledger(gap_ledger, now_ts=t0)
    assert parsed_gap["screen_virgin_gap_pp"] == pytest.approx(100.0 * 14.0 / 144.0, abs=0.05)


def test_civ_investigator_no_invented_turns_and_multiline_parallel_peers(tmp_path: Path) -> None:
    row = inv._normalize_game_row({"diff": "king", "won": False, "apollo_done": True, "alive": False})
    assert row["apollo_done_turn"] is None
    assert row["end_turn"] is None

    multiline = (
        "[CIV5_STRATEGIST]:\nFirst line of diagnosis.\nSecond line of diagnosis.\n"
        "[CAUSAL_SKEPTIC]:\nCheck selection bias.\n"
        "[LENS_INVENTOR]:\nPROPOSED_LENS t40_def_count: count defenders at T40.\n"
    )
    roles = inv.parse_investigator_roles(multiline)
    assert "First line of diagnosis." in roles["CIV5_STRATEGIST"]
    assert "Second line of diagnosis." in roles["CIV5_STRATEGIST"]
    assert "PROPOSED_LENS t40_def_count" in roles["LENS_INVENTOR"]

    def _mock_peer(peer: str, prompt: str, repo_dir: Path, timeout: int) -> str:
        if peer == "codex":
            raise RuntimeError("codex timeout")
        return multiline

    res = inv.run_investigation(tmp_path, dry_run=False, peer_runner=_mock_peer, now_ts=1_796_770_000.0)
    assert "claude" in res["peers_responded"]
    assert "codex" in res["peer_errors"] and "codex timeout" in res["peer_errors"]["codex"]


def test_fast_loop_v25_2_balanced36_binary_and_cache_selection(tmp_path: Path) -> None:
    pytest.importorskip("run_native_32plan_pilot_live")
    import fc_fast_loop as fl

    assert fl._select_cached_armd_path(balanced36=True).name == "v25_armD_balanced36_cache.jsonl"
    assert fl._select_cached_armd_path(use_v25_2=True).name == "v25_armD_balanced36_cache.jsonl"
    custom_cache = tmp_path / "custom_cache.jsonl"
    assert fl._select_cached_armd_path(use_v25_2=True, cache_override=str(custom_cache)) == custom_cache.resolve()


def test_zero_torch_imports_for_investigator_and_referee() -> None:
    cmd = [
        sys.executable,
        "-c",
        (
            f"import sys; sys.path.insert(0, {str(SCRIPTS_DIR)!r}); "
            "import fc_civ_investigator, fc_referee_audit, fc_taste, fc_lab_ledger, fc_controller_harness; "
            "assert 'torch' not in sys.modules, 'torch must not be imported!'"
        ),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
