#!/usr/bin/env python3
"""Unit tests for `scripts/fc_native_32plan_pilot.py` (Zero-torch, zero-VM)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_loss_report as loss_rep  # noqa: E402
import fc_native_32plan_pilot as pilot  # noqa: E402
import run_discovery_wave_equal_budget as dw  # noqa: E402


# ============================================================================
# 1. Exact 4-Way `.fct1` Execution Verification Tests
# ============================================================================
def _make_world(fork_t: int) -> loss_rep.FCT1WorldFrame:
    return loss_rep.FCT1WorldFrame(
        world_epoch_id=1,
        turn=fork_t,
        seat=0,
        map_w=80,
        map_h=52,
        wrap_x=True,
        n_active=2,
        has_mem_plan=False,
        type_id=np.zeros((loss_rep.L_WORLD,), dtype=np.uint8),
        mask=np.array([i < 2 for i in range(loss_rep.L_WORLD)], dtype=np.bool_),
        hex_qr=np.zeros((loss_rep.L_WORLD, 2), dtype=np.int16),
        feat=np.zeros((loss_rep.L_WORLD, loss_rep.D_WORLD_IN), dtype=np.float32),
    )


def test_4way_runtime_envs_use_finite_window_cpp_controls() -> None:
    pool = pilot.build_64_position_pool(n_positions=6, allow_small_pool=True)
    pos = pool[0]
    arms = pilot.build_4way_defense_benchmark_arms(pos, plan_window=10, rng_seed=101)
    assert set(arms.keys()) == set(pilot.FOUR_WAY_ARM_NAMES)

    ord_env = arms["ordinary"].to_runtime_env()
    assert ord_env[pilot.ENV_PLAN_START_TURN] == str(pos.fork_t)
    assert ord_env[pilot.ENV_PLAN_END_TURN] == str(pos.fork_t + 10)
    assert ord_env[pilot.ENV_PLAN_SUB_MASK] == "0"
    assert ord_env[pilot.ENV_PLAN_BIAS] == "none"
    assert ord_env["CIV5_FC_TEMP"] == "0.0000"

    buy_env = arms["buy_defender"].to_runtime_env()
    assert int(buy_env[pilot.ENV_PLAN_SUB_MASK]) == ((1 << 1) | (1 << 3))
    assert buy_env[pilot.ENV_PLAN_BIAS] == "buy_defender"

    rep_env = arms["reposition_units"].to_runtime_env()
    assert int(rep_env[pilot.ENV_PLAN_SUB_MASK]) == ((1 << 10) | (1 << 11))
    assert rep_env[pilot.ENV_PLAN_BIAS] == "reposition_units"

    both_env = arms["buy_and_reposition"].to_runtime_env()
    assert int(both_env[pilot.ENV_PLAN_SUB_MASK]) == ((1 << 1) | (1 << 3) | (1 << 10) | (1 << 11))
    assert both_env[pilot.ENV_PLAN_BIAS] == "buy_and_reposition"


def test_4way_fct1_verifier_passes_when_arms_execute_intended_subsystems_and_return_cleanly(tmp_path: Path) -> None:
    fork_t = 80
    win = 10
    paths = pilot.generate_synthetic_4way_fct1_fixture(tmp_path / "fct1", fork_t=fork_t, plan_window=win)

    # Also test `.fct1.gz` transparently by re-writing one arm compressed
    gz_path = tmp_path / "fct1" / "arm_buy_and_reposition.fct1.gz"
    st = loss_rep.read_fct1_stream(paths["buy_and_reposition"], seat=0)
    loss_rep.write_fct1_stream(gz_path, st.worlds, st.decisions, st.outcomes)
    paths["buy_and_reposition"] = gz_path

    report = pilot.verify_4way_execution_from_fct1(
        paths["ordinary"], paths, fork_t=fork_t, plan_window=win, seat=0
    )
    assert report.all_passed is True
    assert report.arms["ordinary"].passed is True
    assert report.arms["ordinary"].in_window_total_divergences == 0

    assert report.arms["buy_defender"].passed is True
    assert report.arms["buy_defender"].in_window_purchase_prod_changes >= 1
    assert report.arms["buy_defender"].in_window_defensive_prod_purchase_changes >= 1
    assert report.arms["buy_defender"].in_window_non_target_before_first_target == 0
    assert report.arms["buy_defender"].post_window_matched_state_drift == 0

    assert report.arms["reposition_units"].passed is True
    assert report.arms["reposition_units"].in_window_movement_changes >= 1
    assert report.arms["reposition_units"].in_window_non_target_before_first_target == 0
    assert report.arms["reposition_units"].post_window_matched_state_drift == 0

    assert report.arms["buy_and_reposition"].passed is True
    assert report.arms["buy_and_reposition"].in_window_purchase_prod_changes >= 1
    assert report.arms["buy_and_reposition"].in_window_movement_changes >= 1
    assert report.arms["buy_and_reposition"].post_window_matched_state_drift == 0


def test_4way_fct1_verifier_fails_on_global_noise_or_missing_target_or_post_window_drift(tmp_path: Path) -> None:
    fork_t = 80
    win = 10
    w = _make_world(fork_t)

    # Baseline (ordinary): consistent choice=0 across all turns
    ord_decs = [
        pilot._make_fct1_decision(turn=79, sub_id=pilot.SUB_CITY_PRODUCTION, chosen_idx=0, log_prob=-0.20),
        pilot._make_fct1_decision(turn=80, sub_id=pilot.SUB_UNIT_ORDER, chosen_idx=0, log_prob=-0.20),
        pilot._make_fct1_decision(turn=81, sub_id=pilot.SUB_CITY_PRODUCTION, chosen_idx=0, log_prob=-0.20),
        pilot._make_fct1_decision(turn=82, sub_id=pilot.SUB_CITY_PURCHASE, chosen_idx=0, log_prob=-0.20),
        pilot._make_fct1_decision(turn=83, sub_id=pilot.SUB_MILITARY_OP, chosen_idx=0, log_prob=-0.20),
        pilot._make_fct1_decision(turn=95, sub_id=pilot.SUB_CITY_PRODUCTION, chosen_idx=0, log_prob=-0.20),
    ]
    ord_p = tmp_path / "ordinary.fct1"
    loss_rep.write_fct1_stream(ord_p, [w], ord_decs, [])

    # Failure Case A: buy_defender perturbs unrelated unit movement BEFORE purchase/prod (global noise!)
    noisy_buy_decs = list(ord_decs)
    noisy_buy_decs[1] = pilot._make_fct1_decision(turn=80, sub_id=pilot.SUB_UNIT_ORDER, chosen_idx=2, log_prob=-0.45)
    noisy_buy_decs[2] = pilot._make_fct1_decision(turn=81, sub_id=pilot.SUB_CITY_PRODUCTION, chosen_idx=1, log_prob=-0.35)
    noisy_buy_p = tmp_path / "noisy_buy.fct1"
    loss_rep.write_fct1_stream(noisy_buy_p, [w], noisy_buy_decs, [])

    # Failure Case B: reposition_units never changed movement (only changed production or nothing)
    noop_repo_decs = list(ord_decs)
    noop_repo_p = tmp_path / "noop_repo.fct1"
    loss_rep.write_fct1_stream(noop_repo_p, [w], noop_repo_decs, [])

    # Failure Case C: buy_and_reposition only changed purchase/prod AND leaked forced bias at T95 (> T90)
    leaky_both_decs = list(ord_decs)
    leaky_both_decs[2] = pilot._make_fct1_decision(turn=81, sub_id=pilot.SUB_CITY_PRODUCTION, chosen_idx=1, log_prob=-0.35)
    leaky_both_decs[5] = pilot._make_fct1_decision(turn=95, sub_id=pilot.SUB_CITY_PRODUCTION, chosen_idx=1, log_prob=-0.60)
    leaky_both_p = tmp_path / "leaky_both.fct1"
    loss_rep.write_fct1_stream(leaky_both_p, [w], leaky_both_decs, [])

    report = pilot.verify_4way_execution_from_fct1(
        ord_p,
        {
            "ordinary": ord_p,
            "buy_defender": noisy_buy_p,
            "reposition_units": noop_repo_p,
            "buy_and_reposition": leaky_both_p,
        },
        fork_t=fork_t,
        plan_window=win,
        seat=0,
    )
    assert report.all_passed is False
    assert report.arms["buy_defender"].passed is False
    assert report.arms["buy_defender"].in_window_non_target_before_first_target == 1
    assert report.arms["reposition_units"].passed is False
    assert report.arms["reposition_units"].in_window_movement_changes == 0
    assert report.arms["buy_and_reposition"].passed is False
    assert report.arms["buy_and_reposition"].in_window_movement_changes == 0
    assert report.arms["buy_and_reposition"].post_window_matched_state_drift == 1


def test_4way_fct1_verifier_allows_downstream_move_after_buy_and_catches_pre_window_and_origin_leak(
    tmp_path: Path,
) -> None:
    fork_t = 80
    win = 10
    w = _make_world(fork_t)

    ord_decs = [
        pilot._make_fct1_decision(turn=79, sub_id=pilot.SUB_CITY_PRODUCTION, chosen_idx=0, log_prob=-0.20, origin_code=1),
        pilot._make_fct1_decision(turn=80, sub_id=pilot.SUB_CITY_PURCHASE, chosen_idx=0, log_prob=-0.20, origin_code=1),
        pilot._make_fct1_decision(turn=82, sub_id=pilot.SUB_UNIT_ORDER, chosen_idx=0, log_prob=-0.20, origin_code=1),
        pilot._make_fct1_decision(turn=95, sub_id=pilot.SUB_UNIT_ORDER, chosen_idx=0, log_prob=-0.20, origin_code=1),
    ]
    ord_p = tmp_path / "ord.fct1"
    loss_rep.write_fct1_stream(ord_p, [w], ord_decs, [])

    # Valid buy_defender: purchase diverges FIRST at T80, then downstream unit moves at T82 -> PASSES!
    valid_buy = list(ord_decs)
    valid_buy[1] = pilot._make_fct1_decision(turn=80, sub_id=pilot.SUB_CITY_PURCHASE, chosen_idx=1, log_prob=-0.35, origin_code=1)
    valid_buy[2] = pilot._make_fct1_decision(turn=82, sub_id=pilot.SUB_UNIT_ORDER, chosen_idx=2, log_prob=-0.30, origin_code=1)
    valid_buy_p = tmp_path / "valid_buy.fct1"
    loss_rep.write_fct1_stream(valid_buy_p, [w], valid_buy, [])

    # Failing reposition_units: pre-window divergence at T79 (< T80) -> FAILS!
    pre_div_repo = list(ord_decs)
    pre_div_repo[0] = pilot._make_fct1_decision(turn=79, sub_id=pilot.SUB_CITY_PRODUCTION, chosen_idx=1, log_prob=-0.30, origin_code=1)
    pre_div_repo[2] = pilot._make_fct1_decision(turn=82, sub_id=pilot.SUB_UNIT_ORDER, chosen_idx=2, log_prob=-0.30, origin_code=1)
    pre_div_p = tmp_path / "pre_div_repo.fct1"
    loss_rep.write_fct1_stream(pre_div_p, [w], pre_div_repo, [])

    # Failing buy_and_reposition: leaked non-baseline origin_code at T95 (> T90) -> FAILS!
    origin_leak_both = list(valid_buy)
    origin_leak_both[3] = pilot._make_fct1_decision(turn=95, sub_id=pilot.SUB_UNIT_ORDER, chosen_idx=0, log_prob=-0.20, origin_code=7)
    origin_leak_p = tmp_path / "origin_leak.fct1"
    loss_rep.write_fct1_stream(origin_leak_p, [w], origin_leak_both, [])

    rep = pilot.verify_4way_execution_from_fct1(
        ord_p,
        {
            "ordinary": ord_p,
            "buy_defender": valid_buy_p,
            "reposition_units": pre_div_p,
            "buy_and_reposition": origin_leak_p,
        },
        fork_t=fork_t,
        plan_window=win,
        seat=0,
    )
    assert rep.all_passed is False
    assert rep.arms["buy_defender"].passed is True
    assert rep.arms["buy_defender"].in_window_non_target_before_first_target == 0
    assert rep.arms["reposition_units"].passed is False
    assert rep.arms["reposition_units"].pre_window_divergences == 1
    assert rep.arms["buy_and_reposition"].passed is False
    assert rep.arms["buy_and_reposition"].post_window_origin_code_drift == 1


# ============================================================================
# 2. 32-Plan Proposal Diversity + 64-Position Pool + RNG Disjointness Tests
# ============================================================================
def test_32_plan_proposals_diverse_subsystems_windows_and_zero_bias() -> None:
    proposals = pilot.build_32_plan_proposals()
    assert len(proposals) == 32
    assert [p.plan_id for p in proposals] == list(range(32))

    # Strictly CIV5_FC_PLAN_BIAS=none across all 32 open-ended plans
    assert all(p.plan_bias == "none" for p in proposals)

    # All 7 core subsystems must be covered across the 32 plans
    covered_subs = {s for p in proposals for s in p.subsystems}
    assert set(pilot.CORE_7_SUBSYSTEMS).issubset(covered_subs)

    # Must span 5T, 10T, and 15T windows, varied temps, varied macro_eps, and 32 unique masks/seeds
    assert {p.plan_window for p in proposals} == {5, 10, 15}
    assert len({p.temp for p in proposals}) >= 8
    assert len({p.macro_eps for p in proposals}) >= 5
    assert len({p.seed_salt for p in proposals}) == 32
    assert len({p.sub_mask for p in proposals}) >= 12

    # Check exact runtime envs return cleanly to Arm D after finite window
    pos = pilot.build_64_position_pool(n_positions=6, allow_small_pool=True)[0]
    fc_seeds = set()
    for prop in proposals:
        env = prop.to_runtime_env(pos, rng_seed=101)
        assert env[pilot.ENV_PLAN_BIAS] == "none"
        assert int(env[pilot.ENV_PLAN_START_TURN]) == pos.fork_t
        assert int(env[pilot.ENV_PLAN_END_TURN]) == pos.fork_t + prop.plan_window
        assert int(env[pilot.ENV_PLAN_SUB_MASK]) == prop.sub_mask
        assert env["CIV5_FC_STRICT_AUDIT"] == "1"
        fc_seeds.add(env["CIV5_FC_SEED"])
    assert len(fc_seeds) == 32


def test_64_position_pool_balanced_anchors_and_seed_hygiene() -> None:
    pool = pilot.build_64_position_pool(n_positions=64)
    assert len(pool) == 64
    seeds = {p.seed for p in pool}
    assert len(seeds) == 64  # 100% independent maps

    # Must include King winnable anchors 810014 and 810004
    assert 810014 in seeds
    assert 810004 in seeds

    # Zero overlap with globally virgin eval (899101..899118), Probe-2 contaminated (898000..898999), or sealed Deity (900001..900036)
    assert seeds.isdisjoint(pilot.VIRGIN_PILOT_EVAL_SEEDS)
    assert seeds.isdisjoint(pilot.HISTORICAL_CONTAMINATED_SEEDS)
    assert seeds.isdisjoint(dw.SEALED_DEITY_SEEDS)

    # Balanced across all 3 buckets
    counts: Dict[str, int] = {}
    for p in pool:
        counts[p.bucket] = counts.get(p.bucket, 0) + 1
    assert set(counts.keys()) == {"early_visible_threat", "peaceful_macro", "winnable_king"}
    assert min(counts.values()) >= 20


def test_discovery_confirmation_rng_disjointness_enforced() -> None:
    # Overlapping seeds MUST raise RngContaminationError
    with pytest.raises(pilot.RngContaminationError):
        pilot.validate_rng_seed_disjointness((101, 102), (102, 201))

    # Empty seeds MUST raise RngContaminationError
    with pytest.raises(pilot.RngContaminationError):
        pilot.validate_rng_seed_disjointness((), (201, 202))

    # Disjoint seeds pass cleanly
    chk = pilot.validate_rng_seed_disjointness((101, 102), (201, 202))
    assert chk["disjoint_verified"] is True
    assert chk["overlap"] == []


# ============================================================================
# 3. Lucky 30T Branch Rejection & Control Cache Reuse Tests
# ============================================================================
def test_lucky_30t_branch_rejected_on_confirmation_rng_and_cache_reused(tmp_path: Path) -> None:
    positions = pilot.build_64_position_pool(n_positions=3, allow_small_pool=True)
    proposals = pilot.build_32_plan_proposals()[:6]  # fast subset for targeted unit test

    # plan_00 is a LUCKY 30T MIRAGE: beats Arm D huge on discovery RNG (101, 102), FAILS on confirmation (201, 202)!
    # plan_01 is a GENUINE WINNER: beats Arm D on discovery AND reliably wins Official Non-Time on confirmation!
    # plan_02 has a cp_leak on confirmation -> MUST be rejected even if it won!
    exec_calls: List[str] = []

    def _mock_exec(
        pos: dw.StartingPosition,
        plan_key: str,
        runtime_env: Dict[str, str],
        horizon_turns: int,
        rng_seed: int,
        phase_tag: str,
    ) -> dw.PlanRolloutOutcome:
        exec_calls.append(f"{pos.save_id}:{plan_key}:{phase_tag}:{rng_seed}")
        if plan_key == "ordinary":
            return dw.PlanRolloutOutcome(
                save_id=pos.save_id, plan_id=-1, plan_name="ordinary", seed=pos.seed, difficulty=pos.difficulty,
                fork_t=pos.fork_t, end_turn=min(360, pos.fork_t + horizon_turns), official_ended=True,
                won=False, non_time_win=False, victory_type="CUTOFF", alive=True, capital_saved=True,
                science=180.0, bankrupt_turns=10, vts_rank=4, cp_leak=0,
            )
        if plan_key == "plan_00":
            if phase_tag == "discovery":
                # Looks amazing at 30T discovery!
                return dw.PlanRolloutOutcome(
                    save_id=pos.save_id, plan_id=0, plan_name=plan_key, seed=pos.seed, difficulty=pos.difficulty,
                    fork_t=pos.fork_t, end_turn=pos.fork_t + horizon_turns, official_ended=True,
                    won=True, non_time_win=True, victory_type="SCIENCE", alive=True, capital_saved=True,
                    science=450.0, bankrupt_turns=0, vts_rank=1, cp_leak=0,
                )
            # Crashes & gets eliminated on fresh confirmation RNG!
            return dw.PlanRolloutOutcome(
                save_id=pos.save_id, plan_id=0, plan_name=plan_key, seed=pos.seed, difficulty=pos.difficulty,
                fork_t=pos.fork_t, end_turn=pos.fork_t + 40, official_ended=True,
                won=False, non_time_win=False, victory_type="ELIMINATED", alive=False, capital_saved=False,
                science=90.0, bankrupt_turns=25, vts_rank=6, cp_leak=0,
            )
        if plan_key == "plan_01":
            # Genuine winner on BOTH discovery and confirmation!
            return dw.PlanRolloutOutcome(
                save_id=pos.save_id, plan_id=1, plan_name=plan_key, seed=pos.seed, difficulty=pos.difficulty,
                fork_t=pos.fork_t, end_turn=min(320, pos.fork_t + horizon_turns), official_ended=True,
                won=True, non_time_win=True, victory_type="SCIENCE", alive=True, capital_saved=True,
                science=400.0, bankrupt_turns=0, vts_rank=1, cp_leak=0,
            )
        if plan_key == "plan_02":
            # High discovery score, but cp_leak=1 on confirmation -> MUST fail!
            return dw.PlanRolloutOutcome(
                save_id=pos.save_id, plan_id=2, plan_name=plan_key, seed=pos.seed, difficulty=pos.difficulty,
                fork_t=pos.fork_t, end_turn=min(310, pos.fork_t + horizon_turns), official_ended=True,
                won=True, non_time_win=True, victory_type="SCIENCE", alive=True, capital_saved=True,
                science=420.0, bankrupt_turns=0, vts_rank=1, cp_leak=(1 if phase_tag == "confirmation" else 0),
            )
        # Other plans & 4-way arms: tie Arm D
        return dw.PlanRolloutOutcome(
            save_id=pos.save_id, plan_id=9, plan_name=plan_key, seed=pos.seed, difficulty=pos.difficulty,
            fork_t=pos.fork_t, end_turn=min(360, pos.fork_t + horizon_turns), official_ended=True,
            won=False, non_time_win=False, victory_type="CUTOFF", alive=True, capital_saved=True,
            science=180.0, bankrupt_turns=10, vts_rank=4, cp_leak=0,
        )

    cache_dir = tmp_path / "ctrl_cache"
    cfg = pilot.DiscoveryConfig(
        discovery_rng_seeds=(101, 102),
        confirmation_rng_seeds=(201, 202),
        top_k_confirm=3,
        n_random_audit=1,
    )
    res1 = pilot.run_discovery_and_confirmation(
        positions,
        proposals,
        executor=_mock_exec,
        config=cfg,
        control_cache_dir=cache_dir,
    )
    h1 = res1["headline_1_discovery"]
    assert h1["n_independent_maps"] == 3
    assert h1["n_maps_any_plan_confirmed_beat_arm_d"] == 3  # plan_01 genuinely confirmed!
    assert h1["lucky_30t_branches_rejected"] >= 3  # plan_00 rejected on every position!

    for rec in res1["position_records"]:
        # Lucky 30T plan_00 MUST be rejected!
        p00 = rec.plan_trials["plan_00"]
        assert p00.discovery_beat_arm_d is True
        assert p00.confirmed_run is True
        assert p00.confirmed_beats_arm_d is False
        assert p00.rejected_lucky_30t is True
        # Genuine plan_01 MUST pass!
        p01 = rec.plan_trials["plan_01"]
        assert p01.confirmed_beats_arm_d is True
        assert p01.rejected_lucky_30t is False
        # Leaky plan_02 MUST be rejected!
        p02 = rec.plan_trials["plan_02"]
        assert p02.confirmed_beats_arm_d is False
        assert p02.cp_leak_total > 0

    # Re-running with same control_cache_dir MUST hit disk cache for all Arm D controls (0 new Arm D calls!)
    exec_calls.clear()
    res2 = pilot.run_discovery_and_confirmation(
        positions,
        proposals,
        executor=_mock_exec,
        config=cfg,
        control_cache_dir=cache_dir,
    )
    assert res2["budget"]["control_cache_hits"] == 3 * (2 + 2)  # 3 positions x (2 disc + 2 conf) Arm D controls cached
    assert not any(":ordinary:" in c for c in exec_calls)


# ============================================================================
# 4. FoW Pre-Rollout Recognition + Map Leakage Guard + Headline #1/#2/#3 Tests
# ============================================================================
def test_fow_recognition_enforces_map_holdout_and_computes_exact_headlines(tmp_path: Path) -> None:
    positions = pilot.build_64_position_pool(n_positions=12, allow_small_pool=True)
    proposals = pilot.build_32_plan_proposals()
    executor = pilot.make_dry_run_native_executor(proposals)
    cfg = pilot.DiscoveryConfig(
        discovery_rng_seeds=(101, 102),
        confirmation_rng_seeds=(201, 202),
        top_k_confirm=2,
        n_random_audit=1,
    )
    disc = pilot.run_discovery_and_confirmation(
        positions,
        proposals,
        executor=executor,
        config=cfg,
        control_cache_dir=tmp_path / "cache",
    )
    recs = disc["position_records"]

    # Map leakage MUST raise MapLeakageError when any map crosses train/eval split!
    leaked_key = recs[0].map_group_key
    with pytest.raises(pilot.MapLeakageError):
        pilot.evaluate_fow_plan_recognition(
            recs,
            train_map_groups=[r.map_group_key for r in recs[:8]],
            eval_map_groups=[leaked_key] + [r.map_group_key for r in recs[8:]],
        )

    # Outcome leakage into pre-rollout features MUST raise FoWIntegrityError!
    with pytest.raises(pilot.FoWIntegrityError):
        pilot._sanitize_fow_features({"temp": 0.25, "confirmed_delta": 1.5})

    # Clean zero-leakage FoW recognition using default zero-torch train-split ridge scorer
    h2 = pilot.evaluate_fow_plan_recognition(recs, eval_fraction=0.25, split_seed=42)
    assert h2["zero_map_leakage_verified"] is True
    assert h2["n_train_maps"] + h2["n_eval_maps"] == 12
    assert h2["n_eval_maps"] == 3
    assert set(map(tuple, h2["train_map_groups"])).isdisjoint(set(map(tuple, h2["eval_map_groups"])))
    assert 0 <= h2["n_eval_maps_chosen_beat_arm_d"] <= h2["n_eval_maps"]

    # Pluggable custom Seat-0 FoW scorer receiving strictly outcome-blind FoWPlanCandidateInput
    seen_inputs: List[pilot.FoWPlanCandidateInput] = []

    def _blind_fow_scorer(cand: pilot.FoWPlanCandidateInput) -> float:
        seen_inputs.append(cand)
        # Verify strictly zero forbidden outcome keys present
        assert set(cand.fow_features.keys()).isdisjoint(pilot.FORBIDDEN_PRE_ROLLOUT_KEYS)
        f = cand.fow_features
        if f["bucket_threat"] > 0.5:
            return 2.0 * f["has_coord_defense"] + 1.0 * f["has_sub_diplomacy"]
        if f["bucket_peaceful"] > 0.5:
            return 2.0 * f["has_macro_sci"] - 1.0 * f["has_sub_unit_order"]
        return 2.0 * f["has_macro_sci"] + 1.0 * f["has_sub_diplomacy"]

    h2_custom = pilot.evaluate_fow_plan_recognition(
        recs, eval_fraction=0.25, split_seed=42, scorer_fn=_blind_fow_scorer
    )
    assert h2_custom["scorer_kind"] == "custom_fow_scorer"
    assert len(seen_inputs) == 3 * (32 + 1)  # 3 held-out maps x (32 plans + Arm D ordinary)
    assert h2_custom["n_eval_maps_chosen_beat_arm_d"] >= 1

    # Confirmed discovery `.npz` packaging + RL train command wiring + Turn-0 Transfer (Headline #3)
    train_groups = [tuple(k) for k in h2["train_map_groups"]]
    pairs = pilot.harvest_confirmed_contrastive_pairs(recs, allowed_map_groups=train_groups)
    assert len(pairs) > 0
    npz_path = tmp_path / "confirmed.npz"
    npz_stats = pilot.package_confirmed_discovery_to_rl_npz(pairs, npz_path)
    assert npz_path.is_file()
    assert npz_stats["n_samples"] > 0
    with np.load(npz_path, allow_pickle=False) as z:
        for req_k in ("cf_score", "cf_group_id", "official_outcome", "cap_risk_20t_label", "cap_risk_20t_valid"):
            assert req_k in z.files

    tcmd = pilot.build_pilot_train_cmd(
        init_cvfc=pilot.DEFAULT_ARM_D_CHECKPOINT,
        rl_batch=str(npz_path),
        out_cvfc=str(tmp_path / "out.cvfc"),
        metrics_json=str(tmp_path / "m.json"),
        metrics_jsonl=str(tmp_path / "m.jsonl"),
        cf_rank_coef=0.35,
        cap_risk_aux_coef=0.25,
    )
    assert "--cf-rank-coef" in tcmd
    assert "--adaptive-kl" in tcmd
    assert "--cap-risk-aux-coef" in tcmd
    assert tcmd[tcmd.index("--cap-risk-aux-coef") + 1] == "0.2500"

    ecmd = pilot.build_pilot_turn0_eval_cmd(checkpoint=str(tmp_path / "out.cvfc"))
    assert "--strict-zero-leak" in ecmd
    assert "899101" in ecmd
    assert "360" in ecmd

    # Headline #3 Turn-0 transfer strictly separates Non-Time, Time, and T360 Cutoffs
    chall_rows, champ_rows = pilot.make_dry_run_turn0_rows()
    h3 = pilot.analyze_turn0_transfer(chall_rows, champ_rows)
    assert h3["n_paired_total"] == 72
    assert h3["cp_leak_zero"] is True
    assert h3["non_time_n01"] == 8
    assert h3["non_time_n10"] == 0
    assert h3["official_n01"] > 0
    assert "time_n01" in h3 and "time_n10" in h3
    assert "challenger_unfinished_t360" in h3 and "champion_unfinished_t360" in h3

    # Any cp_leak > 0 on Turn-0 eval MUST fail cp_leak_zero & single-seed gate!
    leaky_chall = [dict(r) for r in chall_rows]
    leaky_chall[0]["cp_leak"] = 1
    h3_leaky = pilot.analyze_turn0_transfer(leaky_chall, champ_rows)
    assert h3_leaky["cp_leak_zero"] is False
    assert h3_leaky["passed_single_seed_gate"] is False


# ============================================================================
# 5. Budget Cap Enforcement ($6.00) & CLI End-to-End Tests
# ============================================================================
def test_budget_cap_enforcement_default_within_3_to_6_usd_and_blocks_overspend() -> None:
    proj = pilot.project_pilot_budget(
        n_positions=64,
        n_plans=32,
        n_discovery_seeds=2,
        top_k_confirm=2,
        n_random_audit=1,
        n_confirmation_seeds=2,
        n_turn0_eval_games=144,
        max_budget_usd=6.00,
    )
    assert proj["within_budget_cap"] is True
    assert 2.50 <= proj["total_usd"] <= 6.00
    assert 0.30 <= proj["discovery_usd"] <= 0.60  # ~$0.39-$0.44 native 30T discovery

    # Trying to run past the $6.00 cap MUST raise BudgetCapExceededError
    with pytest.raises(pilot.BudgetCapExceededError):
        pilot.project_pilot_budget(
            n_positions=256,
            n_plans=32,
            n_discovery_seeds=4,
            top_k_confirm=8,
            n_confirmation_seeds=4,
            n_turn0_eval_games=288,
            max_budget_usd=6.00,
        )

    # Direct tracker enforcement
    tr = pilot.PilotBudgetTracker(max_budget_usd=1.00)
    tr.charge_train(0.60)
    with pytest.raises(pilot.BudgetCapExceededError):
        tr.charge_train(0.50)


def test_cli_plan_dry_run_and_analyze_end_to_end_zero_torch(tmp_path: Path) -> None:
    # 1. `plan` subcommand (full 64-position projection)
    plan_dir = tmp_path / "plan_out"
    rc_plan = pilot.main(["plan", "--out-dir", str(plan_dir), "--max-budget-usd", "6.00"])
    assert rc_plan == 0
    plan_json = json.loads((plan_dir / "pilot_plan.json").read_text(encoding="utf-8"))
    assert plan_json["n_positions"] == 64
    assert plan_json["n_plans"] == 32
    assert plan_json["projected_budget"]["within_budget_cap"] is True
    assert plan_json["projected_budget"]["total_usd"] <= 6.00

    # 2. `--dry-run` end-to-end (small 12-map pool for sub-second test speed)
    dry_dir = tmp_path / "dry_out"
    rc_dry = pilot.main(
        [
            "--dry-run",
            "--out-dir",
            str(dry_dir),
            "--n-positions",
            "12",
            "--allow-small-pool",
            "--max-budget-usd",
            "6.00",
        ]
    )
    assert rc_dry == 0
    md_path = dry_dir / "pilot_3number_report.md"
    js_path = dry_dir / "pilot_3number_report.json"
    assert md_path.is_file()
    assert js_path.is_file()
    md_text = md_path.read_text(encoding="utf-8")
    assert "#1 Discovery" in md_text
    assert "#2 Recognition" in md_text
    assert "#3 Turn-0 Transfer" in md_text
    assert "4-Way Defense Benchmark Execution Verification" in md_text
    assert "Total Pilot Spend" in md_text

    rep = json.loads(js_path.read_text(encoding="utf-8"))
    assert rep["four_way_execution_verification"]["all_passed"] is True
    assert rep["headline_1_discovery"]["n_independent_maps"] == 12
    assert rep["headline_2_recognition"]["zero_map_leakage_verified"] is True
    assert rep["headline_3_turn0_transfer"]["cp_leak_zero"] is True
    assert rep["budget"]["within_budget_cap"] is True

    # 3. `analyze` subcommand re-renders markdown cleanly from saved JSON
    ana_dir = tmp_path / "ana_out"
    rc_ana = pilot.main(["analyze", "--report-json", str(js_path), "--out-dir", str(ana_dir)])
    assert rc_ana == 0
    assert (ana_dir / "pilot_3number_report.md").is_file()

    # Zero-torch invariant verified across entire test suite
    assert "torch" not in sys.modules
