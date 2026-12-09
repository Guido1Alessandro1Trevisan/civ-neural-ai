"""Comprehensive unit & integration tests for Breakthrough #4 (`scripts/fc_backwards_curriculum.py`).

Proves:
  1. Exact horizon math (`sim_turns = max(1, target_turn - save_t)`) across all 3 stages
     (never overshooting T360/T425, 3x-7x shorter per game than 360T Turn-0).
  2. Exact `ss_parts_added` parsing (rejects World Wonder `GP_HURRY` and `verb 57` move steps,
     accepts true `verb 59` SS parts in both FP32 & FP16 `.fct1`/`.fct1.gz` files).
  3. Strict `MapLeakageError` rejection if any train seed overlaps held-out or
     `898xxx`/`899xxx`/`900xxx` blocked/virgin/sealed ranges (both standalone and in stitcher).
  4. Solvency guard (`delta_bankr <= 0`), strict `cp_leak == 0` gate, Stage O `capital_alive == 1`,
     Stage E strict Non-Time Space Win scoring, and Stage-E -> Stage-M critic value handoff.
  5. Clean stage-balanced stitched `.npz` export (with differing `K` padding & collision-free IDs).
  6. Unconditional Spot VM cleanup in `finally:` even when a shard fails mid-run.
  7. CLI `--dry-run` and `--stitch-only` end-to-end pass with zero cloud VMs.
"""
from __future__ import annotations

import gzip
import json
import os
import stat
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_backwards_curriculum as bc  # noqa: E402
import fc_build_preserve_bank as bm  # noqa: E402
import fc_eval  # noqa: E402
import fc_eval_fleet as fleet  # noqa: E402
import fc_loss_report as loss_rep  # noqa: E402


# ============================================================================
# 1. Exact Horizon Math & Stage Spec Alignment
# ============================================================================
def test_exact_horizon_math_across_all_three_stages_and_anti_overshoot() -> None:
    stages = bc.CURRICULUM_STAGES
    assert tuple(stages.keys()) == ("E", "M", "O")

    # Stage E: T210..T250 -> T320
    st_e = stages["E"]
    assert st_e.name == "endgame_space"
    assert st_e.sim_turns_for(210) == 110
    assert st_e.sim_turns_for(240) == 80
    assert st_e.sim_turns_for(250) == 70
    assert 250 + st_e.sim_turns_for(250) == 320 <= 360
    assert bc.compute_stage_speedup_vs_turn0(250, 320) >= 5.0

    # Stage M: T110..T160 -> T220
    st_m = stages["M"]
    assert st_m.name == "midgame_rationalism"
    assert st_m.sim_turns_for(110) == 110
    assert st_m.sim_turns_for(150) == 70
    assert st_m.sim_turns_for(160) == 60
    assert 160 + st_m.sim_turns_for(160) == 220 <= 360
    assert bc.compute_stage_speedup_vs_turn0(160, 220) == 6.0

    # Stage O: T15..T55 -> T120
    st_o = stages["O"]
    assert st_o.name == "opening_deity_survival"
    assert st_o.sim_turns_for(15) == 105
    assert st_o.sim_turns_for(35) == 85
    assert st_o.sim_turns_for(55) == 65
    assert 55 + st_o.sim_turns_for(55) == 120 <= 360
    assert bc.compute_stage_speedup_vs_turn0(55, 120) >= 5.5

    # Floor edge case: save_t == target_turn -> max(1, 0) == 1 (still <= 360)
    assert bc.compute_sim_turns(320, 320) == 1
    assert bc.compute_sim_turns(220, 220) == 1

    # Strict anti-overshoot guards: never allow target_turn > 360 (e.g. T425!) or save_t >= 360
    with pytest.raises(bc.HorizonMathError):
        bc.compute_sim_turns(250, 425)
    with pytest.raises(bc.HorizonMathError):
        bc.compute_sim_turns(250, 361)
    with pytest.raises(bc.HorizonMathError):
        bc.compute_sim_turns(360, 360)
    with pytest.raises(bc.HorizonMathError):
        bc.compute_sim_turns(-5, 120)


def test_stage_subsystem_masks_and_v22_env_controls() -> None:
    # Verify exact C++ CivFullControlCore.h bitmasks
    assert bc.CURRICULUM_STAGES["E"].focus_sub_mask == (
        (1 << bc.SUB_RESEARCH)
        | (1 << bc.SUB_CITY_PRODUCTION)
        | (1 << bc.SUB_CITY_CITIZENS)
        | (1 << bc.SUB_GREAT_PEOPLE)
    )
    assert bc.CURRICULUM_STAGES["M"].focus_sub_mask == (
        (1 << bc.SUB_CITY_PRODUCTION)
        | (1 << bc.SUB_CITY_CITIZENS)
        | (1 << bc.SUB_POLICY_CIVICS)
        | (1 << bc.SUB_GREAT_PEOPLE)
    )
    assert bc.CURRICULUM_STAGES["O"].focus_sub_mask == (
        (1 << bc.SUB_RESEARCH)
        | (1 << bc.SUB_CITY_PRODUCTION)
        | (1 << bc.SUB_CITY_PURCHASE)
        | (1 << bc.SUB_MILITARY_OP)
        | (1 << bc.SUB_UNIT_ORDER)
    )

    pos = bc.build_stage_positions(bc.CURRICULUM_STAGES["E"], n_positions=2, seed_start=892001)[0]
    plan = bc.CURRICULUM_STAGES["E"].plans[2]
    env, _fc_seed, p_start, p_end = bc.build_stage_runtime_env(pos, plan, checkpoint=bc.DEFAULT_CHECKPOINT, rng_seed=101)
    assert env[bc.ENV_PLAN_START_TURN] == str(p_start)
    assert env[bc.ENV_PLAN_END_TURN] == str(p_end)
    assert int(env[bc.ENV_PLAN_SUB_MASK]) == plan.sub_mask
    assert env[bc.ENV_PLAN_BIAS] == "none"
    assert env["CIV5_FC_STRICT_AUDIT"] == "1"
    assert env["CIV5_FULL_CONTROL_MASK"] == "1"

    # Cheat env key MUST raise CurriculumIntegrityError
    bad_env = dict(env)
    bad_env["CIV5_FC_TEACHER_MASK"] = "1"
    with pytest.raises(bc.CurriculumIntegrityError):
        bc.verify_curriculum_fow_env(bad_env)


# ============================================================================
# 2. Exact `ss_parts_added` Parsing (`.fct1` Binary FP32 & FP16 + .gz)
# ============================================================================
def _make_gp_decision(
    turn: int,
    verb: int,
    f0: float,
    f2: float,
    f12: float,
    *,
    sub_id: int = bc.SUB_GREAT_PEOPLE,
    seat: int = 0,
) -> loss_rep.FCT1DecisionFrame:
    cand_feat = np.zeros((2, loss_rep.D_CAND_IN), dtype=np.float32)
    cand_feat[1, 0] = f0
    cand_feat[1, 2] = f2
    cand_feat[1, 12] = f12
    cand_verb = np.array([2, verb], dtype=np.uint8)
    cand_ptr = np.array([0, 1], dtype=np.int8)
    cand_rel_qr = np.zeros((2, 2), dtype=np.int16)
    return loss_rep.FCT1DecisionFrame(
        turn=turn,
        seat=seat,
        sub_id=sub_id,
        is_teacher=False,
        origin_code=1,
        num_cands=2,
        world_epoch_id=1,
        act_qr=np.array([10, 10], dtype=np.int16),
        chosen_idx=1,
        log_prob=-0.2,
        value_est=0.5,
        act_feat=np.zeros((loss_rep.D_ACT_IN,), dtype=np.float32),
        cand_verb=cand_verb,
        cand_ptr=cand_ptr,
        cand_rel_qr=cand_rel_qr,
        cand_feat=cand_feat,
    )


@pytest.mark.parametrize(
    ("feat_dtype", "suffix"),
    [
        (loss_rep.CPP_FCT1_DTYPE_FP32, ".fct1"),
        (loss_rep.CPP_FCT1_DTYPE_FP16, ".fct1.gz"),
    ],
)
def test_exact_ss_parts_added_parsing_rejects_wonder_hurry_and_verb57(
    tmp_path: Path,
    feat_dtype: int,
    suffix: str,
) -> None:
    # Unit predicate checks
    assert bc.is_true_ss_part_added_candidate(59, 4.0, 3.0, 1.0) is True
    assert bc.is_true_ss_part_added_candidate(59, 3.9, 2.9, 0.76) is True
    assert bc.is_true_ss_part_added_candidate(59, 4.15, 3.15, 1.0) is True
    # World Wonder GP_HURRY (verb 59, f0=9.8, f2=4.0, f12=1.0) -> REJECTED!
    assert bc.is_true_ss_part_added_candidate(59, 9.8, 4.0, 1.0) is False
    # GP_SPACESHIP_TO_CAPITAL move step (verb 57, f0=3.8, f2=2.8, f12=1.0) -> REJECTED!
    assert bc.is_true_ss_part_added_candidate(57, 3.8, 2.8, 1.0) is False
    assert bc.is_true_ss_part_added_candidate(57, 4.0, 3.0, 1.0) is False
    # Low f12 non-SS action -> REJECTED!
    assert bc.is_true_ss_part_added_candidate(59, 4.0, 3.0, 0.50) is False

    # Full binary `.fct1` / `.fct1.gz` roundtrip
    world = loss_rep.FCT1WorldFrame(
        world_epoch_id=1,
        turn=240,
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
    decisions = [
        # Apollo offered & picked in SUB_CITY_PRODUCTION (verb 6, f12=1.0)
        _make_gp_decision(242, verb=6, f0=1.0, f2=1.0, f12=1.0, sub_id=bc.SUB_CITY_PRODUCTION),
        # SS part offered & picked in SUB_CITY_PRODUCTION (verb 4, f12=1.0)
        _make_gp_decision(255, verb=4, f0=1.0, f2=1.0, f12=1.0, sub_id=bc.SUB_CITY_PRODUCTION),
        # 1. World Wonder GP_HURRY (MUST BE REJECTED!)
        _make_gp_decision(260, verb=59, f0=9.8, f2=4.0, f12=1.0, sub_id=bc.SUB_GREAT_PEOPLE),
        # 2. GP_SPACESHIP_TO_CAPITAL move step verb 57 (MUST BE REJECTED!)
        _make_gp_decision(262, verb=57, f0=3.8, f2=2.8, f12=1.0, sub_id=bc.SUB_GREAT_PEOPLE),
        # 3. Another verb 57 with f0=4.0, f2=3.0 (MUST STILL BE REJECTED!)
        _make_gp_decision(263, verb=57, f0=4.0, f2=3.0, f12=1.0, sub_id=bc.SUB_GREAT_PEOPLE),
        # 4. Seat 1 true verb 59 (wrong seat -> MUST BE IGNORED!)
        _make_gp_decision(264, verb=59, f0=4.0, f2=3.0, f12=1.0, sub_id=bc.SUB_GREAT_PEOPLE, seat=1),
        # 5. Three TRUE Seat-0 verb 59 SS part additions (MUST BE ACCEPTED!)
        _make_gp_decision(265, verb=59, f0=4.0, f2=3.0, f12=1.0, sub_id=bc.SUB_GREAT_PEOPLE),
        _make_gp_decision(272, verb=59, f0=3.95, f2=3.05, f12=0.95, sub_id=bc.SUB_GREAT_PEOPLE),
        _make_gp_decision(280, verb=59, f0=4.10, f2=2.95, f12=0.80, sub_id=bc.SUB_GREAT_PEOPLE),
    ]
    fct1_p = tmp_path / f"space_test{suffix}"
    loss_rep.write_fct1_stream(fct1_p, [world], decisions, [], feat_dtype=feat_dtype)

    parsed = bc.parse_fct1_space_funnel_strict(fct1_p, seat=0)
    assert parsed["rocketry_turn"] == 242
    assert parsed["apollo_picked"] == 1
    assert parsed["apollo_done_turn"] == 255
    assert parsed["ss_parts_picked"] == 1
    assert parsed["ss_parts_added"] == 3
    assert parsed["ss_parts_added_raw"] == 3
    assert parsed["rejected_non_ss_gp_actions"] == 3

    in_mem = bc.count_ss_parts_added_from_decisions(decisions, seat=0)
    assert in_mem == {
        "ss_parts_added": 3,
        "ss_parts_added_raw": 3,
        "rejected_non_ss_gp_actions": 3,
    }


# ============================================================================
# 3. Strict `MapLeakageError` Rejection (Held-Out + 898xxx / 899xxx / 900xxx)
# ============================================================================
@pytest.mark.parametrize(
    "leaked_seed",
    [
        898001,  # Blocked / contaminated 898xxx
        898555,  # Mid 898xxx
        899101,  # Virgin Turn-0 eval 899xxx
        899999,  # Upper edge 899xxx
        900001,  # Sealed Deity 900xxx
        900036,  # Sealed Deity 900xxx
    ],
)
def test_map_leakage_error_on_blocked_virgin_and_sealed_ranges(leaked_seed: int) -> None:
    with pytest.raises(bc.MapLeakageError):
        bc.validate_map_seed_disjointness([892001, 892002, leaked_seed])


def test_map_leakage_error_on_held_out_overlap_and_in_stitcher(tmp_path: Path) -> None:
    # Direct held-out overlap
    with pytest.raises(bc.MapLeakageError):
        bc.validate_map_seed_disjointness([892001, 892002, 892003], held_out_seeds=[892003, 895001])

    # Clean non-overlapping seeds pass
    rep = bc.validate_map_seed_disjointness([892001, 892002], held_out_seeds=[895001, 895002])
    assert rep["disjoint_verified"] is True
    assert rep["overlap_count"] == 0

    # Stitcher MUST raise MapLeakageError if a stage `.npz` contains a held-out OR 899xxx/900xxx seed
    summary = bc.run_backwards_curriculum(
        stages=("E", "M"),
        out_dir=tmp_path / "clean_run",
        dry_run=True,
        positions_per_stage=3,
        rng_seeds=(101,),
    )
    e_npz = Path(summary["stages"]["E"]["npz"]["path"])
    m_npz = Path(summary["stages"]["M"]["npz"]["path"])

    # Leak a held-out seed from E
    with np.load(e_npz, allow_pickle=False) as z:
        e_seeds = sorted({int(s) for s in z["seed"].tolist()})
    with pytest.raises(bc.MapLeakageError):
        bc.stitch_curriculum_batches(
            {"E": e_npz, "M": m_npz},
            tmp_path / "should_fail_heldout.npz",
            held_out_seeds=[e_seeds[0]],
        )

    # Corrupt a copy of M `.npz` with a sealed 900012 seed -> MUST raise MapLeakageError!
    corrupt_m = tmp_path / "corrupt_sealed_m.npz"
    with np.load(m_npz, allow_pickle=False) as z:
        arrs = {k: z[k].copy() for k in z.files}
    arrs["seed"][0] = 900012
    np.savez_compressed(corrupt_m, **arrs)
    with pytest.raises(bc.MapLeakageError):
        bc.stitch_curriculum_batches({"E": e_npz, "M": corrupt_m}, tmp_path / "should_fail_sealed.npz")

    # Corrupt with virgin 899105 seed -> MUST raise MapLeakageError!
    corrupt_v = tmp_path / "corrupt_virgin_m.npz"
    arrs["seed"][0] = 899105
    np.savez_compressed(corrupt_v, **arrs)
    with pytest.raises(bc.MapLeakageError):
        bc.stitch_curriculum_batches({"E": e_npz, "M": corrupt_v}, tmp_path / "should_fail_virgin.npz")


# ============================================================================
# 4. Solvency Guard, `cp_leak == 0` Gate, Survival Gate, & Stage-E Critic Handoff
# ============================================================================
def test_solvency_guard_cp_leak_zero_survival_and_stage_e_critic_handoff(tmp_path: Path) -> None:
    st_e = bc.CURRICULUM_STAGES["E"]
    st_m = bc.CURRICULUM_STAGES["M"]
    st_o = bc.CURRICULUM_STAGES["O"]

    base_e = bc.CurriculumRolloutOutcome(
        stage_code="E",
        save_id="e_s1",
        seed=892001,
        map_name="Pangaea.lua",
        difficulty="king",
        save_t=240,
        target_turn=320,
        sim_turns=80,
        end_turn=320,
        plan_id=0,
        plan_name="baseline",
        is_baseline=True,
        rng_seed=101,
        bankrupt_turns=3,
        science=550.0,
        apollo_done_turn=265,
        ss_parts_added=3,
    )
    # 1. Clean Space Non-Time Win with delta_bankr <= 0 -> ACCEPTED!
    win_e = bc.CurriculumRolloutOutcome(
        stage_code="E",
        save_id="e_s1",
        seed=892001,
        map_name="Pangaea.lua",
        difficulty="king",
        save_t=240,
        target_turn=320,
        sim_turns=80,
        end_turn=304,
        plan_id=1,
        plan_name="e_apollo_ss_prod_gp",
        is_baseline=False,
        rng_seed=101,
        won=True,
        non_time_win=True,
        victory_type="SPACE",
        bankrupt_turns=2,
        science=690.0,
        apollo_done_turn=255,
        ss_parts_added=6,
    )
    ev_ok = bc.evaluate_candidate_vs_baseline(st_e, win_e, base_e)
    assert ev_ok.accepted is True
    assert ev_ok.delta_bankr == -1.0
    assert ev_ok.cp_leak_sum == 0

    # Time-only win MUST score strictly lower than Space Non-Time Win
    time_win_e = bc.CurriculumRolloutOutcome(**{**win_e.__dict__, "non_time_win": False, "victory_type": "TIME", "ss_parts_added": 2})
    assert bc.score_stage_outcome(st_e, win_e) > bc.score_stage_outcome(st_e, time_win_e) + 2.5

    # 2. Insolvent candidate (delta_bankr = +2 > 0) -> REJECTED by solvency guard!
    insolvent_e = bc.CurriculumRolloutOutcome(**{**win_e.__dict__, "bankrupt_turns": 5})
    ev_insolv = bc.evaluate_candidate_vs_baseline(st_e, insolvent_e, base_e)
    assert ev_insolv.accepted is False
    assert any("solvency_guard_failed" in r for r in ev_insolv.rejection_reasons)

    # 3. `cp_leak != 0` candidate -> REJECTED + Stage Gate FAILS!
    leaky_e = bc.CurriculumRolloutOutcome(**{**win_e.__dict__, "cp_leak": 1})
    ev_leak = bc.evaluate_candidate_vs_baseline(st_e, leaky_e, base_e)
    assert ev_leak.accepted is False
    assert any("cp_leak_nonzero" in r for r in ev_leak.rejection_reasons)
    gate_leak, _ = bc.evaluate_stage_gate(st_e, [base_e, leaky_e])
    assert gate_leak["passed"] is False
    assert gate_leak["cp_leak_total"] == 1

    # 4. Stage O: `capital_alive == 0` -> REJECTED!
    base_o = bc.CurriculumRolloutOutcome(
        stage_code="O",
        save_id="o_s1",
        seed=894001,
        map_name="Pangaea.lua",
        difficulty="deity",
        save_t=30,
        target_turn=120,
        sim_turns=90,
        end_turn=120,
        plan_id=0,
        plan_name="baseline",
        is_baseline=True,
        rng_seed=101,
        alive=False,
        capital_alive=0,
        cities=0,
        bankrupt_turns=4,
    )
    dead_cap_o = bc.CurriculumRolloutOutcome(
        stage_code="O",
        save_id="o_s1",
        seed=894001,
        map_name="Pangaea.lua",
        difficulty="deity",
        save_t=30,
        target_turn=120,
        sim_turns=90,
        end_turn=120,
        plan_id=1,
        plan_name="o_deity_defense_coord",
        is_baseline=False,
        rng_seed=101,
        alive=True,
        capital_alive=0,
        cities=2,
        bankrupt_turns=1,
    )
    ev_dead_o = bc.evaluate_candidate_vs_baseline(st_o, dead_cap_o, base_o)
    assert ev_dead_o.accepted is False
    assert any("capital_not_alive" in r for r in ev_dead_o.rejection_reasons)

    # 5. Stage-E critic handoff fits cleanly and scores high-science solvent T220 higher than low-science
    critic = bc.StageECriticHandoff()
    fit_info = critic.fit_from_stage_e([base_e, win_e, base_e, win_e])
    assert fit_info["fitted"] is True
    low_m = bc.CurriculumRolloutOutcome(
        stage_code="M", save_id="m1", seed=893001, map_name="Pangaea.lua", difficulty="king",
        save_t=140, target_turn=220, sim_turns=80, end_turn=220, plan_id=0, plan_name="baseline",
        is_baseline=True, rng_seed=101, science=180.0, techs=38, cities=3, pop=35, production=80.0, bankrupt_turns=6,
    )
    high_m = bc.CurriculumRolloutOutcome(
        stage_code="M", save_id="m1", seed=893001, map_name="Pangaea.lua", difficulty="king",
        save_t=140, target_turn=220, sim_turns=80, end_turn=220, plan_id=1, plan_name="m_full_midgame_handoff",
        is_baseline=False, rng_seed=101, science=460.0, techs=54, cities=4, pop=78, production=185.0, bankrupt_turns=0,
    )
    assert critic.predict(high_m) > critic.predict(low_m)
    assert bc.score_stage_outcome(st_m, high_m, stage_e_critic_value=critic.predict(high_m)) > bc.score_stage_outcome(
        st_m, low_m, stage_e_critic_value=critic.predict(low_m)
    )


# ============================================================================
# 5. Stitcher Stage-Balance, Differing-K Padding, & Integrity Rejection
# ============================================================================
def test_stitcher_stage_balance_padding_and_integrity_guards(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)

    def _write_stage_npz(path: Path, stage_id: int, n_samples: int, k_cands: int, seed_base: int, cp_leak_val: int = 0, delta_bankr_val: float = 0.0) -> Path:
        recs = [
            bc.make_synthetic_decision_record(
                rng=rng,
                seed=seed_base + (i // 4),
                turn=100 + i,
                sub_id=bc.SUB_CITY_PRODUCTION,
                ret=0.4,
                diff_id=1,
                num_cands=k_cands,
            )
            for i in range(n_samples)
        ]
        np.savez_compressed(
            path,
            world_feat=np.stack([r["w"]["world_feat"] for r in recs]),
            world_type=np.stack([r["w"]["world_type"] for r in recs]),
            world_mask=np.stack([r["w"]["world_mask"] for r in recs]),
            world_hex_qr=np.stack([r["w"]["world_hex_qr"] for r in recs]),
            world_rel_packed=np.stack([r["w"]["world_rel_packed"] for r in recs]),
            mem_prev=np.stack([r["w"]["mem_prev"] for r in recs]),
            act_feat=np.stack([r["act_feat"] for r in recs]),
            act_qr=np.stack([r["act_qr"] for r in recs]),
            sub_id=np.array([r["sub_id"] for r in recs], dtype=np.uint8),
            cand_feat=np.stack([r["cand_feat"] for r in recs]),
            cand_verb=np.stack([r["cand_verb"] for r in recs]),
            cand_ptr=np.stack([r["cand_ptr"] for r in recs]),
            cand_rel_qr=np.stack([r["cand_rel_qr"] for r in recs]),
            cand_mask=np.ones((n_samples, k_cands), dtype=np.bool_),
            chosen_idx=np.array([r["chosen_idx"] for r in recs], dtype=np.int16),
            old_logp=np.array([r["old_logp"] for r in recs], dtype=np.float32),
            returns=np.array([r["ret"] for r in recs], dtype=np.float32),
            map_w=np.full((n_samples,), 80, dtype=np.int16),
            seed=np.array([r["seed"] for r in recs], dtype=np.int32),
            turn=np.array([r["turn"] for r in recs], dtype=np.int16),
            diff_id=np.full((n_samples,), 1, dtype=np.uint8),
            stage_id=np.full((n_samples,), stage_id, dtype=np.uint8),
            cp_leak=np.full((n_samples,), cp_leak_val, dtype=np.int32),
            delta_bankr=np.full((n_samples,), delta_bankr_val, dtype=np.float32),
            solvency_passed=np.full((n_samples,), delta_bankr_val <= 0.0, dtype=np.bool_),
        )
        return path

    # Deliberately imbalanced counts (12 vs 36 vs 24) and differing K (3 vs 6 vs 4)
    p_e = _write_stage_npz(tmp_path / "e.npz", 0, 12, k_cands=3, seed_base=892101)
    p_m = _write_stage_npz(tmp_path / "m.npz", 1, 36, k_cands=6, seed_base=893101)
    p_o = _write_stage_npz(tmp_path / "o.npz", 2, 24, k_cands=4, seed_base=894101)

    stitched_p = tmp_path / "stitched.npz"
    manifest = bc.stitch_curriculum_batches(
        {"E": p_e, "M": p_m, "O": p_o},
        stitched_p,
        stage_weights={"E": 0.40, "M": 0.35, "O": 0.25},
        held_out_seeds=[895001, 895002],
    )
    assert manifest["total_samples"] == 72
    assert manifest["max_k"] == 6
    assert manifest["cp_leak_verified_zero"] is True
    assert manifest["solvency_verified"] is True
    assert manifest["disjointness"]["disjoint_verified"] is True
    assert Path(manifest["manifest_path"]).is_file()

    with np.load(stitched_p, allow_pickle=False) as z:
        for req_k in bc.BASE_NPZ_KEYS:
            assert req_k in z.files
        for extra_k in (
            "cf_score",
            "cf_group_id",
            "official_outcome",
            "decision_id",
            "save_turn",
            "plan_id",
            "stage_id",
            "sample_weight",
            "cp_leak",
            "delta_bankr",
            "solvency_passed",
            "cap_risk_20t_label",
            "cap_risk_20t_valid",
        ):
            assert extra_k in z.files
        assert z["cand_feat"].shape == (72, 6, 16)
        assert np.all(z["cp_leak"] == 0)
        assert np.all(z["solvency_passed"])
        assert np.unique(z["decision_id"]).size == 72
        # Stage-balanced sample weights: mean == 1.0 & exact target shares
        sw = z["sample_weight"].astype(np.float64)
        sid = z["stage_id"]
        assert abs(float(sw.mean()) - 1.0) < 1e-4
        assert abs(float(sw[sid == 0].sum() / sw.sum()) - 0.40) < 1e-4
        assert abs(float(sw[sid == 1].sum() / sw.sum()) - 0.35) < 1e-4
        assert abs(float(sw[sid == 2].sum() / sw.sum()) - 0.25) < 1e-4
        # Padded slots on Stage E (K=3 -> 6) MUST be masked False and ptr -1
        assert np.all(z["cand_mask"][:12, 3:] == False)  # noqa: E712
        assert np.all(z["cand_ptr"][:12, 3:] == -1)

    # Leaky `.npz` MUST be rejected by stitcher
    p_leaky = _write_stage_npz(tmp_path / "leaky.npz", 0, 8, k_cands=4, seed_base=892501, cp_leak_val=2)
    with pytest.raises(bc.CurriculumIntegrityError):
        bc.stitch_curriculum_batches({"E": p_leaky}, tmp_path / "bad_cp.npz")

    # Insolvent `.npz` MUST be rejected by stitcher
    p_insolv = _write_stage_npz(tmp_path / "insolv.npz", 0, 8, k_cands=4, seed_base=892601, delta_bankr_val=3.0)
    with pytest.raises(bc.CurriculumIntegrityError):
        bc.stitch_curriculum_batches({"E": p_insolv}, tmp_path / "bad_solv.npz")


# ============================================================================
# 6. Unconditional Spot VM Cleanup in `finally:` on Mid-Run Failure
# ============================================================================
def test_unconditional_spot_vm_cleanup_in_finally_on_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stopped_vms: List[tuple] = []

    def _fake_start(name: str, zone: str, **_kwargs: Any) -> Dict[str, Any]:
        return {"name": name, "zone": zone, "ip": "10.0.0.1", "remote_root": "/tmp/fake", "usable": True}

    def _fake_stop(name: str, zone: str) -> None:
        stopped_vms.append((name, zone))

    fake_ckpt = tmp_path / "dummy.cvfc"
    fake_ckpt.write_bytes(b"CVFC_DUMMY")

    monkeypatch.setattr(fleet, "_start_and_prepare_vm", _fake_start)
    monkeypatch.setattr(fleet, "_stop_vm", _fake_stop)

    # Force shard execution to raise midway
    def _boom(self: bc.BackwardsCurriculumSpotRunner, tasks: Sequence[bc.CurriculumRolloutTask]) -> List[Any]:
        raise RuntimeError("Simulated Spot preemption / SSH crash")

    monkeypatch.setattr(bc.BackwardsCurriculumSpotRunner, "__call__", _boom)

    with pytest.raises(RuntimeError, match="Simulated Spot preemption"):
        bc.run_backwards_curriculum(
            stages=("E",),
            out_dir=tmp_path / "live_crash",
            dry_run=False,
            checkpoint=str(fake_ckpt),
            positions_per_stage=2,
            rng_seeds=(101,),
            vms=2,
        )

    expected_vms = list(fleet.DEFAULT_FLEET[:2])
    assert sorted(stopped_vms) == sorted(expected_vms)


# ============================================================================
# 7. CLI `--dry-run` & `--stitch-only` End-to-End Validation
# ============================================================================
def test_cli_dry_run_and_stitch_only_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "dry_run_e_m_o"
    rc = bc.main(
        [
            "--dry-run",
            "--stages",
            "E,M,O",
            "--positions-per-stage",
            "6",
            "--rng-seeds",
            "101,102",
            "--vms",
            "3",
            "--held-out-seeds",
            "895001,895002",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    summary_p = out_dir / "curriculum_summary.json"
    assert summary_p.is_file()
    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    assert summary["mode"] == "dry-run"
    assert summary["stages_requested"] == ["E", "M", "O"]
    assert summary["all_gates_passed"] is True
    assert summary["stage_e_critic_handoff"]["fitted"] is True

    for sc in ("E", "M", "O"):
        srep = summary["stages"][sc]
        assert srep["gate"]["passed"] is True
        assert srep["gate"]["cp_leak_total"] == 0
        assert srep["gate"]["accepted_pairs"] >= 1
        assert srep["mean_speedup_vs_360t"] >= 3.0
        assert sum(srep["vm_shard_sizes"]) == srep["n_tasks"]

    stitched = summary["stitched_replay"]
    assert stitched is not None
    stitched_npz = Path(stitched["stitched_npz"])
    assert stitched_npz.is_file()
    assert stitched["total_samples"] > 0
    assert stitched["cp_leak_verified_zero"] is True
    assert stitched["solvency_verified"] is True
    assert stitched["disjointness"]["disjoint_verified"] is True

    # Also validate `--stitch-only` CLI mode directly on the produced stage `.npz` files
    restitched_p = tmp_path / "restitched.npz"
    rc2 = bc.main(
        [
            "--stitch-only",
            "--stage-npz",
            f"E={summary['stages']['E']['npz']['path']}",
            "--stage-npz",
            f"M={summary['stages']['M']['npz']['path']}",
            "--stage-npz",
            f"O={summary['stages']['O']['npz']['path']}",
            "--stage-weights",
            "E=0.4,M=0.35,O=0.25",
            "--held-out-seeds",
            "895001,895002",
            "--stitched-out",
            str(restitched_p),
        ]
    )
    assert rc2 == 0
    assert restitched_p.is_file()


# ============================================================================
# 8. v26_varlen / v26_space_conv Upgrade Tests (Legacy L=64 + Varlen L=128/192)
# ============================================================================
def _pack_rel_2bit(mat: np.ndarray) -> np.ndarray:
    flat = np.asarray(mat, dtype=np.uint8).reshape(-1)
    n_bytes = (flat.size + 3) // 4
    rem = n_bytes * 4 - flat.size
    if rem:
        flat = np.concatenate([flat, np.full((rem,), 3, dtype=np.uint8)])
    flat = flat.reshape(n_bytes, 4)
    return (
        (flat[:, 0] & 0x03)
        | ((flat[:, 1] & 0x03) << 2)
        | ((flat[:, 2] & 0x03) << 4)
        | ((flat[:, 3] & 0x03) << 6)
    ).astype(np.uint8)


def _unpack_rel_2bit(packed: np.ndarray, l_w: int) -> np.ndarray:
    p = np.asarray(packed, dtype=np.uint8).reshape(-1)
    out = np.empty(p.size * 4, dtype=np.uint8)
    out[0::4] = p & 0x03
    out[1::4] = (p >> 2) & 0x03
    out[2::4] = (p >> 4) & 0x03
    out[3::4] = (p >> 6) & 0x03
    return out[: l_w * l_w].reshape(l_w, l_w)


def _write_fct1_binary(
    path: Path,
    *,
    is_varlen: bool,
    world_specs: Sequence[Tuple[int, int, int, bool]],
    decisions: Sequence[Dict[str, Any]],
    fp16: bool = True,
) -> Dict[int, np.ndarray]:
    """Write an exact legacy (`flags=0`) or varlen (`flags=1`) `.fct1` / `.fct1.gz` stream."""
    rng = np.random.default_rng(20261209)
    fdtype = bm.FCT1_DTYPE_FP16 if fp16 else loss_rep.CPP_FCT1_DTYPE_FP32
    f_dt = np.dtype("<f2") if fp16 else np.dtype("<f4")
    flags = bc.FCT1_FLAG_VARLEN_WORLD if is_varlen else 0

    buf = bytearray()
    buf += bm._HDR.pack(bm.FCT1_MAGIC, bm.FCT1_VERSION, bm.D_WORLD_IN, bm.D_CAND_IN, fdtype, flags)

    rel_mats: Dict[int, np.ndarray] = {}
    for w_epoch, l_w, n_act, has_mp in world_specs:
        buf += bm._FTYPE.pack(bm.FCT1_FRAME_WORLD)
        l_byte = l_w if is_varlen else 0
        # Intentionally pass capped uint8 n_act in header; parser must derive active count from mask!
        buf += bm._WMETA.pack(w_epoch, 240, 0, 80, 52, 1, min(255, n_act), 1 if has_mp else 0, l_byte)
        type_id = np.zeros((l_w,), dtype=np.uint8)
        type_id[: min(6, l_w)] = np.arange(min(6, l_w), dtype=np.uint8)
        mask = np.zeros((l_w,), dtype=np.uint8)
        mask[:n_act] = 1
        hex_qr = np.full((l_w, 2), -1, dtype="<i2")
        hex_qr[:n_act, 0] = np.arange(n_act, dtype=np.int16) % 40
        hex_qr[:n_act, 1] = np.arange(n_act, dtype=np.int16) // 40
        rel_mat = np.full((l_w, l_w), 3, dtype=np.uint8)
        rel_mat[:n_act, :n_act] = rng.integers(0, 3, size=(n_act, n_act), dtype=np.uint8)
        rel_mats[w_epoch] = rel_mat
        rel_packed = _pack_rel_2bit(rel_mat)
        feat_act = rng.normal(0.0, 0.3, size=(n_act, bm.D_WORLD_IN)).astype(f_dt)

        buf += type_id.tobytes()
        buf += mask.tobytes()
        buf += hex_qr.tobytes()
        buf += rel_packed.tobytes()
        buf += feat_act.tobytes()
        if has_mp:
            mp_vec = rng.normal(0.0, 0.1, size=(bm.D_MEM + bm.N_PLANS,)).astype(f_dt)
            buf += mp_vec.tobytes()

    for d in decisions:
        k = int(d["k"])
        buf += bm._FTYPE.pack(bm.FCT1_FRAME_DECISION)
        buf += bm._DMETA.pack(
            int(d["turn"]),
            int(d.get("seat", 0)),
            int(d["sub_id"]),
            0,
            1,
            k,
            int(d["w_epoch"]),
            10,
            12,
            int(d["chosen_idx"]),
            0,
            float(d.get("log_prob", -0.5)),
            0.25,
        )
        act_feat = np.zeros((bm.D_ACT_IN,), dtype=f_dt)
        cand_verb = np.asarray(d["cand_verb"], dtype=np.uint8)
        cand_ptr = np.asarray(d["cand_ptr"], dtype=("<i2" if is_varlen else np.int8))
        cand_rel = np.zeros((k, 2), dtype="<i2")
        cand_feat = np.asarray(d["cand_feat"], dtype=f_dt)
        buf += act_feat.tobytes()
        buf += cand_verb.tobytes()
        buf += cand_ptr.tobytes()
        buf += cand_rel.tobytes()
        buf += cand_feat.tobytes()

    if str(path).endswith(".gz"):
        with gzip.open(path, "wb") as fh:
            fh.write(buf)
    else:
        path.write_bytes(buf)
    return rel_mats


def _make_space_funnel_decisions(w_epoch_a: int, w_epoch_b: int, *, high_ptr: int) -> List[Dict[str, Any]]:
    def _dec(turn: int, sub_id: int, verb: int, f0: float, f2: float, f12: float, *, w_epoch: int, seat: int = 0) -> Dict[str, Any]:
        cf = np.zeros((2, bm.D_CAND_IN), dtype=np.float32)
        cf[1, 0] = f0
        cf[1, 2] = f2
        cf[1, 12] = f12
        return {
            "turn": turn,
            "seat": seat,
            "sub_id": sub_id,
            "w_epoch": w_epoch,
            "k": 2,
            "chosen_idx": 1,
            "cand_verb": [2, verb],
            "cand_ptr": [-1, high_ptr],
            "cand_feat": cf,
        }

    return [
        _dec(242, bc.SUB_CITY_PRODUCTION, 6, 1.0, 1.0, 1.0, w_epoch=w_epoch_a),  # Apollo offered & picked
        _dec(255, bc.SUB_CITY_PRODUCTION, 4, 1.0, 1.0, 1.0, w_epoch=w_epoch_a),  # SS part offered & picked
        _dec(260, bc.SUB_GREAT_PEOPLE, 59, 9.8, 4.0, 1.0, w_epoch=w_epoch_b),    # Wonder GP_HURRY (rejected)
        _dec(262, bc.SUB_GREAT_PEOPLE, 57, 3.8, 2.8, 1.0, w_epoch=w_epoch_b),    # Move step verb 57 (rejected)
        _dec(264, bc.SUB_GREAT_PEOPLE, 59, 4.0, 3.0, 1.0, w_epoch=w_epoch_b, seat=1),  # Seat 1 (ignored)
        _dec(266, bc.SUB_GREAT_PEOPLE, 59, 4.0, 3.0, 1.0, w_epoch=w_epoch_b),    # True SS part 1
        _dec(274, bc.SUB_GREAT_PEOPLE, 59, 3.95, 3.05, 0.95, w_epoch=w_epoch_b), # True SS part 2
        _dec(282, bc.SUB_GREAT_PEOPLE, 59, 4.10, 2.95, 0.85, w_epoch=w_epoch_b), # True SS part 3
    ]


@pytest.mark.parametrize(
    ("is_varlen", "world_specs", "high_ptr", "suffix"),
    [
        (False, [(1, 64, 42, True), (2, 64, 50, False)], 41, ".fct1"),
        (True, [(1, 64, 48, True), (2, 128, 118, True)], 115, ".fct1.gz"),
        (True, [(1, 128, 120, True), (2, 192, 188, True)], 185, ".fct1"),
    ],
)
def test_varlen_and_legacy_space_funnel_parsers_match_fc_eval(
    tmp_path: Path,
    is_varlen: bool,
    world_specs: Sequence[Tuple[int, int, int, bool]],
    high_ptr: int,
    suffix: str,
) -> None:
    fct1_p = tmp_path / f"funnel_{'varlen' if is_varlen else 'legacy'}{suffix}"
    decs = _make_space_funnel_decisions(1, 2, high_ptr=high_ptr)
    _write_fct1_binary(fct1_p, is_varlen=is_varlen, world_specs=world_specs, decisions=decs, fp16=True)

    ref = fc_eval.parse_fct1_space_funnel(fct1_p, seat=0)
    strict = bc.parse_fct1_space_funnel_strict(fct1_p, seat=0)

    assert strict["rocketry_turn"] == ref["rocketry_turn"] == 242
    assert strict["apollo_picked"] == ref["apollo_picked"] == 1
    assert strict["apollo_done_turn"] == ref["apollo_done_turn"] == 255
    assert strict["ss_parts_picked"] == ref["ss_parts_picked"] == 1
    assert strict["ss_parts_added"] == ref["ss_parts_added"] == 3
    assert strict["ss_parts_added_raw"] == 3
    assert strict["rejected_non_ss_gp_actions"] == 2

    # Also validate the embedded `parse_fct1_space_strict` inside `_build_remote_runner_script`!
    runner = bc.BackwardsCurriculumSpotRunner(engine_profile="v26_space_conv")
    script = runner._build_remote_runner_script(
        shard_idx=0,
        remote_save_dir=str(tmp_path),
        remote_fct1_dir=str(tmp_path),
        job_payloads=[],
    )
    ns: Dict[str, Any] = {}
    exec(script.split("def run_job(j):")[0], ns)
    rem = ns["parse_fct1_space_strict"](fct1_p)
    assert rem == {
        "apollo_done_turn": 255,
        "ss_parts_picked": 1,
        "ss_parts_added": 3,
        "rejected_non_ss_gp_actions": 2,
    }


def test_varlen_replay_extractor_packer_and_stitcher_l64_and_l128_no_int8_overflow(tmp_path: Path) -> None:
    # Stage E varlen trace with mixed L=64 and L=128 + L=192 (cand_ptr=185 MUST NOT wrap to int8 -71!)
    fct1_e_win = tmp_path / "stage_e_win_varlen.fct1.gz"
    fct1_e_base = tmp_path / "stage_e_base_varlen.fct1"
    rel_win = _write_fct1_binary(
        fct1_e_win,
        is_varlen=True,
        world_specs=[(1, 64, 48, True), (2, 128, 122, True)],
        decisions=_make_space_funnel_decisions(1, 2, high_ptr=120),
        fp16=True,
    )
    rel_base = _write_fct1_binary(
        fct1_e_base,
        is_varlen=True,
        world_specs=[(1, 192, 188, True)],
        decisions=_make_space_funnel_decisions(1, 1, high_ptr=185)[:2],
        fp16=True,
    )

    # Stage O legacy L=64 trace (flags=0, int8 cand_ptr)
    fct1_o_win = tmp_path / "stage_o_win_legacy.fct1"
    fct1_o_base = tmp_path / "stage_o_base_legacy.fct1"
    rel_o = _write_fct1_binary(
        fct1_o_win,
        is_varlen=False,
        world_specs=[(1, 64, 30, False)],
        decisions=_make_space_funnel_decisions(1, 1, high_ptr=28)[:2],
        fp16=False,
    )
    _write_fct1_binary(
        fct1_o_base,
        is_varlen=False,
        world_specs=[(1, 64, 24, False)],
        decisions=_make_space_funnel_decisions(1, 1, high_ptr=20)[:2],
        fp16=True,
    )

    st_e = bc.CURRICULUM_STAGES["E"]
    st_o = bc.CURRICULUM_STAGES["O"]

    base_e = bc.CurriculumRolloutOutcome(
        stage_code="E", save_id="e_v26_1", seed=892701, map_name="Pangaea.lua", difficulty="king",
        save_t=240, target_turn=320, sim_turns=80, end_turn=320, plan_id=0, plan_name="baseline",
        is_baseline=True, rng_seed=101, bankrupt_turns=2, science=560.0, apollo_done_turn=265,
        ss_parts_added=2, fct1_path=str(fct1_e_base), loaded_from_save=True, actual_start_turn=240,
    )
    win_e = bc.CurriculumRolloutOutcome(
        stage_code="E", save_id="e_v26_1", seed=892701, map_name="Pangaea.lua", difficulty="king",
        save_t=240, target_turn=320, sim_turns=80, end_turn=302, plan_id=1, plan_name="e_apollo_ss_prod_gp",
        is_baseline=False, rng_seed=101, won=True, non_time_win=True, victory_type="SPACE",
        bankrupt_turns=1, science=710.0, apollo_done_turn=255, ss_parts_added=6,
        fct1_path=str(fct1_e_win), loaded_from_save=True, actual_start_turn=240,
    )
    ev_e = bc.evaluate_candidate_vs_baseline(st_e, win_e, base_e)
    assert ev_e.accepted is True

    e_npz = tmp_path / "stage_e_varlen.npz"
    meta_e = bc.package_stage_pairs_to_npz(st_e, [ev_e], e_npz)
    assert meta_e["max_world_len"] == 192

    with np.load(e_npz, allow_pickle=False) as z:
        assert "world_len" in z.files
        assert z["world_len"].dtype == np.int16
        assert set(z["world_len"].tolist()) == {64, 128, 192}
        assert z["world_feat"].shape[1:] == (192, bm.D_WORLD_IN)
        assert z["world_rel_packed"].shape[1] == (192 * 192 + 3) // 4
        assert z["cand_ptr"].dtype == np.int16
        # Verify high pointers (120 and 185) survive intact with zero int8 wraparound!
        ptrs = set(z["cand_ptr"].reshape(-1).tolist())
        assert 120 in ptrs
        assert 185 in ptrs
        assert -71 not in ptrs
        # Verify padded L=64 and L=128 relation matrices unpack bit-exactly inside L_max=192!
        idx_64 = int(np.where(z["world_len"] == 64)[0][0])
        idx_128 = int(np.where(z["world_len"] == 128)[0][0])
        idx_192 = int(np.where(z["world_len"] == 192)[0][0])
        unp_64 = _unpack_rel_2bit(z["world_rel_packed"][idx_64], 192)
        np.testing.assert_array_equal(unp_64[:64, :64], rel_win[1])
        assert np.all(unp_64[64:, :] == 3)
        assert np.all(unp_64[:, 64:] == 3)
        unp_128 = _unpack_rel_2bit(z["world_rel_packed"][idx_128], 192)
        np.testing.assert_array_equal(unp_128[:128, :128], rel_win[2])
        assert np.all(unp_128[128:, :] == 3)
        unp_192 = _unpack_rel_2bit(z["world_rel_packed"][idx_192], 192)
        np.testing.assert_array_equal(unp_192, rel_base[1])

    # Now package legacy L=64 Stage O and stitch Stage E (L=192) + Stage O (L=64) together!
    base_o = bc.CurriculumRolloutOutcome(
        stage_code="O", save_id="o_leg_1", seed=894701, map_name="Pangaea.lua", difficulty="deity",
        save_t=30, target_turn=120, sim_turns=90, end_turn=120, plan_id=0, plan_name="baseline",
        is_baseline=True, rng_seed=101, alive=True, capital_alive=1, cities=2, workers=1, science=55.0,
        bankrupt_turns=3, fct1_path=str(fct1_o_base), loaded_from_save=True, actual_start_turn=30,
    )
    win_o = bc.CurriculumRolloutOutcome(
        stage_code="O", save_id="o_leg_1", seed=894701, map_name="Pangaea.lua", difficulty="deity",
        save_t=30, target_turn=120, sim_turns=90, end_turn=120, plan_id=1, plan_name="o_deity_defense_coord",
        is_baseline=False, rng_seed=101, alive=True, capital_alive=1, cities=4, workers=3, science=115.0,
        bankrupt_turns=1, fct1_path=str(fct1_o_win), loaded_from_save=True, actual_start_turn=30,
    )
    ev_o = bc.evaluate_candidate_vs_baseline(st_o, win_o, base_o)
    assert ev_o.accepted is True

    o_npz = tmp_path / "stage_o_legacy.npz"
    meta_o = bc.package_stage_pairs_to_npz(st_o, [ev_o], o_npz)
    assert meta_o["max_world_len"] == 64

    stitched_p = tmp_path / "stitched_e192_o64.npz"
    st_manifest = bc.stitch_curriculum_batches({"E": e_npz, "O": o_npz}, stitched_p)
    assert st_manifest["max_world_len"] == 192
    with np.load(stitched_p, allow_pickle=False) as zs:
        assert zs["world_feat"].shape[1] == 192
        assert zs["world_len"].dtype == np.int16
        assert zs["cand_ptr"].dtype == np.int16
        assert 185 in set(zs["cand_ptr"].reshape(-1).tolist())
        # Stage O rows (stage_id == 2) preserve world_len == 64 and exact relation matrix inside 192x192!
        o_rows = np.where(zs["stage_id"] == bc.STAGE_CODE_TO_ID["O"])[0]
        assert np.all(zs["world_len"][o_rows] == 64)
        assert np.all(zs["world_mask"][o_rows, 64:] == False)  # noqa: E712
        assert np.all(zs["world_hex_qr"][o_rows, 64:, :] == -1)
        unp_o = _unpack_rel_2bit(zs["world_rel_packed"][o_rows[0]], 192)
        np.testing.assert_array_equal(unp_o[:64, :64], rel_o[1])
        assert np.all(unp_o[64:, :] == 3)


def test_missing_save_fail_closed_and_t0_fallback_provenance_exclusion(tmp_path: Path) -> None:
    # Build a tiny fake civ5-headless stub that records invoked args/env and emits sum.csv + audit.json + varlen fct1
    save_dir = tmp_path / "saves"
    save_dir.mkdir()
    fct1_dir = tmp_path / "fct1_out"
    fct1_dir.mkdir()
    shm_root = tmp_path / "shm"
    shm_root.mkdir()
    db_file = tmp_path / "equal.db"
    db_file.write_bytes(b"SQLITE_DUMMY")
    lua_dir = tmp_path / "lua"
    lua_dir.mkdir()

    # Pre-generate a varlen L=128 .fct1 file the stub binary will copy into CIV5_FC_FCT1_PATH
    fixture_fct1 = tmp_path / "fixture_l128.fct1"
    _write_fct1_binary(
        fixture_fct1,
        is_varlen=True,
        world_specs=[(1, 128, 110, True)],
        decisions=_make_space_funnel_decisions(1, 1, high_ptr=108),
        fp16=True,
    )

    real_save = save_dir / "stageE_s892801_t240.Civ5Save"
    real_save.write_bytes(b"CIV5SAVE_OK")
    t0_fallback_save = save_dir / "stageO_t0_fallback.Civ5Save"
    t0_fallback_save.write_bytes(b"CIV5SAVE_BROKEN_SIMULATES_T0")

    invocations_log = tmp_path / "invocations.jsonl"
    stub_bin = tmp_path / "fake_civ5_v26_varlen"
    stub_bin.write_text(
        f"""#!{sys.executable}
import json, os, shutil, sys
from pathlib import Path

args = sys.argv[1:]
def _arg(flag, default=""):
    return args[args.index(flag) + 1] if flag in args else default

load_sv = _arg("--load-save", "")
with open({str(invocations_log)!r}, "a", encoding="utf-8") as fh:
    fh.write(json.dumps({{
        "args": args,
        "load_save": load_sv,
        "env": {{k: os.environ.get(k) for k in {list(bc.V26_SPACE_CONV_ENV_KEYS)!r}}},
    }}) + "\\n")

sum_p = Path(_arg("--summary"))
ev_p = Path(_arg("--events"))
aud_p = Path(os.environ["CIV5_FC_AUDIT_PATH"])
fct1_p = Path(os.environ["CIV5_FC_FCT1_PATH"])

aud_p.write_text(json.dumps({{"totals": {{"orders_cp_leak": 0, "fow_violations": 0}}}}), encoding="utf-8")
shutil.copyfile({str(fixture_fct1)!r}, fct1_p)
ev_p.write_text("turn,type,a,b,detail\\n", encoding="utf-8")

if "t0_fallback" in load_sv:
    # Simulate a binary that silently restarted at Turn 0 despite --load-save!
    sum_p.write_text(
        "turn,player,cities,population,science,production,techs,workers,military_might,gold_per_turn,gold,happiness,alive\\n"
        "0,0,1,1,4,2,1,0,10,2,10,5,1\\n"
        "90,0,3,22,85,40,18,2,120,8,150,4,1\\n",
        encoding="utf-8",
    )
else:
    sum_p.write_text(
        "turn,player,cities,population,science,production,techs,workers,military_might,gold_per_turn,gold,happiness,alive\\n"
        "240,0,5,90,620,210,72,4,240,20,400,8,1\\n"
        "320,0,5,98,740,235,80,4,260,25,650,9,1\\n",
        encoding="utf-8",
    )
""",
        encoding="utf-8",
    )
    stub_bin.chmod(stub_bin.stat().st_mode | stat.S_IEXEC)

    # Build 3 jobs via the actual SpotRunner remote script builder:
    #   job 0: Stage E save_t=240 with MISSING save file -> MUST fail closed (rc=-2, binary NOT invoked!)
    #   job 1: Stage O save_t=30 with save file whose binary silently emits Turn 0 -> MUST detect T0 fallback!
    #   job 2: Stage E save_t=240 with valid save file -> MUST load cleanly with all 8 v26_space_conv flags + L=128 SS parts!
    env_v26 = bc.resolve_curriculum_engine_env("v26_space_conv", binary=str(stub_bin), environ={})
    base_job_env = {
        "CIV5_FC_STRICT_AUDIT": "1",
        "CIV5_FULL_CONTROL_MASK": "1",
        **env_v26,
    }
    jobs = [
        {
            "job_idx": 0, "stage_code": "E", "save_id": "e_missing", "save_file": "does_not_exist.Civ5Save",
            "seed": 892801, "map_name": "Pangaea.lua", "difficulty": "king", "save_t": 240,
            "target_turn": 320, "sim_turns": 80, "plan_id": 0, "plan_name": "baseline",
            "is_baseline": True, "rng_seed": 101, "game_seed": 892902, "allow_t0_fallback": False,
            "env": base_job_env,
        },
        {
            "job_idx": 1, "stage_code": "O", "save_id": "o_t0_silent", "save_file": t0_fallback_save.name,
            "seed": 894801, "map_name": "Pangaea.lua", "difficulty": "deity", "save_t": 30,
            "target_turn": 120, "sim_turns": 90, "plan_id": 1, "plan_name": "o_deity_defense_coord",
            "is_baseline": False, "rng_seed": 101, "game_seed": 894902, "allow_t0_fallback": False,
            "env": base_job_env,
        },
        {
            "job_idx": 2, "stage_code": "E", "save_id": "e_valid", "save_file": real_save.name,
            "seed": 892802, "map_name": "Pangaea.lua", "difficulty": "king", "save_t": 240,
            "target_turn": 320, "sim_turns": 80, "plan_id": 1, "plan_name": "e_apollo_ss_prod_gp",
            "is_baseline": False, "rng_seed": 101, "game_seed": 892903, "allow_t0_fallback": False,
            "env": base_job_env,
        },
    ]

    runner = bc.BackwardsCurriculumSpotRunner(
        binary=str(stub_bin),
        db_path=str(db_file),
        lua_root=str(lua_dir),
        workers_per_vm=2,
        engine_profile="v26_space_conv",
    )
    script = runner._build_remote_runner_script(
        shard_idx=0,
        remote_save_dir=str(save_dir),
        remote_fct1_dir=str(fct1_dir),
        job_payloads=jobs,
    )
    proc_env = dict(os.environ)
    proc_env["BCURR_SHM_ROOT"] = str(shm_root)
    proc = subprocess.run(
        [sys.executable, "-"],
        input=script,
        env=proc_env,
        capture_output=True,
        text=True,
        check=True,
    )
    rows = json.loads([ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-1])
    outcomes = [bc.CurriculumRolloutOutcome(**r) for r in rows]

    # Job 0: fail-closed missing save!
    o_missing = outcomes[0]
    assert o_missing.rc == -2
    assert o_missing.loaded_from_save is False
    assert o_missing.actual_start_turn == 0
    assert o_missing.sim_turns == 0
    assert o_missing.victory_type == "MISSING_SAVE"
    assert o_missing.is_t0_fallback is True
    assert o_missing.is_clean is False
    assert o_missing.fct1_path == ""

    # Job 1: engine silent T0 fallback detected from sum.csv!
    o_t0 = outcomes[1]
    assert o_t0.loaded_from_save is False
    assert o_t0.actual_start_turn == 0
    assert o_t0.end_turn == 90
    assert o_t0.is_t0_fallback is True
    assert o_t0.is_clean is False
    assert o_t0.fct1_path == ""

    # Job 2: valid Stage E continuation with varlen L=128 Space funnel parsed accurately!
    o_ok = outcomes[2]
    assert o_ok.rc == 0
    assert o_ok.loaded_from_save is True
    assert o_ok.actual_start_turn == 240
    assert o_ok.end_turn == 320
    assert o_ok.is_t0_fallback is False
    assert o_ok.is_clean is True
    assert o_ok.apollo_done_turn == 255
    assert o_ok.ss_parts_picked == 1
    assert o_ok.ss_parts_added == 3
    assert o_ok.rejected_non_ss_gp_actions == 2
    assert o_ok.fct1_path and Path(o_ok.fct1_path).is_file()

    # Verify stub binary was invoked ONLY twice (NOT for missing-save job 0!) and received all 8 v26 flags!
    invocations = [json.loads(ln) for ln in invocations_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(invocations) == 2
    for inv in invocations:
        for k, expected_v in bc.V26_SPACE_CONV_ENV_DEFAULTS.items():
            assert inv["env"][k] == expected_v

    # Verify evaluate_candidate_vs_baseline & evaluate_stage_gate reject/exclude T0 fallbacks from Stage-E/O stats!
    st_e = bc.CURRICULUM_STAGES["E"]
    base_e_t0 = bc.CurriculumRolloutOutcome(
        stage_code="E", save_id="e_fb", seed=892810, map_name="Pangaea.lua", difficulty="king",
        save_t=240, target_turn=320, sim_turns=320, end_turn=320, plan_id=0, plan_name="baseline",
        is_baseline=True, rng_seed=101, rc=0, cp_leak=0, science=500.0, bankrupt_turns=2,
        loaded_from_save=False, actual_start_turn=0,
    )
    win_e_t0 = bc.CurriculumRolloutOutcome(
        stage_code="E", save_id="e_fb", seed=892810, map_name="Pangaea.lua", difficulty="king",
        save_t=240, target_turn=320, sim_turns=320, end_turn=300, plan_id=1, plan_name="e_apollo_ss_prod_gp",
        is_baseline=False, rng_seed=101, rc=0, cp_leak=0, won=True, non_time_win=True, victory_type="SPACE",
        science=700.0, ss_parts_added=6, bankrupt_turns=0, loaded_from_save=False, actual_start_turn=0,
    )
    ev_fb = bc.evaluate_candidate_vs_baseline(st_e, win_e_t0, base_e_t0)
    assert ev_fb.accepted is False
    assert any("t0_save_fallback" in r for r in ev_fb.rejection_reasons)

    gate_fb, acc_fb = bc.evaluate_stage_gate(st_e, [base_e_t0, win_e_t0])
    assert gate_fb["passed"] is False
    assert gate_fb["accepted_pairs"] == 0
    assert gate_fb["t0_fallback_outcomes"] == 2
    assert gate_fb["continuation_outcomes"] == 0
    assert gate_fb["rejected_t0_fallback"] == 1
    assert gate_fb["winner_space_non_time_wins"] == 0
    assert acc_fb == []

    # Critic handoff MUST also exclude T0 fallback outcomes!
    critic = bc.StageECriticHandoff()
    assert critic.fit_from_stage_e([base_e_t0, win_e_t0, base_e_t0, win_e_t0])["fitted"] is False


def test_v26_space_conv_8_env_flags_forwarding_profiles_and_remote_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    v26_bin = "/home/guido/civ5-work/bin/civ5-headless-fc-pure-v26_varlen-avx2"

    # 1. Explicit v26_space_conv profile -> all 8 flags active with SPACE_CONV=1
    env_sc = bc.resolve_curriculum_engine_env("v26_space_conv", binary=v26_bin, environ={})
    for k, v in bc.V26_SPACE_CONV_ENV_DEFAULTS.items():
        assert env_sc[k] == v

    # 2. Explicit v26_varlen profile -> all 8 flags present (VARLEN=1, SPACE_CONV=0 unless overridden)
    env_vl = bc.resolve_curriculum_engine_env("v26_varlen", binary=v26_bin, environ={})
    assert set(bc.V26_SPACE_CONV_ENV_KEYS).issubset(env_vl.keys())
    assert env_vl["CIV5_FC_VARLEN_WORLD"] == "1"
    assert env_vl["CIV5_FC_V26_SPACE_CONV"] == "0"

    # 3. Auto-detect from v26_varlen binary + CIV5_FC_V26_SPACE_CONV=1 in host env -> all 8 flags with SPACE_CONV=1
    env_auto_sc = bc.resolve_curriculum_engine_env(
        "auto", binary=v26_bin, environ={"CIV5_FC_V26_SPACE_CONV": "1"}
    )
    for k, v in bc.V26_SPACE_CONV_ENV_DEFAULTS.items():
        assert env_auto_sc[k] == v

    # 4. Legacy v22 auto with clean env -> zero v26 flags injected
    assert bc.resolve_curriculum_engine_env("auto", binary=bc.DEFAULT_BINARY, environ={}) == {}

    # 5. Verify BackwardsCurriculumSpotRunner._run_vm_shard forwards all 8 flags into remote job_payloads!
    captured_payloads: List[Dict[str, Any]] = []

    def _fake_subprocess_run(cmd: Sequence[str], **kwargs: Any) -> Any:
        if "python3 -" in cmd:
            script_text = kwargs["input"]
            for ln in script_text.splitlines():
                if ln.startswith("JOBS = "):
                    captured_payloads.extend(eval(ln[len("JOBS = ") :]))
            return subprocess.CompletedProcess(cmd, 0, stdout="[]\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(bc.subprocess, "run", _fake_subprocess_run)
    pos = bc.build_stage_positions(bc.CURRICULUM_STAGES["E"], n_positions=1, seed_start=892901)[0]
    tasks = bc.build_stage_tasks(
        bc.CURRICULUM_STAGES["E"],
        [pos],
        checkpoint=bc.DEFAULT_CHECKPOINT,
        rng_seeds=(101,),
        engine_profile="v26_space_conv",
        binary=v26_bin,
        environ={},
    )
    runner = bc.BackwardsCurriculumSpotRunner(
        checkpoint=bc.DEFAULT_CHECKPOINT,
        binary=v26_bin,
        engine_profile="v26_space_conv",
    )
    vm = {"name": "civ5-rl-test", "zone": "us-central1-a", "ip": "10.0.0.1", "remote_root": "/home/guido/civ5-work"}
    runner._run_vm_shard(vm, 0, tasks[:1])
    assert len(captured_payloads) == 1
    rem_env = captured_payloads[0]["env"]
    for k, v in bc.V26_SPACE_CONV_ENV_DEFAULTS.items():
        assert rem_env[k] == v, f"Remote worker missing {k}={v!r}, got {rem_env.get(k)!r}"
    assert captured_payloads[0]["allow_t0_fallback"] is False


# ============================================================================
# 9. Curriculum Plan-Probs Persistence, Stage O T65 Match, --reseed & Bkr Gate
# ============================================================================
def test_package_and_stitch_preserve_plan_probs_and_stage_o_matches_t65_saves(tmp_path: Path) -> None:
    # 1. Stage O save window [15..75] matches T65 deity_defense / emperor_defense saves cleanly!
    st_o = bc.CURRICULUM_STAGES["O"]
    assert st_o.save_t_min == 15 and st_o.save_t_max >= 75
    manifest_dir = tmp_path / "save_bank"
    (manifest_dir / "saves").mkdir(parents=True, exist_ok=True)
    for fname in ("deity_defense_s894201_t65.Civ5Save", "emperor_defense_s894202_t65.Civ5Save"):
        (manifest_dir / "saves" / fname).write_bytes(b"CIV5SAVE")
    manifest_p = manifest_dir / "manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "saves": [
                    {"tag": "deity_defense_t65", "seed": 894201, "save_t": 65, "diff": "deity", "map": "Pangaea.lua", "save_file": "deity_defense_s894201_t65.Civ5Save"},
                    {"tag": "emperor_defense_t65", "seed": 894202, "save_t": 65, "diff": "emperor", "map": "Continents.lua", "save_file": "emperor_defense_s894202_t65.Civ5Save"},
                ]
            }
        ),
        encoding="utf-8",
    )
    positions = bc.build_stage_positions(st_o, n_positions=2, save_bank_manifest=manifest_p)
    assert [p.save_t for p in positions] == [65, 65]
    assert [p.save_id for p in positions] == ["deity_defense_t65", "emperor_defense_t65"]
    assert all(p.save_path and Path(p.save_path).is_file() for p in positions)
    assert all(p.sim_turns == 55 for p in positions)

    # 2. Bankruptcy gate accepts large improvement (35T -> 10T, delta_bankr = -25 <= 0)!
    base_bkr = bc.CurriculumRolloutOutcome(
        stage_code="O", save_id="deity_defense_t65", seed=894201, map_name="Pangaea.lua",
        difficulty="deity", save_t=65, target_turn=120, sim_turns=55, end_turn=120,
        plan_id=0, plan_name="baseline", is_baseline=True, rng_seed=101,
        alive=True, capital_alive=1, cities=3, science=40.0, bankrupt_turns=35,
    )
    cand_bkr = bc.CurriculumRolloutOutcome(
        **{**base_bkr.__dict__, "plan_id": 1, "plan_name": "o_deity_defense_coord", "is_baseline": False, "science": 55.0, "bankrupt_turns": 10}
    )
    ev_bkr = bc.evaluate_candidate_vs_baseline(st_o, cand_bkr, base_bkr)
    assert ev_bkr.accepted is True, f"Large bankruptcy improvement 35T -> 10T wrongly rejected: {ev_bkr.rejection_reasons}"

    # 3. package_stage_pairs_to_npz AND stitch_curriculum_batches persist exact float16 plan_probs!
    fct1_w = tmp_path / "win.fct1"
    fct1_l = tmp_path / "lose.fct1"
    _write_fct1_binary(
        fct1_w,
        is_varlen=True,
        world_specs=[(1, 64, 12, True)],
        decisions=_make_space_funnel_decisions(1, 1, high_ptr=10),
        fp16=True,
    )
    _write_fct1_binary(
        fct1_l,
        is_varlen=True,
        world_specs=[(1, 64, 12, True)],
        decisions=_make_space_funnel_decisions(1, 1, high_ptr=10),
        fp16=True,
    )
    w_out = bc.CurriculumRolloutOutcome(**{**cand_bkr.__dict__, "fct1_path": str(fct1_w)})
    l_out = bc.CurriculumRolloutOutcome(**{**base_bkr.__dict__, "fct1_path": str(fct1_l)})
    pair_ev = bc.evaluate_candidate_vs_baseline(st_o, w_out, l_out)
    assert pair_ev.accepted is True

    stage_npz = tmp_path / "stage_o.npz"
    bc.package_stage_pairs_to_npz(st_o, [pair_ev], stage_npz)
    with np.load(stage_npz, allow_pickle=False) as zp:
        assert "plan_probs" in zp.files
        assert zp["plan_probs"].dtype == np.float16
        assert zp["plan_probs"].shape == (zp["seed"].shape[0], bm.N_PLANS)
        assert float(np.max(np.abs(zp["plan_probs"]))) > 0.0

    stitched_npz = tmp_path / "stitched_o.npz"
    bc.stitch_curriculum_batches({"O": stage_npz}, stitched_npz)
    with np.load(stitched_npz, allow_pickle=False) as zs:
        assert "plan_probs" in zs.files
        assert zs["plan_probs"].dtype == np.float16
        assert zs["plan_probs"].shape == (zs["seed"].shape[0], bm.N_PLANS)
        assert float(np.max(np.abs(zs["plan_probs"]))) > 0.0

    # 4. Remote save-fork runner script includes --reseed right after --load-save <sv_path>
    runner = bc.BackwardsCurriculumSpotRunner(
        binary="/home/guido/civ5-work/bin/civ5-headless-fc-pure-v26_varlen-avx2",
        engine_profile="v26_space_conv",
    )
    script = runner._build_remote_runner_script(
        shard_idx=0,
        remote_save_dir="/tmp/saves",
        remote_fct1_dir="/tmp/fct1",
        job_payloads=[],
    )
    assert 'cmd.extend(["--load-save", str(sv_path), "--reseed"])' in script

