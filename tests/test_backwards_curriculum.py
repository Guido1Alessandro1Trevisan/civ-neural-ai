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

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_backwards_curriculum as bc  # noqa: E402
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
