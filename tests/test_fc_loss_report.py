#!/usr/bin/env python3
"""Thorough unit & end-to-end CLI tests for `scripts/fc_loss_report.py`."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_DIR = REPO_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_loss_report as lr  # noqa: E402


# ============================================================================
# Synthetic FCT1 Builder Helpers (Matches C++ CivFullControlNet.h byte-for-byte)
# ============================================================================

def _log1p_norm(val: float, scale: float) -> float:
    return float(math.log1p(max(0.0, val)) / scale)


def _make_world(
    *,
    epoch_id: int,
    turn: int,
    seat: int = 0,
    science_pt: float = 25.0,
    gold: float = 120.0,
    gpt: float = 8.0,
    pop: int = 10,
    cities: int = 2,
    at_war_cnt: int = 0,
    cap_hp: Optional[float] = 1.0,
    cap_dmg_last: float = 0.0,
    cap_food: float = 12.0,
    defenders: int = 2,
    defenders_near_cap: int = 1,
    enemy_units: Sequence[Tuple[bool, bool, float]] = (),  # (is_barb, at_war, dist_own)
    opps: Sequence[Dict[str, float]] = (),
    pivotal_cs_gap: Optional[float] = None,
    civ_spec_sci: float = 0.0,
) -> lr.FCT1WorldFrame:
    type_id = np.zeros((lr.L_WORLD,), dtype=np.uint8)
    mask = np.zeros((lr.L_WORLD,), dtype=np.bool_)
    hex_qr = np.zeros((lr.L_WORLD, 2), dtype=np.int16)
    feat = np.zeros((lr.L_WORLD, lr.D_WORLD_IN), dtype=np.float32)

    # Slot 0: Empire
    mask[lr.SLOT_EMP] = True
    feat[lr.SLOT_EMP, lr.EF_TURN_NORM] = turn / 300.0
    feat[lr.SLOT_EMP, lr.EF_ERA_NORM] = 2.0 / 7.0
    feat[lr.SLOT_EMP, lr.EF_CITIES_LOG] = _log1p_norm(cities, 3.0)
    feat[lr.SLOT_EMP, lr.EF_POP_LOG] = _log1p_norm(pop, 5.0)
    feat[lr.SLOT_EMP, lr.EF_GOLD_LOG] = _log1p_norm(gold, 8.0)
    feat[lr.SLOT_EMP, lr.EF_GPT_NORM] = gpt / 100.0
    feat[lr.SLOT_EMP, lr.EF_SCIENCE_LOG] = _log1p_norm(science_pt, 6.0)
    feat[lr.SLOT_EMP, lr.EF_AT_WAR_COUNT] = at_war_cnt / 4.0

    # Slot 3: Own Capital (if still held)
    if cap_hp is not None:
        s_cap = lr.SLOT_OWN_CITY_START
        mask[s_cap] = True
        type_id[s_cap] = 3
        feat[s_cap, 0] = _log1p_norm(max(1, pop), 3.5)
        feat[s_cap, 1] = _log1p_norm(cap_food, 4.0)
        feat[s_cap, 7] = float(cap_hp)
        feat[s_cap, 11] = 1.0  # isCapital
        feat[s_cap, 17] = float(cap_dmg_last)

    # Slots 32..: Own Combat Units
    for i in range(min(defenders, lr.COUNT_OWN_UNIT)):
        su = lr.SLOT_OWN_UNIT_START + i
        mask[su] = True
        type_id[su] = 7
        feat[su, 0] = 1.0  # IsCombatUnit
        feat[su, 5] = 1.0  # full hp
        feat[su, 14] = (2.0 / 30.0) if i < defenders_near_cap else (14.0 / 30.0)
        feat[su, 15] = 1.0

    # Slots 46..: Visible Enemy Units (Strict FoW)
    for i, (is_barb, at_war, dist_own) in enumerate(enemy_units[: lr.COUNT_ENEMY_UNIT]):
        se = lr.SLOT_ENEMY_UNIT_START + i
        mask[se] = True
        type_id[se] = 8
        feat[se, 0] = 1.0 if is_barb else 0.0
        feat[se, 1] = 1.0 if at_war else 0.0
        feat[se, 2] = 1.0  # IsCombatUnit
        feat[se, 4] = 1.0
        feat[se, 7] = dist_own / 25.0

    # Slots 23..: Met Major Opponents
    for i, op in enumerate(opps[: lr.COUNT_OPP]):
        so = lr.SLOT_OPP_START + i
        mask[so] = True
        type_id[so] = 5
        feat[so, 0] = 1.0
        feat[so, 1] = float(op.get("at_war", 0.0))
        feat[so, 5] = float(op.get("mil_tier", 1.0))
        feat[so, 12] = float(op.get("ss_parts", 0.0)) / 6.0
        feat[so, 13] = float(op.get("has_apollo", 0.0))
        feat[so, 14] = float(op.get("inf_frac", 0.0))
        feat[so, 15] = float(op.get("wc_ratio", 0.0))
        feat[so, 16] = float(op.get("diplo_rel", 0.0))  # +1 DoF, -1 Denounced, 0 Neutral
        feat[so, 17] = float(op.get("wl_urgency", 0.0))
        feat[so, 18] = float(op.get("is_vic_threat", 0.0))
        feat[so, 19] = float(op.get("extra_caps", 0.0))

    # Slot 28: Pivotal City-State
    if pivotal_cs_gap is not None:
        scs = lr.SLOT_CS_START
        mask[scs] = True
        type_id[scs] = 6
        feat[scs, 7] = 1.0  # pivotal_wl_swing
        feat[scs, 8] = 0.85
        feat[scs, 9] = pivotal_cs_gap / 100.0
        feat[scs, 10] = 0.8

    # Slot 57: Civ Trait
    mask[lr.SLOT_CIV_TRAIT] = True
    type_id[lr.SLOT_CIV_TRAIT] = 11
    feat[lr.SLOT_CIV_TRAIT, lr.CIV_TRAIT_SPEC_SCI_IDX] = float(civ_spec_sci)

    return lr.FCT1WorldFrame(
        world_epoch_id=epoch_id,
        turn=turn,
        seat=seat,
        map_w=64,
        map_h=40,
        wrap_x=True,
        n_active=int(np.count_nonzero(mask)),
        has_mem_plan=False,
        type_id=type_id,
        mask=mask,
        hex_qr=hex_qr,
        feat=feat,
    )


def _make_decision(
    *,
    turn: int,
    seat: int,
    sub_id: int,
    epoch_id: int,
    verbs: List[int],
    feats: List[Dict[int, float]],
    chosen_idx: int,
) -> lr.FCT1DecisionFrame:
    k = len(verbs)
    cf = np.zeros((k, lr.D_CAND_IN), dtype=np.float32)
    for j, fdict in enumerate(feats):
        for idx, val in fdict.items():
            cf[j, idx] = float(val)
    return lr.FCT1DecisionFrame(
        turn=turn,
        seat=seat,
        sub_id=sub_id,
        is_teacher=False,
        origin_code=1,
        num_cands=k,
        world_epoch_id=epoch_id,
        act_qr=np.array([10, 10], dtype=np.int16),
        chosen_idx=chosen_idx,
        log_prob=-0.5,
        value_est=0.0,
        act_feat=np.zeros((lr.D_ACT_IN,), dtype=np.float32),
        cand_verb=np.array(verbs, dtype=np.uint8),
        cand_ptr=np.full((k,), -1, dtype=np.int8),
        cand_rel_qr=np.zeros((k, 2), dtype=np.int16),
        cand_feat=cf,
    )


# ============================================================================
# Test 1: Synthetic Deity Capital Loss + FoW Isolation + Paired Fork Diff
# ============================================================================

def test_deity_capital_loss_three_entries_fow_and_branch_diff(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval_deity"
    game_dir = eval_dir / "deity_s897001_pangaea"
    cf_dir = tmp_path / "cf_deity"
    game_dir.mkdir(parents=True)
    cf_dir.mkdir(parents=True)

    # --- Build baseline Deity capital loss stream (.fct1.gz) ---
    # Also inject a Rival Seat-1 world frame at T40 with enemy threat to PROVE strict FoW
    # ignores Seat 1 and detects Seat 0's earliest visible warning at T68!
    base_worlds = [
        _make_world(epoch_id=1, turn=40, seat=1, enemy_units=[(False, True, 2.0)]),  # Seat 1 (MUST BE IGNORED!)
        _make_world(epoch_id=10, turn=60, seat=0, science_pt=24.0, cap_hp=1.0, defenders=2, defenders_near_cap=1),
        _make_world(
            epoch_id=11,
            turn=68,
            seat=0,
            science_pt=26.0,
            cap_hp=1.0,
            defenders=2,
            defenders_near_cap=1,
            at_war_cnt=1,
            enemy_units=[(False, True, 4.0), (False, True, 5.0)],
            opps=[{"at_war": 1.0, "mil_tier": 1.90, "diplo_rel": -1.0}],
        ),
        _make_world(
            epoch_id=12,
            turn=72,
            seat=0,
            science_pt=25.0,
            cap_hp=0.45,
            cap_dmg_last=0.35,
            defenders=1,
            defenders_near_cap=1,
            at_war_cnt=1,
            enemy_units=[(False, True, 1.0)],
        ),
        _make_world(
            epoch_id=13,
            turn=76,
            seat=0,
            science_pt=10.0,
            cap_hp=None,  # Capital captured!
            cities=1,
            defenders=0,
            defenders_near_cap=0,
            at_war_cnt=1,
        ),
    ]

    # Decisions:
    # T68 SUB_CITY_PRODUCTION: legal [TRAIN_COMBAT_DEFENDER (idx 0), BUILD_WORLD_WONDER (idx 1)] -> baseline picks Wonder!
    # T68 SUB_UNIT_ORDER: legal [UNIT_ATTACK (idx 0), UNIT_MOVE (idx 1), UNIT_SKIP (idx 2)] -> baseline picks SKIP!
    # T72 SUB_CITY_COMBAT: legal [HOLD (idx 0), LETHAL_BOMBARD (idx 1)] -> baseline picks HOLD!
    base_decisions = [
        _make_decision(
            turn=40,
            seat=1,  # Rival seat (MUST BE IGNORED under strict FoW!)
            sub_id=lr.SUB_CITY_PRODUCTION,
            epoch_id=1,
            verbs=[lr.VERB_PROD_TRAIN],
            feats=[{9: 1.0, 15: 1.0}],
            chosen_idx=0,
        ),
        _make_decision(
            turn=68,
            seat=0,
            sub_id=lr.SUB_CITY_PRODUCTION,
            epoch_id=11,
            verbs=[lr.VERB_PROD_TRAIN, lr.VERB_PROD_CONSTRUCT],
            feats=[{9: 1.0, 15: 1.0}, {12: 1.0, 15: 1.0}],
            chosen_idx=1,  # Chose World Wonder under visible threat!
        ),
        _make_decision(
            turn=68,
            seat=0,
            sub_id=lr.SUB_UNIT_ORDER,
            epoch_id=11,
            verbs=[46, lr.VERB_UNIT_MOVE, lr.VERB_UNIT_SKIP],
            feats=[{}, {}, {}],
            chosen_idx=2,  # Chose UNIT_SKIP under visible threat!
        ),
        _make_decision(
            turn=72,
            seat=0,
            sub_id=lr.SUB_CITY_COMBAT,
            epoch_id=12,
            verbs=[lr.VERB_CITY_COMBAT_HOLD, 18],
            feats=[{}, {8: 1.0}],
            chosen_idx=0,  # Chose CITY_HOLD_FIRE while lethal shot legal!
        ),
    ]
    base_outcomes = [
        lr.FCT1OutcomeFrame(seat=0, final_turn=76, final_rank=6, won_flag=False, victory_type=2, real_vts=120.0)
    ]
    base_fct1_path = lr.write_fct1_stream(game_dir / "g.fct1.gz", base_worlds, base_decisions, base_outcomes)

    # Override trace showing both K>64 truncation AND EmergencyInterruptFilter discard during threat window
    override_rows = [
        {
            "turn": 40,
            "seat": 1,  # Non-seat 0: MUST BE IGNORED
            "sub_id": lr.SUB_UNIT_ORDER,
            "executed": False,
            "overridden_by": "EmergencyInterruptFilter",
            "override_reason": "non_mil_def_space_discarded",
        },
        {
            "turn": 68,
            "seat": 0,
            "sub_id": lr.SUB_UNIT_ORDER,
            "executed": True,
            "overridden_by": "SelectCandidateDetailed_Truncate",
            "override_reason": "raw_k>64",
            "state_delta": {"raw_k": 68, "kept_k": 64},
        },
        {
            "turn": 69,
            "seat": 0,
            "sub_id": lr.SUB_CITY_PRODUCTION,
            "executed": False,
            "overridden_by": "EmergencyInterruptFilter",
            "override_reason": "non_mil_def_space_discarded",
        },
    ]
    (game_dir / "override_trace.jsonl").write_text(
        "\n".join(json.dumps(r) for r in override_rows) + "\n", encoding="utf-8"
    )

    # Also add a second Deity loss WITH NO CF branches to test untested_candidate_fork_turn + fork spec
    untested_dir = eval_dir / "deity_s897002_pangaea"
    untested_dir.mkdir(parents=True)
    lr.write_fct1_stream(
        untested_dir / "g.fct1",
        [
            _make_world(epoch_id=20, turn=85, seat=0, cap_hp=1.0, defenders=1, enemy_units=[(False, True, 3.0)]),
            _make_world(epoch_id=21, turn=95, seat=0, cap_hp=None, defenders=0),
        ],
        [
            _make_decision(
                turn=85,
                seat=0,
                sub_id=lr.SUB_CITY_PRODUCTION,
                epoch_id=20,
                verbs=[lr.VERB_PROD_TRAIN, lr.VERB_PROD_CONSTRUCT],
                feats=[{9: 1.0, 15: 1.0}, {12: 1.0, 15: 1.0}],
                chosen_idx=1,
            )
        ],
        [lr.FCT1OutcomeFrame(seat=0, final_turn=95, final_rank=6, won_flag=False, victory_type=2, real_vts=90.0)],
    )

    eval_rows = [
        {
            "checkpoint": "v22_cand.pt",
            "engine_hash": "abc123",
            "seed": 897001,
            "map": "Pangaea.lua",
            "difficulty": "deity",
            "seat": 0,
            "rc": 0,
            "official_win": False,
            "victory_type": "DOMINATION",
            "end_turn": 76,
            "cap_lost": True,
            "loss_cause": "early_cap_fall",
            "t200_sci": 0,
            "zero_wonder_vts": 120.0,
            "snapshots": {"terminal": {"alive": False, "cities": 0}},
            "fct1_path": str(base_fct1_path),
            "game_dir": str(game_dir),
        },
        {
            "checkpoint": "v22_cand.pt",
            "engine_hash": "abc123",
            "seed": 897002,
            "map": "Pangaea.lua",
            "difficulty": "deity",
            "seat": 0,
            "rc": 0,
            "official_win": False,
            "victory_type": "DOMINATION",
            "end_turn": 95,
            "cap_lost": True,
            "loss_cause": "early_cap_fall",
            "t200_sci": 0,
            "zero_wonder_vts": 90.0,
            "snapshots": {"terminal": {"alive": False, "cities": 0}},
            "game_dir": str(untested_dir),
        },
    ]
    (eval_dir / "eval_games.jsonl").write_text(
        "\n".join(json.dumps(r) for r in eval_rows) + "\n", encoding="utf-8"
    )

    # --- Build paired counterfactual alternative branch that SAVES the capital on seed 897001 ---
    alt_worlds = [
        _make_world(epoch_id=11, turn=68, seat=0, science_pt=26.0, cap_hp=1.0, defenders=2, defenders_near_cap=2, at_war_cnt=1, enemy_units=[(False, True, 4.0)]),
        _make_world(epoch_id=12, turn=72, seat=0, science_pt=32.0, cap_hp=0.88, cap_dmg_last=0.05, defenders=3, defenders_near_cap=3, at_war_cnt=1, enemy_units=[(False, True, 3.0)]),
        _make_world(epoch_id=13, turn=76, seat=0, science_pt=40.0, cap_hp=0.95, cap_dmg_last=0.0, defenders=3, defenders_near_cap=3, at_war_cnt=0),
    ]
    alt_decisions = [
        _make_decision(
            turn=68,
            seat=0,
            sub_id=lr.SUB_CITY_PRODUCTION,
            epoch_id=11,
            verbs=[lr.VERB_PROD_TRAIN, lr.VERB_PROD_CONSTRUCT],
            feats=[{9: 1.0, 15: 1.0}, {12: 1.0, 15: 1.0}],
            chosen_idx=0,  # Alternative chose TRAIN_COMBAT_DEFENDER!
        ),
        _make_decision(
            turn=68,
            seat=0,
            sub_id=lr.SUB_UNIT_ORDER,
            epoch_id=11,
            verbs=[46, lr.VERB_UNIT_MOVE, lr.VERB_UNIT_SKIP],
            feats=[{}, {}, {}],
            chosen_idx=0,  # Alternative attacked!
        ),
    ]
    alt_fct1_path = lr.write_fct1_stream(
        cf_dir / "branches" / "deity_s897001_t68" / "defensive_prod_alt" / "b0" / "g.fct1",
        alt_worlds,
        alt_decisions,
        [lr.FCT1OutcomeFrame(seat=0, final_turn=140, final_rank=2, won_flag=False, victory_type=0, real_vts=420.0)],
    )

    cf_branches = [
        {
            "save_id": "deity_s897001_t68",
            "seed": 897001,
            "map_name": "Pangaea.lua",
            "difficulty": "deity",
            "save_t": 68,
            "intervention": "baseline",
            "is_baseline": True,
            "branch_idx": 0,
            "end_turn": 76,
            "official_win": False,
            "alive": False,
            "cap_lost": True,
            "metrics": {"science": 10.0, "zero_wonder_vts": 120.0},
            "weights": "v22_cand.pt",
            "binary": "abc123",
        },
        {
            "save_id": "deity_s897001_t68",
            "seed": 897001,
            "map_name": "Pangaea.lua",
            "difficulty": "deity",
            "save_t": 68,
            "intervention": "defensive_prod_alt",
            "is_baseline": False,
            "branch_idx": 0,
            "end_turn": 140,
            "official_win": False,
            "alive": True,
            "cap_lost": False,
            "metrics": {"science": 40.0, "zero_wonder_vts": 420.0},
            "weights": "v22_cand.pt",
            "binary": "abc123",
            "fct1_path": str(alt_fct1_path),
        },
    ]
    (cf_dir / "cf_branches.jsonl").write_text(
        "\n".join(json.dumps(r) for r in cf_branches) + "\n", encoding="utf-8"
    )

    report = lr.analyze_eval_directory(eval_dir=eval_dir, cf_dir=cf_dir, difficulty="deity")
    assert report["summary"]["n_independent_maps"] == 2
    assert report["summary"]["n_capital_losses"] == 2
    assert report["summary"]["n_tested_helpful_alternatives"] == 1
    assert report["summary"]["n_untested_candidate_forks"] == 1

    # Card 1: seed 897001 (earliest loss T76)
    c1 = report["loss_cards"][0]
    assert c1["map_seed"] == 897001

    # Entry 1: Strict FoW Earliest Visible Warning
    w1 = c1["earliest_visible_warning"]
    assert w1["fow_strict"] is True
    assert w1["first_visible_threat_turn"] == 68  # MUST NOT be T40 from rival seat 1!
    assert w1["non_seat_records_ignored"] >= 3    # Seat-1 world + decision + override trace skipped!
    assert w1["first_attack_or_damage_turn"] == 72
    assert w1["turns_until_loss_or_attack"] == 4  # 72 - 68
    assert w1["turns_until_loss"] == 8            # 76 - 68
    assert w1["defenders_available"] == 2
    assert w1["defenders_near_capital"] == 1
    assert w1["pruned_by_k64_truncation"] == 4    # raw_k=68 - kept_k=64
    assert w1["pruned_by_emergency_interrupt"] == 1
    assert w1["defensive_moves_legal"] == 8       # 4 offered in stream + 4 truncated by K>64
    assert w1["defensive_moves_survived_pruning"] == 3  # 4 offered - 1 EmergencyInterruptFilter
    assert w1["built_wonder_while_threatened"] is True
    assert w1["stayed_put_or_skipped_while_threatened"] is True
    assert "eliminated" in w1["city_outcome"] and "capital_captured" in w1["city_outcome"]

    # Entry 2: First Decision Where a Tested Alternative Helped
    a1 = c1["first_helpful_alternative"]
    assert a1["status"] == "tested_helpful"
    assert a1["turn"] == 68
    assert a1["subsystem"] == "SUB_CITY_PRODUCTION"
    assert a1["chosen_action"] == "BUILD_WORLD_WONDER"
    assert a1["alt_action"] == "TRAIN_COMBAT_DEFENDER"
    assert a1["causal_deltas"]["capital_retained"] is True
    assert a1["causal_deltas"]["capital_saved_from_loss"] is True
    assert a1["causal_deltas"]["survival_delta_turns"] == 64
    assert a1["causal_deltas"]["science_delta"] == pytest.approx(30.0)
    assert all(a1["parity_verified"].values())

    # Entry 3: Exact Replay Link & Turn-by-Turn Branch Diff
    r1 = c1["replay_and_branch_diff"]
    assert r1["replay_command"] == f"./scripts/lab inspect --game {base_fct1_path} --turn 68 --seat 0"
    assert len(r1["turn_diff_rows"]) >= 3
    t76_row = [row for row in r1["turn_diff_rows"] if row["turn"] == 76][0]
    assert t76_row["base_hp"] is None
    assert t76_row["alt_hp"] == pytest.approx(0.95, abs=0.01)
    assert "ALT_CAP_HELD" in t76_row["outcome_note"]
    assert "TRAIN_COMBAT_DEFENDER" in r1["turn_diff_markdown"]

    # Card 2: Untested loss cleanly emits untested_candidate_fork_turn + ready-to-run fork spec
    c2 = report["loss_cards"][1]
    assert c2["map_seed"] == 897002
    a2 = c2["first_helpful_alternative"]
    assert a2["status"] == "untested_candidate_fork"
    assert a2["untested_candidate_fork_turn"] == 85
    spec = a2["ready_to_run_fork_spec"]
    assert spec["seed"] == 897002
    assert spec["difficulty"] == "deity"
    assert spec["fork_turn"] == 85
    assert spec["paired_seeds"] is True
    assert spec["target_subsystem"] == "SUB_CITY_PRODUCTION"


# ============================================================================
# Test 2: Independent-Map Counting Invariant (16 branches from 1 save -> N=1!)
# ============================================================================

def test_independent_map_counting_invariant_16_branches_from_1_save() -> None:
    branches_1_save = [
        {
            "difficulty": "deity",
            "map_seed": 897001,
            "save_id": "deity_s897001_t68",
            "branch_idx": i,
            "occurred": True,
            "baseline": 0.0,
            "candidate": 1.0 if i % 2 == 0 else 0.0,
        }
        for i in range(16)
    ]

    # Core counter invariant
    assert lr.count_independent_maps(branches_1_save) == 1

    # Verify difficulty alias normalization doesn't double-count the same map
    mixed_alias = list(branches_1_save) + [
        {"difficulty": "DEITY_100", "seed": "897001", "branch_idx": 16, "occurred": True}
    ]
    assert lr.count_independent_maps(mixed_alias) == 1

    # Ranker invariant: 16 branches from 1 save MUST report n_independent_maps == 1, NOT 16!
    ranked = lr.rank_opportunities(
        [
            {
                "name": "single_save_16_branches",
                "subsystem": "SUB_CITY_PRODUCTION",
                "turn0_observations": branches_1_save,
                "causal_observations": branches_1_save,
            }
        ],
        n_boot=500,
    )
    row = ranked["ranked_backlog"][0]
    assert row["n_raw_opp_records"] == 16
    assert row["n_independent_maps_opp"] == 1
    assert row["n_raw_lift_records"] == 16
    assert row["n_independent_maps_lift"] == 1
    assert row["opportunity_rate_turn0"] == pytest.approx(1.0)
    assert row["mean_causal_lift"] == pytest.approx(0.5)
    # With N=1 independent map, Wilson 95% CI must reflect genuine N=1 uncertainty (NOT tight N=16!)
    w_lo, w_hi = row["opportunity_wilson_ci95"]
    assert w_lo < 0.25 and w_hi == pytest.approx(1.0)


# ============================================================================
# Test 3: Opportunity-Frequency x Causal-Impact Ranking (50% Defense > 2% Endgame)
# ============================================================================

def test_opportunity_frequency_x_causal_impact_ranking() -> None:
    # Idea A: Modest early defensive fix occurring on 50% of Deity maps (20/40 independent maps)
    # with +15% paired causal lift -> Expected Deity ROI = 0.50 * 0.15 = +7.5%!
    def_opp = [
        {"difficulty": "deity", "map_seed": 1000 + i, "occurred": (i < 20)}
        for i in range(40)
    ]
    def_lift = [
        {"difficulty": "deity", "map_seed": 1000 + i, "lift": 0.15 + (0.02 if i % 2 == 0 else -0.02)}
        for i in range(20)
    ]

    # Idea B: Rare endgame Spaceship edge-case occurring on 2% of Deity maps (1/50 independent maps)
    # with massive +80% conditional causal lift -> Expected Deity ROI = 0.02 * 0.80 = +1.6%!
    rare_opp = [
        {"difficulty": "deity", "map_seed": 2000 + i, "occurred": (i == 0)}
        for i in range(50)
    ]
    rare_lift = [
        {"difficulty": "deity", "map_seed": 2000 + i, "lift": 0.80}
        for i in range(5)
    ]

    # Idea C: Zero-lift noisy idea occurring on 80% of maps -> ROI = 0.0%
    zero_opp = [
        {"difficulty": "deity", "map_seed": 3000 + i, "occurred": (i < 16)}
        for i in range(20)
    ]
    zero_lift = [
        {"difficulty": "deity", "map_seed": 3000 + i, "lift": 0.0}
        for i in range(10)
    ]

    result = lr.rank_opportunities(
        [
            {"name": "rare_endgame_space_fix", "subsystem": "SUB_GREAT_PEOPLE", "turn0_observations": rare_opp, "causal_observations": rare_lift},
            {"name": "zero_lift_noise", "subsystem": "SUB_TRADE_ROUTE", "turn0_observations": zero_opp, "causal_observations": zero_lift},
            {"name": "modest_early_defense_fix", "subsystem": "SUB_CITY_PRODUCTION", "turn0_observations": def_opp, "causal_observations": def_lift},
        ],
        n_boot=1000,
        rng_seed=7,
    )

    backlog = result["ranked_backlog"]
    assert [r["name"] for r in backlog] == [
        "modest_early_defense_fix",
        "rare_endgame_space_fix",
        "zero_lift_noise",
    ]
    assert backlog[0]["rank"] == 1
    assert backlog[0]["priority_score"] == pytest.approx(0.075, abs=1e-4)
    assert backlog[1]["rank"] == 2
    assert backlog[1]["priority_score"] == pytest.approx(0.016, abs=1e-4)
    assert backlog[0]["priority_ci_lo"] > backlog[1]["priority_ci_lo"]
    assert backlog[0]["priority_ci_lo"] < backlog[0]["priority_score"] < backlog[0]["priority_ci_hi"]
    assert backlog[0]["n_independent_maps_opp"] == 40
    assert backlog[1]["n_independent_maps_opp"] == 50


# ============================================================================
# Test 4: All Four Core Civ Telemetry Diagnostic Summaries
# ============================================================================

def test_four_core_civ_telemetry_summaries(tmp_path: Path) -> None:
    eval_dir = tmp_path / "telemetry_eval"
    gdir = eval_dir / "deity_s900101_continents"
    gdir.mkdir(parents=True)

    worlds = [
        _make_world(
            epoch_id=1,
            turn=120,
            seat=0,
            science_pt=80.0,
            gold=300.0,
            gpt=15.0,
            pop=18,
            cap_hp=1.0,
            cap_food=16.0,
            defenders=3,
            defenders_near_cap=2,
            civ_spec_sci=1.0,  # Korea SLOT_CIV_TRAIT!
            opps=[{"at_war": 0.0, "mil_tier": 1.50, "diplo_rel": 1.0, "ss_parts": 0.0}],
        ),
        _make_world(
            epoch_id=2,
            turn=121,
            seat=0,
            science_pt=92.0,  # +12 sci after Korea staffed specialist
            gold=330.0,
            gpt=22.0,         # +7 gpt after accepting deal
            pop=19,           # +1 pop growth
            cap_hp=1.0,
            cap_food=15.0,
            defenders=3,
            defenders_near_cap=2,
            civ_spec_sci=1.0,
            opps=[{"at_war": 0.0, "mil_tier": 1.90, "diplo_rel": -1.0, "ss_parts": 3.0, "has_apollo": 1.0, "wc_ratio": 0.85, "is_vic_threat": 1.0, "extra_caps": 0.4}],
            pivotal_cs_gap=45.0,
        ),
    ]

    decisions = [
        # 1) Civ & Specialist Adaptation (Korea staffs scientist on open slot!)
        _make_decision(
            turn=120,
            seat=0,
            sub_id=lr.SUB_CITY_CITIZENS,
            epoch_id=1,
            verbs=[8, 9],
            feats=[{13: 1.0, 5: 0.4}, {13: 0.0, 5: 0.0}],
            chosen_idx=0,
        ),
        # 2) Diplomacy: 1 deal accepted (verb 51), 1 deal rejected/waited (verb 48)
        _make_decision(
            turn=120,
            seat=0,
            sub_id=lr.SUB_DIPLOMACY_PROACTIVE,
            epoch_id=1,
            verbs=[lr.VERB_DIPLO_WAIT_REJECT, lr.VERB_DIPLO_COOP_TRADE],
            feats=[{}, {}],
            chosen_idx=1,
        ),
        _make_decision(
            turn=121,
            seat=0,
            sub_id=lr.SUB_DIPLOMACY_PROACTIVE,
            epoch_id=2,
            verbs=[lr.VERB_DIPLO_WAIT_REJECT, lr.VERB_DIPLO_COOP_TRADE],
            feats=[{}, {}],
            chosen_idx=0,
        ),
        # 3) Multi-Victory: Apollo built, 2 SS parts built, 1 TRUE SS part delivered (verb=59, f0=4.0, f2=3.0),
        #    PLUS 1 GP_HURRY Wonder false positive (verb=59, f0=9.8, f2=4.0) and 1 GP_MOVE false positive (verb=57, f0=3.8, f2=2.8)!
        _make_decision(
            turn=120,
            seat=0,
            sub_id=lr.SUB_CITY_PRODUCTION,
            epoch_id=1,
            verbs=[lr.VERB_PROD_CREATE, lr.VERB_PROD_TRAIN],
            feats=[{12: 1.0}, {12: 1.0}],
            chosen_idx=0,  # Apollo picked
        ),
        _make_decision(
            turn=121,
            seat=0,
            sub_id=lr.SUB_CITY_PRODUCTION,
            epoch_id=2,
            verbs=[lr.VERB_PROD_TRAIN, lr.VERB_PROD_MAINTAIN],
            feats=[{12: 1.0}, {}],
            chosen_idx=0,  # SS part built (#1)
        ),
        _make_decision(
            turn=121,
            seat=0,
            sub_id=lr.SUB_CITY_PRODUCTION,
            epoch_id=2,
            verbs=[lr.VERB_PROD_TRAIN, lr.VERB_PROD_MAINTAIN],
            feats=[{12: 1.0}, {}],
            chosen_idx=0,  # SS part built (#2)
        ),
        _make_decision(
            turn=121,
            seat=0,
            sub_id=lr.SUB_GREAT_PEOPLE,
            epoch_id=2,
            verbs=[lr.VERB_GP_ACTIVE],
            feats=[{0: 4.0, 2: 3.0, 12: 1.0}],  # TRUE SS PART DELIVERY!
            chosen_idx=0,
        ),
        _make_decision(
            turn=121,
            seat=0,
            sub_id=lr.SUB_GREAT_PEOPLE,
            epoch_id=2,
            verbs=[lr.VERB_GP_ACTIVE],
            feats=[{0: 9.8, 2: 4.0, 12: 1.0}],  # GP_HURRY WONDER FALSE POSITIVE -> MUST EXCLUDE!
            chosen_idx=0,
        ),
        _make_decision(
            turn=121,
            seat=0,
            sub_id=lr.SUB_GREAT_PEOPLE,
            epoch_id=2,
            verbs=[lr.VERB_GP_MOVE],
            feats=[{0: 3.8, 2: 2.8, 12: 1.0}],  # GP_SS_MOVE FALSE POSITIVE -> MUST EXCLUDE!
            chosen_idx=0,
        ),
        # 4) Rival interruption via Espionage/Congress
        _make_decision(
            turn=121,
            seat=0,
            sub_id=lr.SUB_ESPIONAGE_CONGRESS,
            epoch_id=2,
            verbs=[lr.VERB_ESP_HOLD, lr.VERB_ESP_CONGRESS],
            feats=[{}, {}],
            chosen_idx=1,
        ),
    ]
    lr.write_fct1_stream(
        gdir / "g.fct1",
        worlds,
        decisions,
        [lr.FCT1OutcomeFrame(seat=0, final_turn=260, final_rank=2, won_flag=False, victory_type=1, real_vts=750.0)],
    )

    (gdir / "override_trace.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "turn": 120,
                        "seat": 0,
                        "sub_id": lr.SUB_DIPLOMACY_PROACTIVE,
                        "executed": False,
                        "overridden_by": "CvDealAI",
                        "override_reason": "GetDealValue==INT_MAX",
                    }
                ),
                json.dumps(
                    {
                        "turn": 120,
                        "seat": 0,
                        "sub_id": lr.SUB_CITY_CITIZENS,
                        "executed": False,
                        "overridden_by": "FixD_StarvationGuard",
                        "override_reason": "specialist_strip",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (eval_dir / "eval_games.jsonl").write_text(
        json.dumps(
            {
                "seed": 900101,
                "map": "Continents.lua",
                "difficulty": "deity",
                "seat": 0,
                "rc": 0,
                "official_win": False,
                "rival_win": True,
                "victory_type": "SPACE",
                "end_turn": 260,
                "cap_lost": False,
                "cities_captured": 2,
                "min_gpt": -3.0,
                "bankrupt_turns": 0,
                "loss_cause": "rival_victory",
                "game_dir": str(gdir),
            }
        )
        + "\n",
        encoding="utf-8",
    )

    rep = lr.analyze_eval_directory(eval_dir=eval_dir, difficulty="deity")
    t = rep["telemetry_summaries"]

    # Summary 1: City Defense
    assert t["city_defense"]["games_analyzed"] == 1
    assert t["city_defense"]["n_independent_maps"] == 1

    # Summary 2: Civ & Specialist Adaptation
    cs = t["civ_specialist_adaptation"]
    assert cs["open_slot_decisions"] == 1
    assert cs["staffed_decisions"] == 1
    assert cs["overall_staff_rate"] == pytest.approx(1.0)
    assert cs["specialist_strip_overrides"] == 1
    assert "spec_sci_bonus (e.g. Korea)" in cs["by_civ_trait"]
    assert cs["science_delta_staffed_vs_unstaffed"] == pytest.approx(12.0, abs=0.5)
    assert cs["growth_delta_staffed_vs_unstaffed"] == pytest.approx(1.0, abs=0.1)

    # Summary 3: Diplomacy & Relations
    dp = t["diplomacy_relations"]
    assert dp["deals_offered"] == 2
    assert dp["deals_accepted"] == 1
    assert dp["deals_rejected_or_waited"] == 1
    assert dp["deal_acceptance_rate"] == pytest.approx(0.5)
    assert dp["int_max_sentinel_kills"] == 1
    assert dp["relationship_status"]["dof_rival_turns"] == 1
    assert dp["relationship_status"]["denounced_rival_turns"] == 1
    assert dp["realized_gold"]["mean_deal_gpt_delta"] == pytest.approx(7.0, abs=0.2)
    assert dp["first_visible_military_warning_turn_mean"] == pytest.approx(120.0)

    # Summary 4: Multi-Victory & Rival Interruption (FIXED SS delivery definition!)
    mv = t["multi_victory_rival_interruption"]
    assert mv["apollo_offered"] == 1
    assert mv["apollo_picked"] == 1
    assert mv["ss_parts_built"] == 2
    assert mv["ss_parts_delivered"] == 1  # ONLY the true verb==59, f0=4.0, f2=3.0 delivery!
    assert mv["ss_delivery_ratio"] == pytest.approx(0.5)
    assert mv["ss_false_positives_filtered"]["gp_hurry_wonder_excluded"] == 1
    assert mv["ss_false_positives_filtered"]["gp_ss_move_excluded"] == 1
    assert mv["capitals_held"]["cities_captured_total"] == 2
    assert mv["delegate_gap"]["max_rival_wc_vote_ratio"] == pytest.approx(0.85)
    assert mv["delegate_gap"]["mean_pivotal_cs_influence_gap"] == pytest.approx(45.0)
    assert mv["rival_victory_progress_vs_response"]["rival_victory_threats_by_type"]["space"] == 1
    assert mv["rival_victory_progress_vs_response"]["rival_victory_threats_by_type"]["diplomatic"] == 1
    assert mv["rival_victory_progress_vs_response"]["seat0_responses"]["congress_or_cs_counterplay"] == 1


# ============================================================================
# Test 5: End-to-End CLI Tests (`analyze` and `rank` subcommands)
# ============================================================================

def test_cli_end_to_end_analyze_and_rank(tmp_path: Path) -> None:
    eval_dir = tmp_path / "cli_eval"
    gdir = eval_dir / "deity_s777001_pangaea"
    gdir.mkdir(parents=True)

    fct1_p = lr.write_fct1_stream(
        gdir / "g.fct1",
        [
            _make_world(epoch_id=1, turn=55, seat=0, cap_hp=1.0, defenders=1, enemy_units=[(False, True, 3.0)]),
            _make_world(epoch_id=2, turn=62, seat=0, cap_hp=None, defenders=0),
        ],
        [
            _make_decision(
                turn=55,
                seat=0,
                sub_id=lr.SUB_CITY_PRODUCTION,
                epoch_id=1,
                verbs=[lr.VERB_PROD_TRAIN, lr.VERB_PROD_CONSTRUCT],
                feats=[{9: 1.0, 15: 1.0}, {12: 1.0, 15: 1.0}],
                chosen_idx=1,
            )
        ],
        [lr.FCT1OutcomeFrame(seat=0, final_turn=62, final_rank=6, won_flag=False, victory_type=2, real_vts=80.0)],
    )
    (eval_dir / "eval_games.jsonl").write_text(
        json.dumps(
            {
                "seed": 777001,
                "map": "Pangaea.lua",
                "difficulty": "deity",
                "seat": 0,
                "rc": 0,
                "official_win": False,
                "end_turn": 62,
                "cap_lost": True,
                "loss_cause": "early_cap_fall",
                "fct1_path": str(fct1_p),
            }
        )
        + "\n",
        encoding="utf-8",
    )

    out_md = tmp_path / "reports" / "deity_losses.md"
    out_json = tmp_path / "reports" / "deity_losses.json"

    proc_an = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "fc_loss_report.py"),
            "analyze",
            "--eval-dir",
            str(eval_dir),
            "--difficulty",
            "deity",
            "--out-md",
            str(out_md),
            "--out-json",
            str(out_json),
        ],
        env={**dict(os.environ), "PYTHONPATH": str(SRC_DIR)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_an.returncode == 0, f"CLI analyze failed: {proc_an.stderr}"
    assert out_md.is_file() and out_json.is_file()
    md_txt = out_md.read_text(encoding="utf-8")
    assert "./scripts/lab inspect --game " in md_txt
    assert "--turn 55 --seat 0" in md_txt
    assert "Four Core Civ Telemetry Diagnostic Summaries" in md_txt
    parsed_an = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed_an["summary"]["n_independent_maps"] == 1
    assert parsed_an["loss_cards"][0]["earliest_visible_warning"]["first_visible_threat_turn"] == 55

    # CLI rank subcommand
    opps_json = tmp_path / "opps.json"
    opps_json.write_text(
        json.dumps(
            {
                "opportunities": [
                    {
                        "name": "high_freq_defense",
                        "subsystem": "SUB_CITY_PRODUCTION",
                        "turn0_observations": [
                            {"difficulty": "deity", "map_seed": 100 + i, "occurred": i < 10}
                            for i in range(20)
                        ],
                        "causal_observations": [
                            {"difficulty": "deity", "map_seed": 100 + i, "lift": 0.14}
                            for i in range(10)
                        ],
                    },
                    {
                        "name": "rare_endgame",
                        "subsystem": "SUB_GREAT_PEOPLE",
                        "turn0_observations": [
                            {"difficulty": "deity", "map_seed": 200 + i, "occurred": i == 0}
                            for i in range(50)
                        ],
                        "causal_observations": [
                            {"difficulty": "deity", "map_seed": 200 + i, "lift": 0.70}
                            for i in range(5)
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    rank_md = tmp_path / "reports" / "backlog_roi.md"
    rank_json = tmp_path / "reports" / "backlog_roi.json"
    proc_rk = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "fc_loss_report.py"),
            "rank",
            "--opportunities",
            str(opps_json),
            "--out-md",
            str(rank_md),
            "--out-json",
            str(rank_json),
        ],
        env={**dict(os.environ), "PYTHONPATH": str(SRC_DIR)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_rk.returncode == 0, f"CLI rank failed: {proc_rk.stderr}"
    assert rank_md.is_file() and rank_json.is_file()
    rk_md_txt = rank_md.read_text(encoding="utf-8")
    assert "high_freq_defense" in rk_md_txt
    assert "rare_endgame" in rk_md_txt
    rk_data = json.loads(rank_json.read_text(encoding="utf-8"))
    assert rk_data["ranked_backlog"][0]["name"] == "high_freq_defense"
    assert rk_data["ranked_backlog"][1]["name"] == "rare_endgame"


def test_zero_torch_and_fp16_fct1_and_standalone_replay_dir(tmp_path: Path) -> None:
    # 1. Verify zero-torch import invariant in a clean Python subprocess
    chk = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.path.insert(0, 'scripts'); sys.path.insert(0, 'src'); "
                "import fc_loss_report; assert 'torch' not in sys.modules"
            ),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk.returncode == 0, f"torch unexpectedly imported: {chk.stderr}"

    # 2. FP16 .fct1.gz roundtrip + standalone replay dir (no eval_games.jsonl)
    replay_root = tmp_path / "replays"
    deity_dir = replay_root / "deity_s555001_pangaea"
    immortal_dir = replay_root / "immortal_s555002_continents"
    deity_dir.mkdir(parents=True)
    immortal_dir.mkdir(parents=True)

    lr.write_fct1_stream(
        deity_dir / "g.fct1.gz",
        [
            _make_world(epoch_id=1, turn=70, seat=0, cap_hp=1.0, defenders=1, enemy_units=[(False, True, 2.0)]),
            _make_world(epoch_id=2, turn=74, seat=0, cap_hp=None, defenders=0),
        ],
        [
            _make_decision(
                turn=70,
                seat=0,
                sub_id=lr.SUB_CITY_PRODUCTION,
                epoch_id=1,
                verbs=[lr.VERB_PROD_TRAIN],
                feats=[{9: 1.0, 15: 1.0}],
                chosen_idx=0,
            )
        ],
        [lr.FCT1OutcomeFrame(seat=0, final_turn=74, final_rank=6, won_flag=False, victory_type=2, real_vts=75.0)],
        feat_dtype=lr.CPP_FCT1_DTYPE_FP16,
    )
    lr.write_fct1_stream(
        immortal_dir / "g.fct1",
        [
            _make_world(epoch_id=1, turn=280, seat=0, cap_hp=1.0, defenders=4),
        ],
        [],
        [lr.FCT1OutcomeFrame(seat=0, final_turn=280, final_rank=2, won_flag=False, victory_type=1, real_vts=600.0)],
        feat_dtype=lr.CPP_FCT1_DTYPE_FP16,
    )

    rep = lr.analyze_eval_directory(eval_dir=replay_root, difficulty="all")
    assert rep["summary"]["n_independent_maps"] == 2
    assert rep["summary"]["n_loss_records"] == 2
    # Deity capital loss MUST sort first!
    assert rep["loss_cards"][0]["difficulty"] == "deity"
    assert rep["loss_cards"][0]["is_capital_loss"] is True
    assert rep["loss_cards"][1]["difficulty"] == "immortal"

