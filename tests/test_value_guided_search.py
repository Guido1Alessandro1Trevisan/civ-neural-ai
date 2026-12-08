#!/usr/bin/env python3
"""Fast CPU unit tests for `scripts/fc_value_guided_search.py` (Turning Points & Beam Search)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _PROJECT_ROOT / "src"
_SCRIPTS_ROOT = _PROJECT_ROOT / "scripts"
for _p in (str(_SRC_ROOT), str(_SCRIPTS_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_native_32plan_pilot as pilot32  # noqa: E402
import fc_value_guided_search as vgs  # noqa: E402
import run_discovery_wave_equal_budget as dw  # noqa: E402
from civ_ai.civ5.models.pure_civformer import (  # noqa: E402
    D_MEM,
    D_WORLD_IN,
    L_WORLD,
    PureCivFormer,
)


def _make_sample_position(save_id: str = "test_deity_s892001_t90", fork_t: int = 90) -> dw.StartingPosition:
    return dw.StartingPosition(
        save_id=save_id,
        seed=892001,
        map_name="Pangaea.lua",
        difficulty="deity",
        handicap="HANDICAP_DEITY",
        bucket="early_visible_threat",
        fork_t=fork_t,
        inflection_t=fork_t + 30,
        offset_before_inflection=30,
        group_id=123456,
        metadata={"regime": "threatened"},
    )


def test_find_critical_turning_points_detects_value_drop_and_cap_risk_spike() -> None:
    # Build a 120-turn trajectory (turns 1..120) with 3 well-separated crises:
    #   1) Turn 45: sharp Value collapse (-0.75 over 10T)
    #   2) Turn 75: huge cap_risk_20t spike (0.05 -> 0.88 over 10T) + moderate Value drop
    #   3) Turn 105: secondary Value drop (-0.45 over 10T)
    # Plus clustered neighbor turns (46, 47, 76) that MUST be deduplicated by min_gap_turns=15.
    turns = list(range(1, 121))
    traj = [{"turn": t, "cities": 3 if t < 80 else 2} for t in turns]
    v = np.full((120,), 0.40, dtype=np.float64)
    r = np.full((120,), 0.05, dtype=np.float64)

    # Crisis 1 around turn 45 (idx 44): steep ΔV drop
    for i in range(36, 46):
        frac = (i - 35) / 10.0
        v[i] = 0.40 - 0.75 * frac
    v[46:] = -0.35

    # Crisis 2 around turn 75 (idx 74): cap_risk spike + value drop
    for i in range(66, 76):
        frac = (i - 65) / 10.0
        r[i] = 0.05 + 0.83 * frac
        v[i] = -0.35 - 0.30 * frac
    r[76:] = 0.20
    v[76:] = -0.65

    # Crisis 3 around turn 105 (idx 104): secondary value drop
    for i in range(96, 106):
        frac = (i - 95) / 10.0
        v[i] = -0.65 - 0.45 * frac
    v[106:] = -1.10

    tps = vgs.find_critical_turning_points(
        traj, v, r, top_k=3, window=10, min_gap_turns=15, lead_offset_turns=10
    )
    assert len(tps) == 3

    # Every pair of returned turning points MUST be separated by >= min_gap_turns
    for i in range(len(tps)):
        for j in range(i + 1, len(tps)):
            assert abs(tps[i].turn - tps[j].turn) >= 15

    detected_turns = sorted(tp.turn for tp in tps)
    assert abs(detected_turns[0] - 45) <= 2
    assert abs(detected_turns[1] - 75) <= 2
    assert abs(detected_turns[2] - 105) <= 2

    # Strongest crisis should be the combined cap_risk spike + value drop around turn 75
    assert abs(tps[0].turn - 75) <= 2
    assert tps[0].cap_risk_spike > 0.70
    assert tps[0].delta_v < -0.20
    assert tps[0].fork_turn == max(1, tps[0].turn - 10)
    assert tps[0].trigger_reason in ("cap_risk_spike", "combined")

    # Crisis around turn 45 should be pure value_drop
    tp45 = min(tps, key=lambda x: abs(x.turn - 45))
    assert tp45.delta_v < -0.60
    assert tp45.trigger_reason == "value_drop"


def test_turning_points_validation_and_edge_cases() -> None:
    assert vgs.find_critical_turning_points([], [], [], top_k=3) == []
    assert vgs.find_critical_turning_points([10], [0.2], [0.1], top_k=3) == []

    with pytest.raises(ValueError, match="value_preds length"):
        vgs.find_critical_turning_points([1, 2, 3], [0.1, 0.2], [0.0, 0.0, 0.0])

    with pytest.raises(ValueError, match="cap_risk_preds length"):
        vgs.find_critical_turning_points([1, 2, 3], [0.1, 0.2, 0.3], [0.0, 0.0])

    with pytest.raises(ValueError, match="top_k"):
        vgs.find_critical_turning_points([1, 2], [0.2, 0.1], [0.0, 0.0], top_k=0)


def test_real_model_fow_frame_scoring_into_turning_points() -> None:
    torch.manual_seed(0)
    model = PureCivFormer(
        d_model=32, n_heads=2, world_layers=1, action_layers=1, d_ffn_world=64, d_ffn_action=64
    )
    rng = np.random.default_rng(12)
    t_steps = 25
    frames = {
        "turn": np.arange(20, 20 + t_steps, dtype=np.int64),
        "world_feat": rng.uniform(-0.5, 0.5, size=(t_steps, L_WORLD, D_WORLD_IN)).astype(np.float32),
        "world_type": np.zeros((t_steps, L_WORLD), dtype=np.uint8),
        "world_mask": np.ones((t_steps, L_WORLD), dtype=np.bool_),
        "world_hex_qr": np.full((t_steps, L_WORLD, 2), -1, dtype=np.int16),
        "world_rel": rng.integers(0, 4, size=(t_steps, L_WORLD, L_WORLD), dtype=np.uint8),
        "mem_prev": np.zeros((t_steps, D_MEM), dtype=np.float32),
        "map_w": np.full((t_steps,), 66, dtype=np.int64),
    }
    v_preds, r_preds = vgs.score_world_frames_with_model(model, frames, device="cpu")
    assert v_preds.shape == (t_steps,)
    assert r_preds.shape == (t_steps,)
    assert np.all(np.isfinite(v_preds))
    assert np.all((r_preds >= 0.0) & (r_preds <= 1.0))

    tps = vgs.find_critical_turning_points(frames["turn"], v_preds, r_preds, top_k=2, window=5, min_gap_turns=5)
    assert 1 <= len(tps) <= 2


def test_stage1_composite_score_formula() -> None:
    # Exact formula: V_end - lambda_risk * cap_risk_end - lambda_bkr * max(0, delta_bankr)
    s1 = vgs.score_stage1_probe(0.40, 0.25, 4.0, lambda_risk=1.2, lambda_bkr=0.05)
    assert abs(s1 - (0.40 - 1.2 * 0.25 - 0.05 * 4.0)) < 1e-12
    # Negative delta_bankr (fewer bankrupt turns than baseline) gets clamped at 0 penalty
    s2 = vgs.score_stage1_probe(0.40, 0.25, -6.0, lambda_risk=1.2, lambda_bkr=0.05)
    assert abs(s2 - (0.40 - 1.2 * 0.25)) < 1e-12


def test_value_guided_beam_search_pruning_repeatability_and_compute_savings() -> None:
    pos = _make_sample_position()
    cfg = vgs.BeamSearchConfig(
        probe_horizon_turns=15,
        full_horizon_turns=360,
        beam_width=4,
        probe_rng_seeds=(101,),
        confirm_rng_seeds=(201, 202),
        lambda_risk=1.0,
        lambda_bkr=0.05,
        min_confirm_margin=0.05,
    )
    searcher = vgs.ValueGuidedBeamSearch(cfg)
    assert len(searcher.plans) == 32

    probe_calls: List[Tuple[Optional[int], int, int]] = []
    full_calls: List[Tuple[Optional[int], int, int]] = []

    # Design exact synthetic payoffs:
    # - plan 9: strong probe (#1), repeatable winner on BOTH disjoint seeds (201 & 202)
    # - plan 10: strong probe (#2), lucky on seed 201 only, loses on seed 202 (NOT repeatable!)
    # - plan 16: strong probe (#3), modest winner on both seeds
    # - plan 25: strong probe (#4), ties baseline
    # - plan 3: high V_end BUT massive bankruptcy (delta_bankr=+20) -> penalized below top-4!
    def _probe_exec(
        _pos: dw.StartingPosition,
        plan: Optional[pilot32.NativePlanProposal],
        horizon: int,
        rng_seed: int,
    ) -> vgs.ProbeRolloutResult:
        pid = None if plan is None else int(plan.plan_id)
        probe_calls.append((pid, horizon, rng_seed))
        if pid is None:
            return vgs.ProbeRolloutResult("ordinary", -1, rng_seed, horizon, v_end=-0.10, cap_risk_end=0.50, bankrupt_turns=4)
        table: Dict[int, Tuple[float, float, int]] = {
            9: (0.70, 0.05, 2),   # score = 0.65 (rank 1)
            10: (0.65, 0.08, 4),  # score = 0.57 (rank 2)
            16: (0.55, 0.10, 4),  # score = 0.45 (rank 3)
            25: (0.45, 0.12, 4),  # score = 0.33 (rank 4)
            3: (0.60, 0.10, 24),  # delta_bkr=+20 -> penalty 1.0 -> score = -0.50 (pruned!)
        }
        v_end, r_end, bkr = table.get(pid, (-0.15, 0.55, 6))
        return vgs.ProbeRolloutResult(f"plan_{pid:02d}", pid, rng_seed, horizon, v_end=v_end, cap_risk_end=r_end, bankrupt_turns=bkr)

    def _full_exec(
        _pos: dw.StartingPosition,
        plan: Optional[pilot32.NativePlanProposal],
        horizon: int,
        rng_seed: int,
    ) -> vgs.FullRolloutResult:
        pid = None if plan is None else int(plan.plan_id)
        full_calls.append((pid, horizon, rng_seed))
        if pid is None:
            return vgs.FullRolloutResult("ordinary", -1, rng_seed, horizon, outcome_score=-0.20, won=False, non_time_win=False, alive=True, capital_saved=True, bankrupt_turns=8, end_turn=360)
        if pid == 9:
            sc = 1.60 if rng_seed == 201 else 1.50
        elif pid == 10:
            # Lucky on 201, collapses on 202!
            sc = 2.00 if rng_seed == 201 else -0.60
        elif pid == 16:
            sc = 0.40 if rng_seed == 201 else 0.35
        else:
            sc = -0.20
        return vgs.FullRolloutResult(
            f"plan_{pid:02d}", pid, rng_seed, horizon,
            outcome_score=sc, won=(sc > 1.0), non_time_win=(sc > 1.0),
            alive=(sc > -0.5), capital_saved=(sc > -0.5), bankrupt_turns=4, end_turn=320,
        )

    res = searcher.search(pos, probe_executor=_probe_exec, full_executor=_full_exec)

    # Stage 1 runs all 32 plans (+1 baseline = 33 probe calls) at horizon 15
    assert len(probe_calls) == 33
    assert all(h == 15 for _, h, _ in probe_calls)

    # Stage 2 runs ONLY top-4 beams x 2 confirm seeds (+2 baseline = 10 full calls) at horizon 360
    assert res.stage1_probe_rollouts == 32
    assert res.stage2_full_rollouts == 8
    assert res.pruned_candidates == 28
    assert len(full_calls) == 10
    expanded_plan_ids = {pid for pid, _, _ in full_calls if pid is not None}
    assert expanded_plan_ids == {9, 10, 16, 25}
    assert 3 not in expanded_plan_ids  # Bankrupt plan cleanly pruned!

    # Repeatability check & best beam selection
    by_pid = {c.plan_id: c for c in res.candidates}
    assert by_pid[9].repeatable_on_disjoint_rng is True
    assert by_pid[9].confirmed_beats_baseline is True
    assert by_pid[10].repeatable_on_disjoint_rng is False  # Caught non-repeatable lucky seed!
    assert by_pid[16].repeatable_on_disjoint_rng is True
    assert res.best_beam is not None and res.best_beam.plan_id == 9

    # Exact compute savings (5x-8x speedup: 3360 actual vs 23040 exhaustive turns = 85.42% saved, 6.86x!)
    assert res.exhaustive_full_rollouts == 64
    assert abs(res.full_rollouts_saved_pct - 87.5) < 1e-6
    assert res.actual_sim_turns == 32 * 15 + 8 * 360
    assert res.exhaustive_sim_turns == 64 * 360
    assert 80.0 <= res.rollouts_saved_pct <= 90.0
    assert 5.0 <= res.compute_speedup_x <= 8.0


def test_beam_search_guards_rng_overlap_and_fow_leak() -> None:
    # Overlapping probe & confirmation RNG seeds MUST raise RngContaminationError
    with pytest.raises(vgs.RngContaminationError):
        vgs.ValueGuidedBeamSearch(
            vgs.BeamSearchConfig(probe_rng_seeds=(101, 201), confirm_rng_seeds=(201, 202))
        )

    # Nonzero cp_leak MUST raise FoWIntegrityError
    pos = _make_sample_position()
    searcher = vgs.ValueGuidedBeamSearch(vgs.BeamSearchConfig(beam_width=2), plans=pilot32.build_32_plan_proposals()[:4])

    def _leaky_probe(_p, plan, h, s) -> vgs.ProbeRolloutResult:
        return vgs.ProbeRolloutResult(
            "ordinary" if plan is None else f"plan_{plan.plan_id:02d}",
            -1 if plan is None else plan.plan_id,
            s, h, v_end=0.1, cap_risk_end=0.1, bankrupt_turns=0,
            cp_leak=1 if plan is not None else 0,
        )

    def _dummy_full(_p, plan, h, s) -> vgs.FullRolloutResult:
        raise AssertionError("Should fail during Stage-1 FoW check")

    with pytest.raises(vgs.FoWIntegrityError):
        searcher.search(pos, probe_executor=_leaky_probe, full_executor=_dummy_full)


def test_cli_dry_run_and_turning_points_json(tmp_path: Path) -> None:
    # 1. turning-points CLI on JSON
    in_json = tmp_path / "traj.json"
    in_json.write_text(
        json.dumps(
            {
                "trajectory": list(range(1, 61)),
                "value_preds": [0.3] * 30 + [-0.5] * 30,
                "cap_risk_preds": [0.05] * 25 + [0.80] * 35,
            }
        ),
        encoding="utf-8",
    )
    tp_out = tmp_path / "tp_out.json"
    rc1 = vgs.main(["turning-points", "--input", str(in_json), "--top-k", "2", "--out-json", str(tp_out)])
    assert rc1 == 0
    tp_data = json.loads(tp_out.read_text(encoding="utf-8"))
    assert len(tp_data["turning_points"]) >= 1

    # 2. beam-search CLI --dry-run
    bs_out = tmp_path / "bs_out.json"
    rc2 = vgs.main(["beam-search", "--n-positions", "3", "--dry-run", "--out-json", str(bs_out)])
    assert rc2 == 0
    bs_data = json.loads(bs_out.read_text(encoding="utf-8"))
    assert bs_data["n_positions"] == 3
    assert bs_data["mean_rollouts_saved_pct"] > 80.0
    assert bs_data["mean_compute_speedup_x"] >= 5.0
