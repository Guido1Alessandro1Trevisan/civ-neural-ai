"""Unit tests for scripts/fc_causal_loss_triage.py (Causal Loss Turning-Point Triage & Manifest)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "scripts"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_causal_loss_triage as triage  # noqa: E402
import fc_train_value_critic as vc  # noqa: E402
from civ_ai.civ5.models.pure_civformer import (  # noqa: E402
    PureCivFormer,
    export_cvfc_binary,
)


def _row(
    seed: int,
    *,
    map_name: str = "Pangaea",
    difficulty: str = "immortal",
    won: bool = False,
    cap_lost: bool = False,
    cap_loss_turn: int | None = None,
    end_turn: int = 240,
    kills: int = 12,
    losses: int = 12,
    embarked_losses: int = 0,
    naval_losses: int = 0,
    naval_kills: int = 0,
    bankrupt_turns: int = 0,
    min_gpt: float = 5.0,
    unhappy_turns: int = 0,
    edu_turn: int | None = 115,
    plastics_turn: int | None = None,
    apollo_done_turn: int | None = None,
    t150_sci: float | None = 140.0,
    t200_sci: float | None = 210.0,
    cp_leak: int = 0,
    summary_valid: bool = True,
    rc: int = 0,
) -> Dict[str, Any]:
    return {
        "seed": seed,
        "map": map_name,
        "difficulty": difficulty,
        "official_win": won,
        "cap_lost": cap_lost,
        "cap_loss_turn": cap_loss_turn,
        "end_turn": end_turn,
        "kills": kills,
        "losses": losses,
        "embarked_losses": embarked_losses,
        "naval_losses": naval_losses,
        "naval_kills": naval_kills,
        "bankrupt_turns": bankrupt_turns,
        "min_gpt": min_gpt,
        "unhappy_turns": unhappy_turns,
        "edu_turn": edu_turn,
        "plastics_turn": plastics_turn,
        "apollo_done_turn": apollo_done_turn,
        "t150_sci": t150_sci,
        "t200_sci": t200_sci,
        "cp_leak": cp_leak,
        "summary_valid": summary_valid,
        "rc": rc,
    }


def test_classify_all_eight_failure_modes_and_interventions() -> None:
    cases = [
        (
            _row(1001, cap_lost=True, cap_loss_turn=92, end_turn=92, kills=2, losses=9),
            "early_conquest_dow",
            "military_deterrence_production",
        ),
        (
            _row(1002, cap_lost=True, cap_loss_turn=195, end_turn=198, kills=8, losses=18),
            "midgame_capital_loss",
            "military_deterrence_production",
        ),
        (
            _row(1003, map_name="Archipelago", embarked_losses=6, losses=14, end_turn=210),
            "embarked_naval_bleed",
            "naval_escort_positioning",
        ),
        (
            _row(1004, bankrupt_turns=32, min_gpt=-28.0, end_turn=235),
            "bankruptcy_collapse",
            "economy_gold_stabilization",
        ),
        (
            _row(1005, unhappy_turns=38, end_turn=240),
            "happiness_collapse",
            "economy_gold_stabilization",
        ),
        (
            _row(
                1006,
                end_turn=305,
                edu_turn=105,
                plastics_turn=235,
                apollo_done_turn=272,
                t200_sci=360.0,
            ),
            "late_victory_race_loss",
            "endgame_victory_commit",
        ),
        (
            _row(1007, end_turn=230, edu_turn=152, t150_sci=82.0, t200_sci=145.0),
            "science_tempo_lag",
            "expansion_nc_tempo",
        ),
        (
            _row(
                1008,
                end_turn=235,
                edu_turn=118,
                t150_sci=125.0,
                t200_sci=205.0,
                kills=2,
                losses=2,
            ),
            "passive_turtling",
            "expansion_nc_tempo",
        ),
    ]

    seen_modes = set()
    for row, exp_mode, exp_interv in cases:
        out = triage.classify_loss_failure_mode(row)
        assert out["failure_mode"] == exp_mode
        assert out["recommended_intervention"] == exp_interv
        assert isinstance(out["diagnostic_reason"], str) and len(out["diagnostic_reason"]) > 10
        assert out["heuristic_fork_turn"] >= 1
        seen_modes.add(out["failure_mode"])

    assert seen_modes == set(triage.FAILURE_MODES)

    # Alias handling: human_won + cap_kept + turn
    win_alias = {"seed": 1009, "human_won": True, "cap_kept": True, "turn": 280, "cp_leak": 0}
    assert triage.classify_loss_failure_mode(win_alias)["failure_mode"] == "win"

    cap_kept_false = {
        "seed": 1010,
        "human_won": False,
        "cap_kept": False,
        "turn": 105,
        "cp_leak": 0,
    }
    assert triage.classify_loss_failure_mode(cap_kept_false)["failure_mode"] == "early_conquest_dow"


def test_classify_rejects_fow_leak_and_invalid_rows() -> None:
    with pytest.raises(ValueError, match="cp_leak"):
        triage.classify_loss_failure_mode(_row(2001, cp_leak=1))
    with pytest.raises(ValueError, match="summary_invalid"):
        triage.classify_loss_failure_mode(_row(2002, summary_valid=False))
    with pytest.raises(ValueError, match="nonzero_rc"):
        triage.classify_loss_failure_mode(_row(2003, rc=139))


def test_find_critic_turning_points_locates_earliest_consequential_pivot_and_risk_spike() -> None:
    # Episode 1 (seed 4001, loss): stable V=0.58 until T80, then sharp sustained drop to 0.24 by T95,
    # followed later by a doomed tail drop 0.10 -> 0.02 at T150. Must pick T80 (earliest consequential).
    ep1_turns = [40, 60, 80, 95, 100, 120, 150, 165]
    ep1_v = [0.58, 0.57, 0.56, 0.24, 0.22, 0.14, 0.10, 0.02]
    ep1_r = [0.05, 0.06, 0.10, 0.42, 0.45, 0.65, 0.80, 0.90]

    # Episode 2 (seed 4002, loss): gradual V drift, but cap_risk_20t spikes across 0.50 between T110 -> T125
    ep2_turns = [70, 90, 110, 125, 140]
    ep2_v = [0.46, 0.44, 0.41, 0.34, 0.20]
    ep2_r = [0.08, 0.12, 0.22, 0.68, 0.85]

    # Episode 3 (seed 4003, win): must be ignored
    ep3_turns = [50, 80, 110]
    ep3_v = [0.55, 0.72, 0.88]
    ep3_r = [0.05, 0.04, 0.02]

    # Episode 4 (seed 900005, sealed Deity): must be strictly skipped
    ep4_turns = [50, 70, 90]
    ep4_v = [0.50, 0.20, 0.05]
    ep4_r = [0.10, 0.75, 0.95]

    rows = []
    win_probs = []
    cap_risks = []
    for ep_id, seed, outcome, ts, vs, rs in (
        (1, 4001, 0, ep1_turns, ep1_v, ep1_r),
        (2, 4002, 0, ep2_turns, ep2_v, ep2_r),
        (3, 4003, 1, ep3_turns, ep3_v, ep3_r),
        (4, 900005, 0, ep4_turns, ep4_v, ep4_r),
    ):
        for t, v, r in zip(ts, vs, rs):
            rows.append(
                {"episode_id": ep_id, "source_seed": seed, "turn": t, "official_outcome": outcome, "diff_id": 7}
            )
            win_probs.append(v)
            cap_risks.append(r)

    tp = triage.find_critic_turning_points(
        rows, win_probs, cap_risks, horizon=15, top_k=3, fork_lead_turns=5
    )
    assert tp["n_episodes_analyzed"] == 2
    assert tp["n_protected_skipped"] == 1
    assert "4003" not in tp["by_seed"]
    assert "900005" not in tp["by_seed"]

    ep1 = tp["by_seed"]["4001"]
    assert ep1["turning_point_turn"] == 80
    assert ep1["recommended_fork_turn"] == 75
    assert ep1["earliest_turning_point"]["sustained_v_drop"] >= 0.30
    assert len(ep1["top_candidates"]) <= 3

    ep2 = tp["by_seed"]["4002"]
    assert ep2["turning_point_turn"] == 110
    assert ep2["recommended_fork_turn"] == 105
    assert ep2["earliest_turning_point"]["cap_risk_crossed"] is True
    assert ep2["earliest_turning_point"]["cap_risk_peak"] >= 0.65

    # Dict-of-arrays (.npz style) produces identical results
    arr_dict = {
        "episode_id": np.array([r["episode_id"] for r in rows], dtype=np.int64),
        "source_seed": np.array([r["source_seed"] for r in rows], dtype=np.int64),
        "turn": np.array([r["turn"] for r in rows], dtype=np.int32),
        "official_outcome": np.array([r["official_outcome"] for r in rows], dtype=np.int8),
        "diff_id": np.array([r["diff_id"] for r in rows], dtype=np.int32),
    }
    tp_arr = triage.find_critic_turning_points(arr_dict, np.array(win_probs), np.array(cap_risks), horizon=15)
    assert tp_arr["by_seed"]["4001"]["turning_point_turn"] == 80
    assert tp_arr["by_seed"]["4002"]["turning_point_turn"] == 110


def test_score_shards_with_real_pytorch_value_critic(tmp_path: Path) -> None:
    torch.manual_seed(13)
    base_model = PureCivFormer().eval()
    base_ckpt = tmp_path / "base.cvfc"
    export_cvfc_binary(base_model, base_ckpt)

    critic = vc.PureCivFormerValueCritic(base_model, unfreeze_top_blocks=0).eval()
    critic_pt = tmp_path / "critic.pt"
    torch.save({"state_dict": critic.state_dict(), "unfreeze_top_blocks": 0}, critic_pt)

    # Build a minimal valid FoW .npz shard with 4 turns of 1 lost Dev Deity episode
    n, l_max = 4, 6
    pack_bytes = (l_max * l_max + 3) // 4
    mem_dim = int(base_model.mem_to_tok.in_features)
    shard_path = tmp_path / "shard_0.npz"
    np.savez(
        shard_path,
        world_feat=np.zeros((n, l_max, 24), dtype=np.float32),
        world_type=np.ones((n, l_max), dtype=np.int16),
        world_mask=np.ones((n, l_max), dtype=bool),
        world_hex_qr=np.zeros((n, l_max, 2), dtype=np.int16),
        world_rel_packed=np.zeros((n, pack_bytes), dtype=np.uint8),
        mem_prev=np.zeros((n, mem_dim), dtype=np.float32),
        turn=np.array([40, 60, 80, 100], dtype=np.int32),
        diff_id=np.array([7, 7, 7, 7], dtype=np.int32),
        source_seed=np.array([5001, 5001, 5001, 5001], dtype=np.int64),
        episode_id=np.array([5001, 5001, 5001, 5001], dtype=np.int64),
        official_outcome=np.array([0, 0, 0, 0], dtype=np.int8),
        world_len=np.full(n, l_max, dtype=np.int32),
        map_w=np.full(n, 66, dtype=np.int32),
    )

    res = triage.score_shards_with_critic(
        [shard_path],
        critic_pt,
        base_ckpt,
        horizon=15,
        top_k=2,
        device=torch.device("cpu"),
    )
    assert res["n_episodes_analyzed"] == 1
    assert "5001" in res["by_seed"]
    ep = res["by_seed"]["5001"]
    assert 0.0 <= ep["earliest_turning_point"]["v_win_before"] <= 1.0
    assert 0.0 <= ep["earliest_turning_point"]["cap_risk_peak"] <= 1.0


def test_build_causal_triage_report_enforces_fow_protected_panels_and_dev_deity_cli(tmp_path: Path) -> None:
    eval_rows = [
        # Valid Emperor win & loss
        _row(3001, difficulty="emperor", map_name="Pangaea", won=True, end_turn=265),
        _row(3002, difficulty="emperor", map_name="Continents", bankrupt_turns=35, min_gpt=-25.0, end_turn=220),
        # Valid Immortal losses
        _row(4001, difficulty="immortal", map_name="Pangaea", cap_lost=True, cap_loss_turn=105, end_turn=105),
        _row(4002, difficulty="immortal", map_name="Archipelago", embarked_losses=7, losses=15, end_turn=200),
        # Valid Dev Deity games (non-sealed seeds)
        _row(810001, difficulty="deity", map_name="Pangaea", won=False, cap_lost=True, cap_loss_turn=88, end_turn=88),
        _row(810002, difficulty="deity", map_name="Continents", won=False, apollo_done_turn=265, end_turn=295, t200_sci=380.0),
        _row(810003, difficulty="deity", map_name="Archipelago", won=True, end_turn=285),
        # MUST BE REJECTED: cp_leak > 0, invalid summary, nonzero rc
        _row(5001, difficulty="immortal", cp_leak=2),
        _row(5002, difficulty="immortal", summary_valid=False),
        _row(5003, difficulty="immortal", rc=1),
        # MUST BE REJECTED: protected promotion panel (970001..970072) & sealed Deity (900001..900036)
        _row(970001, difficulty="immortal", cap_lost=True, cap_loss_turn=90, end_turn=90),
        _row(970072, difficulty="immortal", cap_lost=True, cap_loss_turn=95, end_turn=95),
        _row(900001, difficulty="deity", cap_lost=True, cap_loss_turn=80, end_turn=80),
        _row(900036, difficulty="deity", cap_lost=True, cap_loss_turn=82, end_turn=82),
    ]

    tp_by_seed = {
        "810001": {
            "earliest_turning_point": {
                "turn": 62,
                "recommended_fork_turn": 57,
                "v_win_before": 0.48,
                "v_win_after": 0.14,
                "cap_risk_peak": 0.78,
                "consequence_score": 0.62,
                "trigger": "v_drop_and_cap_risk",
            }
        }
    }

    report = triage.build_causal_triage_report(
        eval_rows, max_targets=10, turning_points_by_seed=tp_by_seed
    )
    assert report["summary"]["n_valid_games"] == 7
    assert report["summary"]["n_wins"] == 2
    assert report["summary"]["n_losses"] == 5
    assert report["rejected_rows_total"] == 7
    assert report["rejections_by_reason"]["cp_leak"] == 1
    assert report["rejections_by_reason"]["summary_invalid"] == 1
    assert report["rejections_by_reason"]["nonzero_rc"] == 1
    assert report["rejections_by_reason"]["protected_promotion_panel"] == 2
    assert report["rejections_by_reason"]["protected_sealed_deity"] == 2

    # Protected seeds must NEVER appear anywhere in counterfactual targets
    target_seeds = {t["seed"] for t in report["top_counterfactual_targets"]}
    assert not (target_seeds & set(triage.PROMOTION_PANEL_SEEDS))
    assert not (target_seeds & set(triage.SEALED_DEITY_SEEDS))

    # Dev Deity slice tracked cleanly
    assert report["dev_deity_summary"]["n_valid_games"] == 3
    assert report["dev_deity_summary"]["n_wins"] == 1
    assert report["dev_deity_summary"]["n_losses"] == 2
    assert set(report["by_map"].keys()) == {"Archipelago", "Continents", "Pangaea"}

    # Critic-backed Dev Deity target rises to top with exact critic fork turn
    top = report["top_counterfactual_targets"][0]
    assert top["seed"] == 810001
    assert top["fork_turn"] == 57
    assert top["turning_point_source"] == "value_critic"
    assert top["fow_safe"] is True
    assert top["teacher_distillation_mode"] == "fow_safe_ismcts_to_search_free_student"

    # Dev Deity difficulty filter includes non-sealed Deity only
    dd_only = triage.build_causal_triage_report(eval_rows, include_difficulties=["dev_deity"])
    assert dd_only["summary"]["n_valid_games"] == 3
    assert all(t["is_dev_deity"] for t in dd_only["top_counterfactual_targets"])

    # CLI end-to-end check + <= 10-line summary
    jsonl_path = tmp_path / "eval_games.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in eval_rows) + "\n", encoding="utf-8")
    out_json = tmp_path / "triage.json"
    rc = triage.main(["--eval-jsonl", str(jsonl_path), "--max-targets", "5", "--out-json", str(out_json)])
    assert rc == 0
    assert out_json.is_file()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["n_counterfactual_targets"] == 5
    summary_text = triage.format_concise_summary(loaded, out_json=out_json)
    assert len(summary_text.splitlines()) <= 10
    assert "Dev Deity Slice" in summary_text
